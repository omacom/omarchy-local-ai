"""Unit tests for Stage 2 China weight mirroring, lockfile, and HF_TOKEN isolation."""
import hashlib
import http.server
import json
import os
import pathlib
import socketserver
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import agent_local as a


class _ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
  daemon_threads = True
  allow_reuse_address = True


class _DummyProgress:
  def __init__(self):
    self.added = 0
    self.resumed_bytes = 0
  def resumed(self, n):
    self.resumed_bytes += n
  def add(self, n):
    self.added += n


class TestMirrorWeights(unittest.TestCase):
  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.env_patch = patch.dict(os.environ, {
      "HOME": self.tmp.name,
      "XDG_CONFIG_HOME": os.path.join(self.tmp.name, ".config"),
      "XDG_DATA_HOME": os.path.join(self.tmp.name, ".local", "share"),
    })
    self.env_patch.start()

  def tearDown(self):
    self.env_patch.stop()
    self.tmp.cleanup()

  def test_build_artifacts_uses_lockfile_offline_without_hf_network(self):
    sha = "a" * 64
    lock = {
      "unsloth/demo@1234567890abcdef1234567890abcdef12345678": [
        {"path": "model.gguf", "size": 1234, "sha256": sha},
        {"path": "config.json", "size": 12, "sha256": "b" * 64, "git_oid": "c" * 40},
      ]
    }
    recipe = {
      "artifacts": [{
        "repo": "unsloth/demo",
        "revision": "1234567890abcdef1234567890abcdef12345678",
        "license": "apache-2.0",
        "files": ["*.gguf", "config.json"],
        "model": "model.gguf",
      }]
    }
    with patch.object(a, "hf_tree", side_effect=AssertionError("hf_tree must not be called when locked")):
      files, roles = a.build_artifacts(recipe, lock=lock)
    self.assertEqual(len(files), 2)
    self.assertEqual(files[0]["sha256"], sha)
    self.assertEqual(files[1]["sha256"], "b" * 64)
    self.assertEqual(roles["model"], "model.gguf")

  def test_weight_urls_cn_global_and_minimax_excluded(self):
    reg_file = pathlib.Path(self.tmp.name) / "region"
    rec_ok = {"repo": "unsloth/demo", "revision": "1" * 40, "path": "m.gguf", "sha256": "a" * 64, "license": "apache-2.0"}
    rec_mm = {**rec_ok, "license": "other: minimax-h3-community-license-agreement"}

    with patch.dict(os.environ, {"OMARCHY_REGION_FILE": str(reg_file)}):
      self.assertEqual(len(a.weight_urls(rec_ok)), 1)
      self.assertTrue(a.weight_urls(rec_ok)[0].startswith("https://huggingface.co/"))

      reg_file.write_text("cn\n")
      cn_urls = a.weight_urls(rec_ok)
      self.assertEqual(len(cn_urls), 2)
      self.assertEqual(cn_urls[0], f"https://ai.omarchy.cn/models/sha256/{'a' * 64}")
      self.assertTrue(cn_urls[1].startswith("https://huggingface.co/"))

      mm_urls = a.weight_urls(rec_mm)
      self.assertEqual(len(mm_urls), 1)
      self.assertTrue(mm_urls[0].startswith("https://huggingface.co/"))

  def test_download_mirror_failover_no_token_leak_and_range_validation(self):
    payload = b"hello-weight-payload-" * 200
    sha = hashlib.sha256(payload).hexdigest()
    record = {"repo": "unsloth/demo", "revision": "1" * 40, "path": "m.gguf", "size": len(payload), "sha256": sha, "license": "apache-2.0"}
    seen_auth = {"mirror": [], "origin": []}
    mode = {"mirror": "ok", "bad_cr": False}

    class H(http.server.BaseHTTPRequestHandler):
      def log_message(self, *args):
        pass
      def do_GET(self):
        auth = self.headers.get("Authorization")
        if self.path.startswith("/mirror/"):
          seen_auth["mirror"].append(auth)
          if mode["mirror"] == "corrupt":
            body = b"X" * len(payload)
          elif mode["mirror"] == "oversized":
            body = b"X" * 8 * len(payload)
          elif mode["mirror"] == "404":
            self.send_response(404)
            self.end_headers()
            return
          else:
            body = payload
        else:
          seen_auth["origin"].append(auth)
          if mode["mirror"] == "ignore_range":
            self.send_error(503)
            return
          body = payload

        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes=") and mode["mirror"] != "ignore_range":
          off = int(rng[6:].split("-")[0])
          if mode["bad_cr"]:
            # Shifted bogus 206 slice must be rejected (never written to byte 0) and retried with a fresh GET
            self.send_response(206)
            self.send_header("Content-Range", "bytes 50-99/999999")
            self.send_header("Content-Length", "50")
            self.end_headers()
            self.wfile.write(body[50:100])
            return
          chunk = body[off:]
          self.send_response(206)
          self.send_header("Content-Range", f"bytes {off}-{len(body)-1}/{len(body)}")
          self.send_header("Content-Length", str(len(chunk)))
          self.end_headers()
          self.wfile.write(chunk)
          return
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    srv = _ThreadedServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    t.start()
    try:
      base = f"http://127.0.0.1:{srv.server_port}"
      urls = [f"{base}/mirror/{sha}", f"{base}/origin/m.gguf"]

      # 1. Mirror succeeds, HF_TOKEN never sent to mirror
      with patch.dict(os.environ, {"HF_TOKEN": "hf_secret_123"}), \
           patch.object(a, "weight_urls", return_value=urls):
        a.download(record, _DummyProgress())
      self.assertEqual(seen_auth["mirror"], [None])
      self.assertEqual(seen_auth["origin"], [])
      self.assertEqual(pathlib.Path(a.blob_path(record)).read_bytes(), payload)

      # 2. Corrupt mirror bytes -> discarded (progress rolled back), falls over cleanly to origin
      os.unlink(a.blob_path(record))
      mode["mirror"] = "corrupt"
      prog = a.Progress(total=len(payload))
      with patch.dict(os.environ, {"HF_TOKEN": "hf_secret_123"}), \
           patch.object(a, "weight_urls", return_value=urls):
        a.download(record, prog)
      self.assertEqual(len(seen_auth["origin"]), 1)
      self.assertEqual(pathlib.Path(a.blob_path(record)).read_bytes(), payload)
      self.assertEqual(prog.done, len(payload))

      # 3. Pre-existing .part + bogus Content-Range -> rewrites cleanly from byte 0
      os.unlink(a.blob_path(record))
      mode["mirror"] = "ok"
      mode["bad_cr"] = True
      staging = a.ensure_dir(os.path.join(a.data_dir(), "staging"))
      part = os.path.join(staging, os.path.basename(a.blob_path(record)) + ".part")
      pathlib.Path(part).write_bytes(payload[:100])
      with patch.object(a, "weight_urls", return_value=urls):
        a.download(record, _DummyProgress())
      self.assertEqual(pathlib.Path(a.blob_path(record)).read_bytes(), payload)

      # 4. A mirror sending more than the published size -> none of the excess is written, falls over to origin
      os.unlink(a.blob_path(record))
      mode["mirror"] = "oversized"
      mode["bad_cr"] = False
      prog = _DummyProgress()
      with patch.object(a, "weight_urls", return_value=urls), patch.object(a.time, "sleep"):
        a.download(record, prog)
      self.assertEqual(prog.added, len(payload))
      self.assertEqual(pathlib.Path(a.blob_path(record)).read_bytes(), payload)

      # 5. A budgeted restart can use the full mirror response with the origin down.
      os.unlink(a.blob_path(record))
      pathlib.Path(part).write_bytes(payload[:100])
      mode["mirror"] = "ignore_range"
      seen_auth["origin"].clear()
      prog = _DummyProgress()
      costs = []
      with patch.object(a, "weight_urls", return_value=urls), patch.object(a.time, "sleep"):
        a.download(record, prog, credit=100, reserve_restart=lambda size: costs.append(size) or size <= 100)
      self.assertEqual(costs, [100])
      self.assertEqual(seen_auth["origin"], [])
      self.assertEqual(prog.resumed_bytes, 0)
      self.assertEqual(pathlib.Path(a.blob_path(record)).read_bytes(), payload)
    finally:
      srv.shutdown()
      srv.server_close()

  def test_safe_redirect_handler_strips_authorization_cross_host(self):
    seen_target_auth = []

    class H(http.server.BaseHTTPRequestHandler):
      def log_message(self, *args):
        pass
      def do_GET(self):
        if self.path == "/start":
          self.send_response(302)
          # Redirect 127.0.0.1 -> localhost (different hostname)
          self.send_header("Location", f"http://localhost:{self.server.server_port}/target")
          self.end_headers()
          return
        seen_target_auth.append(self.headers.get("Authorization"))
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")

    srv = _ThreadedServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    t.start()
    try:
      req = a.urllib.request.Request(
        f"http://127.0.0.1:{srv.server_port}/start",
        headers={"Authorization": "Bearer hf_top_secret"},
      )
      with a._SAFE_OPENER.open(req, timeout=10) as resp:
        self.assertEqual(resp.read(), b"ok")
      self.assertEqual(seen_target_auth, [None])
    finally:
      srv.shutdown()
      srv.server_close()

  def test_mirror_check_verifies_weights_and_catches_missing(self):
    data = b"weight-check-bytes"
    sha = hashlib.sha256(data).hexdigest()
    objects = {f"models/sha256/{sha}": data}

    class H(http.server.BaseHTTPRequestHandler):
      def log_message(self, *args):
        pass
      def do_GET(self):
        key = self.path.lstrip("/")
        raw = objects.get(key)
        if raw is None:
          self.send_response(404)
          self.end_headers()
          return
        if self.headers.get("Range") == "bytes=0-0":
          self.send_response(206)
          self.send_header("Content-Range", f"bytes 0-0/{len(raw)}")
          self.send_header("Content-Length", "1")
          self.end_headers()
          self.wfile.write(raw[:1])
          return
        self.send_response(200)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    srv = _ThreadedServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    t.start()
    try:
      cat = pathlib.Path(self.tmp.name) / "cat"
      (cat / "recipes").mkdir(parents=True)
      (cat / "runtimes").mkdir(parents=True)
      (cat / "catalog.toml").write_text(f"schema = {a.SCHEMA}\n")
      (cat / "best.toml").write_text("")
      (cat / "recipes" / "demo.toml").write_text(f"""
name = "Demo"
runtime = "llamacpp"
vendor = "Test"
architecture = "dense"
[[artifacts]]
repo = "unsloth/demo"
revision = "{'1' * 40}"
license = "apache-2.0"
files = ["m.gguf"]
model = "m.gguf"
""")
      (cat / "recipes" / "weights.lock.json").write_text(json.dumps({
        "schema": 1,
        "repos": {f"unsloth/demo@{'1' * 40}": [{"path": "m.gguf", "size": len(data), "sha256": sha}]},
      }))
      host = f"http://127.0.0.1:{srv.server_port}"
      self.assertEqual(a.cmd_mirror_check([str(cat), "--weights-only", "--weights-host", host]), 0)

      objects.clear()
      with self.assertRaises(a.LocalError):
        a.cmd_mirror_check([str(cat), "--weights-only", "--weights-host", host])
    finally:
      srv.shutdown()
      srv.server_close()


  def test_non_lfs_keeps_git_blob_path_and_fileset_id_compat(self):
    git_oid = "c" * 40
    sha = "b" * 64
    old_rec = {"dest": "config.json", "size": 12, "git_oid": git_oid}
    new_rec = {"dest": "config.json", "size": 12, "git_oid": git_oid, "sha256": sha}
    self.assertEqual(a.blob_path(old_rec), a.blob_path(new_rec))
    self.assertTrue(a.blob_path(new_rec).endswith(os.path.join("blobs", "git", git_oid)))
    self.assertEqual(a.fileset_id([old_rec]), a.fileset_id([new_rec]))

    # validate_files must validate BOTH sha256 and git_oid when both are present
    bad_rec = {"dest": "config.json", "size": 12, "git_oid": "../../etc/passwd", "sha256": sha}
    with self.assertRaises(a.LocalError):
      a.validate_files([bad_rec], {})

  def test_build_artifacts_allow_hf_false_and_missing_lockfile_in_mirror_check(self):
    recipe = {
      "artifacts": [{
        "repo": "unsloth/missing",
        "revision": "1" * 40,
        "license": "apache-2.0",
        "files": ["*.gguf"],
      }]
    }
    with self.assertRaises(a.LocalError):
      a.build_artifacts(recipe, lock={}, allow_hf=False)

    empty_cat = pathlib.Path(self.tmp.name) / "empty_cat"
    empty_cat.mkdir()
    with self.assertRaises(a.LocalError):
      a.cmd_mirror_check([str(empty_cat), "--weights-only"])

  def test_download_short_eof_resumes_same_source_and_cleans_stale_full_part(self):
    payload = b"0123456789abcdef" * 200  # 3200 bytes
    sha = hashlib.sha256(payload).hexdigest()
    record = {"repo": "unsloth/demo", "revision": "1" * 40, "path": "m.gguf", "size": len(payload), "sha256": sha, "license": "apache-2.0"}
    mirror_hits = {"n": 0}
    origin_hits = {"n": 0}

    class H(http.server.BaseHTTPRequestHandler):
      def log_message(self, *args):
        pass
      def do_GET(self):
        if self.path.startswith("/origin/"):
          origin_hits["n"] += 1
          self.send_response(200)
          self.send_header("Content-Length", str(len(payload)))
          self.end_headers()
          self.wfile.write(payload)
          return
        mirror_hits["n"] += 1
        rng = self.headers.get("Range")
        if not rng:
          # First attempt drops connection mid-stream (short EOF)
          self.send_response(200)
          self.send_header("Content-Length", str(len(payload)))
          self.end_headers()
          self.wfile.write(payload[:1000])
          return
        off = int(rng[6:].split("-")[0])
        chunk = payload[off:]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {off}-{len(payload) - 1}/{len(payload)}")
        self.send_header("Content-Length", str(len(chunk)))
        self.end_headers()
        self.wfile.write(chunk)

    srv = _ThreadedServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    t.start()
    try:
      urls = [
        f"http://127.0.0.1:{srv.server_port}/mirror/{sha}",
        f"http://127.0.0.1:{srv.server_port}/origin/m.gguf",
      ]
      # Pre-seed a stale corrupt full-size .part: must be unlinked before hitting mirror 0
      staging = a.ensure_dir(os.path.join(a.data_dir(), "staging"))
      part = os.path.join(staging, os.path.basename(a.blob_path(record)) + ".part")
      pathlib.Path(part).write_bytes(b"Z" * len(payload))

      with patch.object(a, "weight_urls", return_value=urls), patch.object(a.time, "sleep"):
        a.download(record, _DummyProgress())
      self.assertEqual(pathlib.Path(a.blob_path(record)).read_bytes(), payload)
      # Resumed on mirror (2 hits: short EOF + Range 1000-), never fell back to origin!
      self.assertEqual(mirror_hits["n"], 2)
      self.assertEqual(origin_hits["n"], 0)
    finally:
      srv.shutdown()
      srv.server_close()

  def test_is_hf_url_and_redirect_scheme_downgrade(self):
    self.assertTrue(a._is_hf_url("https://huggingface.co/a/b"))
    self.assertFalse(a._is_hf_url("http://huggingface.co/a/b"))
    self.assertFalse(a._is_hf_url("https://huggingface.co:8443/a/b"))

    handler = a._SafeAuthRedirectHandler()
    req = a.urllib.request.Request("https://huggingface.co/a/b", headers={"Authorization": "Bearer secret"})
    down = handler.redirect_request(req, None, 302, "Found", {}, "http://huggingface.co/a/b")
    self.assertIsNone(down.get_header("Authorization"))

if __name__ == "__main__":
  unittest.main()
