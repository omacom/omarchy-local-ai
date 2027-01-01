"""Unit tests for Stage 1 container image mirroring in agent_local.py."""
import hashlib
import http.client
import http.server
import json
import os
import pathlib
import socketserver
import subprocess
import sys
import tempfile
import threading
import tomllib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import agent_local as a


class _ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
  daemon_threads = True
  allow_reuse_address = True


class TestMirrorRegistry(unittest.TestCase):
  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.env_patch = patch.dict(os.environ, {"HOME": self.tmp.name, "XDG_CONFIG_HOME": os.path.join(self.tmp.name, ".config")})
    self.env_patch.start()

  def tearDown(self):
    self.env_patch.stop()
    self.tmp.cleanup()

  def test_machine_region_and_image_mirrors(self):
    reg_file = pathlib.Path(self.tmp.name) / "region"
    img = "ghcr.io/omacom/omarchy-local-ai/llamacpp@sha256:" + "a" * 64
    other = "ghcr.io/other/app@sha256:" + "b" * 64

    with patch.dict(os.environ, {"OMARCHY_REGION_FILE": str(reg_file)}):
      self.assertEqual(a.machine_region(), "global")
      self.assertEqual(a.image_mirrors(img), ("registry.omarchy.org",))
      self.assertEqual(a.image_mirrors(other), ())

      reg_file.write_text("cn\n")
      self.assertEqual(a.machine_region(), "cn")
      self.assertEqual(a.image_mirrors(img), ("ai.omarchy.cn", "registry.omarchy.org"))
      self.assertEqual(a.image_mirrors(other), ())

  def test_render_registries_override_is_valid_toml(self):
    text = a.render_registries_override(("ai.omarchy.cn", "registry.omarchy.org"))
    parsed = tomllib.loads(text)
    self.assertEqual(len(parsed["registry"]), 1)
    reg = parsed["registry"][0]
    self.assertEqual(reg["prefix"], "ghcr.io/omacom/omarchy-local-ai")
    self.assertEqual(reg["location"], "ghcr.io/omacom/omarchy-local-ai")
    self.assertEqual(
      reg["mirror"],
      [
        {"location": "ai.omarchy.cn/omacom/omarchy-local-ai", "pull-from-mirror": "digest-only"},
        {"location": "registry.omarchy.org/omacom/omarchy-local-ai", "pull-from-mirror": "digest-only"},
      ],
    )

  def test_ensure_image_steps_down_mirrors_and_cleans_override_file(self):
    reg_file = pathlib.Path(self.tmp.name) / "region"
    reg_file.write_text("cn\n")
    img = "ghcr.io/omacom/omarchy-local-ai/llamacpp@sha256:" + "c" * 64

    seen_overrides = []
    override_paths = []
    real_popen = subprocess.Popen

    def fake_popen(cmd, **kwargs):
      env = kwargs.get("env", {})
      ov = env.get("CONTAINERS_REGISTRIES_CONF_OVERRIDE")
      if ov:
        override_paths.append(ov)
        self.assertTrue(os.path.basename(os.path.dirname(ov)).startswith("podman-pull-"))
        self.assertNotEqual(os.path.dirname(ov), env.get("TMPDIR"))
        seen_overrides.append(tomllib.loads(pathlib.Path(ov).read_text())["registry"][0]["mirror"])
      else:
        seen_overrides.append(None)
      rc = 0 if len(seen_overrides) == 3 else 125
      return real_popen([sys.executable, "-c", f"import sys; sys.exit({rc})"], **kwargs)

    with patch.dict(os.environ, {"OMARCHY_REGION_FILE": str(reg_file)}), \
         patch.object(subprocess, "run", return_value=SimpleNamespace(returncode=1)), \
         patch.object(subprocess, "Popen", side_effect=fake_popen):
      self.assertTrue(a.ensure_image(img, expected_layers={}))

    self.assertEqual(len(seen_overrides), 3)
    self.assertEqual([m["location"] for m in seen_overrides[0]], ["ai.omarchy.cn/omacom/omarchy-local-ai", "registry.omarchy.org/omacom/omarchy-local-ai"])
    self.assertEqual([m["location"] for m in seen_overrides[1]], ["registry.omarchy.org/omacom/omarchy-local-ai"])
    self.assertIsNone(seen_overrides[2])
    for p in override_paths:
      self.assertFalse(os.path.exists(p))

  def test_ensure_image_preserves_override_for_unmirrored_image(self):
    img = "ghcr.io/other/app@sha256:" + "f" * 64
    seen = []
    real_popen = subprocess.Popen

    def fake_popen(cmd, **kwargs):
      seen.append(kwargs.get("env", {}).get("CONTAINERS_REGISTRIES_CONF_OVERRIDE"))
      return real_popen([sys.executable, "-c", "import sys; sys.exit(0)"], **kwargs)

    with patch.dict(os.environ, {"CONTAINERS_REGISTRIES_CONF_OVERRIDE": "/custom/reg.conf"}), \
         patch.object(subprocess, "run", return_value=SimpleNamespace(returncode=1)), \
         patch.object(subprocess, "Popen", side_effect=fake_popen):
      a.ensure_image(img, expected_layers={})
    self.assertEqual(seen, ["/custom/reg.conf"])

  def test_ensure_image_cancel_does_not_step_down(self):
    reg_file = pathlib.Path(self.tmp.name) / "region"
    reg_file.write_text("global\n")
    img = "ghcr.io/omacom/omarchy-local-ai/llamacpp@sha256:" + "d" * 64
    cancel = threading.Event()
    calls = []
    real_popen = subprocess.Popen

    def fake_popen(cmd, **kwargs):
      calls.append(1)
      cancel.set()
      return real_popen([sys.executable, "-c", "import sys; sys.exit(125)"], **kwargs)

    with patch.dict(os.environ, {"OMARCHY_REGION_FILE": str(reg_file)}), \
         patch.object(subprocess, "run", return_value=SimpleNamespace(returncode=1)), \
         patch.object(subprocess, "Popen", side_effect=fake_popen):
      with self.assertRaises(a._Cancelled):
        a.ensure_image(img, expected_layers={}, cancel=cancel)
    self.assertEqual(len(calls), 1)

  def test_image_layers_prefers_mirror_hosts_and_falls_back(self):
    reg_file = pathlib.Path(self.tmp.name) / "region"
    reg_file.write_text("cn\n")
    img = "ghcr.io/omacom/omarchy-local-ai/llamacpp@sha256:" + "e" * 64
    asked = []

    def fake_registry_json(url, accept, timeout=15):
      asked.append(url)
      if url.startswith("https://ai.omarchy.cn/"):
        raise a.LocalError("timeout")
      return {"layers": [{"digest": "sha256:1111", "size": 42}]}

    with patch.dict(os.environ, {"OMARCHY_REGION_FILE": str(reg_file)}), \
         patch.object(a, "registry_json", side_effect=fake_registry_json):
      layers = a.image_layers(img)
    self.assertEqual(layers, {"sha256:1111": 42})
    self.assertEqual(len(asked), 2)
    self.assertTrue(asked[0].startswith("https://ai.omarchy.cn/v2/omacom/omarchy-local-ai/llamacpp/manifests/"))
    self.assertTrue(asked[1].startswith("https://registry.omarchy.org/v2/omacom/omarchy-local-ai/llamacpp/manifests/"))

  def test_registry_json_wraps_http_incomplete_read(self):
    with patch.object(a.urllib.request, "urlopen", side_effect=http.client.IncompleteRead(b"part", 10)):
      with self.assertRaises(a.LocalError):
        a.registry_json("https://registry.omarchy.org/v2/test", a.IMAGE_MANIFESTS)

  def test_start_records_error_when_ensure_image_fails(self):
    rid = "test-model"
    manifest = {"recipe_id": rid, "gpu": "amd", "variant": {}, "image": "ghcr.io/omacom/omarchy-local-ai/llamacpp@sha256:" + "a" * 64}
    recorded = []
    status_calls = []
    with patch.object(a, "resolve_model", return_value=manifest), \
         patch.object(a, "unit_active", return_value=False), \
         patch.object(a, "repair_unit_hooks"), \
         patch.object(a, "choose_gpu", return_value={"vendor": "amd"}), \
         patch.object(a, "evict_idle_weights"), \
         patch.object(a, "check_tiny_only"), patch.object(a, "check_headroom", return_value=(10.0, 10.0)), \
         patch.object(a, "ensure_image", side_effect=a.LocalError("pull failed", short="Image pull failed")), \
         patch.object(a, "record_error", side_effect=lambda r, msg: recorded.append((r, msg))), \
         patch.object(a, "write_status", side_effect=lambda c, p, ov=None: status_calls.append(ov)):
      with self.assertRaises(a.LocalError):
        a._start(SimpleNamespace(recipe=rid, make_room=False), {"recipes": {}, "runtimes": {}}, {})
    self.assertEqual(recorded, [(rid, "Image pull failed")])
    self.assertEqual(status_calls, [{rid: "activating"}, None])

  def test_start_rechecks_memory_only_after_a_pull(self):
    rid = "test-model"
    manifest = {"recipe_id": rid, "gpu": "amd", "variant": {}, "image": "fixture"}
    with patch.object(subprocess, "run", return_value=SimpleNamespace(returncode=0)):
      self.assertFalse(a.ensure_image(manifest["image"]))
    with (patch.object(a, "resolve_model", return_value=manifest), patch.object(a, "unit_active", return_value=False),
          patch.object(a, "repair_unit_hooks"), patch.object(a, "choose_gpu", return_value={"vendor": "amd"}),
          patch.object(a, "evict_idle_weights"), patch.object(a, "check_tiny_only"), patch.object(a, "write_status"),
          patch.object(a, "make_room", return_value=False) as make_room, patch.object(a, "record_error") as record,
          patch.object(a, "ensure_image", return_value=True),
          patch.object(a, "systemctl", side_effect=AssertionError("started without room")) as ctl,
          patch.object(a, "check_headroom", side_effect=[(16, 16), a.LocalError("No room after pull")])):
      with self.assertRaisesRegex(a.LocalError, "No room after pull"):
        a._start(SimpleNamespace(recipe=rid, make_room=True), None, {})
    make_room.assert_called_once()
    record.assert_called_once_with(rid, "No room after pull")
    ctl.assert_not_called()

  def test_render_container_and_repair_set_pull_never(self):
    rt = {
      "image": "ghcr.io/omacom/omarchy-local-ai/llamacpp@sha256:" + "a" * 64,
      "tier": "first-party", "review": "reviews/llamacpp.toml", "port": 8080,
      "health": {"probe": ["curl", "http://localhost:@PORT@/health"]},
      "command": ["llama-server"], "reserved": ["--host", "API_KEY"], "gpus": ["amd"], "run": {"devices": ["render"]},
      "inputs": {"model": {"arg": "--model"}, "ctx": {"arg": "--ctx"}, "alias": {"arg": "--alias"}, "key": {"env": "API_KEY"}},
    }
    rec = {"name": "Test", "runtime": "llamacpp", "artifacts": []}
    gpu = {"vendor": "amd", "family": "amd-strix-halo", "memory_gib": 48, "render_node": "/dev/dri/renderD128"}
    text = a.render_container("model", rec, rt, {"ctx": 4096}, {"model": "m.gguf"}, gpu, "a" * 16)
    self.assertIn("Pull=never", text)

    qdir = pathlib.Path(a.quadlet_dir())
    qdir.mkdir(parents=True, exist_ok=True)
    legacy = text.replace("Pull=never\n", "")
    pathlib.Path(a.quadlet_path("model")).write_text(legacy)
    mdir = pathlib.Path(a.models_dir())
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "model.json").write_text(json.dumps({"recipe_id": "model"}))
    with patch.object(a, "systemctl"):
      first = a.repair_unit_hooks()
      second = a.repair_unit_hooks()
    self.assertEqual(first, ["model"])
    self.assertEqual(second, [])
    self.assertIn("Pull=never", pathlib.Path(a.quadlet_path("model")).read_text())

  def test_mirror_check_verifies_v2_manifests_and_blob_ranges(self):
    blob = b"hello-blob-bytes"
    blob_d = "sha256:" + hashlib.sha256(blob).hexdigest()
    cfg = b'{"os":"linux"}'
    cfg_d = "sha256:" + hashlib.sha256(cfg).hexdigest()
    man = {
      "schemaVersion": 2,
      "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
      "config": {"digest": cfg_d, "size": len(cfg)},
      "layers": [{"digest": blob_d, "size": len(blob)}],
    }
    man_raw = json.dumps(man).encode()
    man_d = "sha256:" + hashlib.sha256(man_raw).hexdigest()
    repo = "omacom/omarchy-local-ai/llamacpp"

    objects = {
      "v2/": ("application/json", b""),
      f"v2/{repo}/manifests/{man_d}": (man["mediaType"], man_raw),
      f"v2/{repo}/blobs/{cfg_d}": ("application/octet-stream", cfg),
      f"v2/{repo}/blobs/{blob_d}": ("application/octet-stream", blob),
    }
    state = {"ignore_range": False}

    class H(http.server.BaseHTTPRequestHandler):
      def log_message(self, *args):
        pass
      def do_GET(self):
        key = self.path.lstrip("/")
        item = objects.get(key)
        if item is None:
          self.send_response(404)
          self.end_headers()
          return
        ct, data = item
        if self.headers.get("Range") == "bytes=0-0" and not state["ignore_range"]:
          self.send_response(206)
          self.send_header("Content-Type", ct)
          self.send_header("Content-Length", "1")
          self.send_header("Content-Range", f"bytes 0-0/{len(data)}")
          self.end_headers()
          self.wfile.write(data[:1])
          return
        self.send_response(200)
        self.send_header("Content-Type", ct)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    srv = _ThreadedServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    t.start()
    try:
      cat_dir = pathlib.Path(self.tmp.name) / "cat"
      (cat_dir / "runtimes").mkdir(parents=True)
      (cat_dir / "runtimes" / "llamacpp.toml").write_text(f'image = "ghcr.io/{repo}@{man_d}"\n')
      host = f"http://127.0.0.1:{srv.server_port}"
      self.assertEqual(a.cmd_mirror_check([str(cat_dir), "--host", host]), 0)

      # Server returning 200 on Range must be rejected
      state["ignore_range"] = True
      with self.assertRaises(a.LocalError):
        a.cmd_mirror_check([str(cat_dir), "--host", host])
      state["ignore_range"] = False

      # Break blob -> mirror-check must fail
      objects.pop(f"v2/{repo}/blobs/{blob_d}")
      with self.assertRaises(a.LocalError):
        a.cmd_mirror_check([str(cat_dir), "--host", host])
    finally:
      srv.shutdown()
      srv.server_close()


  def test_start_honors_stop_requested_during_ensure_image(self):
    rid = "demo-model"
    manifest = {"recipe_id": rid, "gpu": 0, "variant": {"ram_gib": 1}, "image": "ghcr.io/omacom/omarchy-local-ai/llamacpp@sha256:" + "a" * 64}
    def fake_ensure_image(_image):
      # Simulate `omarchy models stop demo-model` while unit is still inactive
      with patch.object(a, "unit_props", return_value={"ActiveState": "inactive"}),            patch.object(a, "systemctl") as stop_ctl:
        a.stop_unit(rid)
        self.assertEqual([call.args for call in stop_ctl.call_args_list], [("stop", a.unit_name(rid)), ("reset-failed", a.unit_name(rid))])
      return True
    with patch.object(a, "resolve_model", return_value=manifest),          patch.object(a, "unit_active", return_value=False),          patch.object(a, "repair_unit_hooks"),          patch.object(a, "choose_gpu", return_value={}),          patch.object(a, "write_status"),          patch.object(a, "evict_idle_weights"),          patch.object(a, "check_tiny_only"), patch.object(a, "check_headroom", return_value=(16, 16)),          patch.object(a, "ensure_image", side_effect=fake_ensure_image),          patch.object(a, "systemctl") as start_ctl:
      args = type("Args", (), {"recipe": rid, "make_room": False})()
      rc = a._start(args, None, {})
    self.assertEqual(rc, 1)
    start_ctl.assert_not_called()

if __name__ == "__main__":
  unittest.main()
