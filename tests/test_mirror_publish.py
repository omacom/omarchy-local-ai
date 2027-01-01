"""Tests for .github/registry.py, which copies images to registry.omarchy.org, against a registry and a bucket served here."""
import contextlib
import hashlib
import http.server
import importlib.util
import io
import json
import os
import pathlib
import threading
import unittest
import urllib.parse
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("registry", ROOT / ".github/registry.py")
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


def digest(data):
  return "sha256:" + hashlib.sha256(data).hexdigest()


class Handler(http.server.BaseHTTPRequestHandler):
  """/v2/ is the registry, asking for a token and redirecting its blobs; /omarchy-registry/ is the bucket."""
  def log_message(self, *args):
    pass

  def answer(self, code, body=b"", **headers):
    self.send_response(code)
    for name, value in {"Content-Length": str(len(body)), **{k.replace("_", "-"): v for k, v in headers.items()}}.items():
      self.send_header(name, value)
    self.end_headers()
    if self.command != "HEAD":
      self.wfile.write(body)

  def do_GET(self):
    s, path = self.server, self.path.partition("?")[0]
    if path == "/token":
      return self.answer(200, b'{"token": "t"}')
    if path.startswith("/elsewhere/"):
      s.leaked |= "Authorization" in self.headers
      return self.answer(200, s.blobs[path.removeprefix("/elsewhere/")])
    if s.busy:
      s.busy -= 1
      return self.answer(429)
    if self.headers.get("Authorization") != "Bearer t":
      return self.answer(401, WWW_Authenticate=f'Bearer realm="http://{self.headers["Host"]}/token",service="s",scope="x"')
    kind, _, name = path.rpartition("/")
    if kind.endswith("/blobs"):
      return self.answer(307, Location=f"/elsewhere/{name}")
    data, media = s.manifests[name]
    self.answer(200, data, Content_Type=media)

  def do_HEAD(self):
    there = self.server.objects.get(urllib.parse.unquote(self.path))
    self.answer(200, there[0], Content_Type=there[1]) if there else self.answer(404)

  def write(self):
    s = self.server
    path, _, query = self.path.partition("?")
    path = urllib.parse.unquote(path)
    query = dict(urllib.parse.parse_qsl(query, keep_blank_values=True))
    body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
    if self.headers["x-amz-content-sha256"] != hashlib.sha256(body).hexdigest():
      return self.answer(400)
    if "uploads" in query:
      s.uploads["u"] = {"type": self.headers["Content-Type"]}
      return self.answer(200, b'<R xmlns="http://s3.amazonaws.com/doc/2006-03-01/"><UploadId>u</UploadId></R>')
    if "partNumber" in query:
      s.uploads["u"][int(query["partNumber"])] = body
      return self.answer(200, ETag=f'"{query["partNumber"]}"')
    if self.headers.get("If-None-Match") != "*":
      return self.answer(400)
    if path in s.objects:
      return self.answer(412)
    kind = self.headers["Content-Type"]
    if "uploadId" in query:
      upload = s.uploads.pop("u")
      kind = upload.pop("type")
      body = b"".join(upload[number] for number in sorted(upload))
    s.objects[path] = (body, kind)
    s.order.append(path)
    self.answer(200)

  do_PUT = do_POST = write

  def do_DELETE(self):
    self.server.uploads.pop("u", None)
    self.answer(204)


class TestPublish(unittest.TestCase):
  def setUp(self):
    s = self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    s.blobs, s.manifests, s.objects, s.uploads, s.order, s.busy, s.leaked = {}, {}, {}, {}, [], 0, False
    threading.Thread(target=s.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    self.address = f"127.0.0.1:{s.server_port}"
    self.bucket = r.Bucket(f"http://{self.address}", "key", "secret")
    # Every registry's address leads to the one here.
    source = r.Source.__init__
    def local(this, host, repo, scheme):
      source(this, self.address, repo, "http")
    for patcher in (patch.object(r.Source, "__init__", local), patch.object(r, "PART", 1000), patch.object(r.time, "sleep"), contextlib.redirect_stdout(io.StringIO())):
      patcher.__enter__()
      self.addCleanup(patcher.__exit__, None, None, None)
    self.addCleanup(s.server_close)
    self.addCleanup(s.shutdown)

  def image(self, *layers):
    blobs = [b"{}", *layers]
    self.server.blobs.update({digest(blob): blob for blob in blobs})
    entries = [{"digest": digest(blob), "size": len(blob)} for blob in blobs]
    return self.manifest({"config": entries[0], "layers": entries[1:]}, r.MANIFESTS[0])

  def manifest(self, content, kind):
    data = json.dumps(content).encode()
    self.server.manifests[digest(data)] = (data, kind)
    return digest(data)

  def index(self, **architectures):
    return self.manifest({"manifests": [{"digest": d, "platform": {"architecture": a}} for a, d in architectures.items()]}, r.INDEXES[0])

  def test_copies_every_byte_with_the_manifest_last(self):
    big = os.urandom(3500)
    self.server.busy = 1
    pinned = self.image(b"small", big)
    name = r.copy(f"ghcr.io/omacom/omarchy-local-ai/demo@{pinned}", self.bucket)
    self.assertEqual(name, f"omacom/omarchy-local-ai/demo@{pinned}")
    root = "/omarchy-registry/v2/omacom/omarchy-local-ai/demo"
    self.assertEqual(self.server.objects[f"{root}/blobs/{digest(big)}"], (big, "application/octet-stream"))
    self.assertEqual(self.server.objects[f"{root}/manifests/{pinned}"], self.server.manifests[pinned])
    self.assertEqual(self.server.order[-1], f"{root}/manifests/{pinned}")
    self.assertFalse(self.server.leaked, "the registry's token went to where it redirects")
    # Again: nothing is written, or read from the source.
    self.server.manifests.clear()
    written = len(self.server.order)
    r.copy(f"ghcr.io/omacom/omarchy-local-ai/demo@{pinned}", self.bucket)
    self.assertEqual(len(self.server.order), written)

  def test_base_keeps_only_the_architectures_built_on(self):
    amd, arm, other = self.image(b"amd"), self.image(b"arm"), self.image(b"s390x")
    pinned = self.index(amd64=amd, arm64=arm, s390x=other)
    r.copy(f"docker.io/library/debian:trixie-slim@{pinned}", self.bucket)
    root = "/omarchy-registry/v2/bases/docker.io/library/debian/manifests"
    self.assertEqual([path for path in self.server.order if "/manifests/" in path], [f"{root}/{d}" for d in (amd, arm, pinned)])

  def test_a_corrupt_blob_leaves_no_manifest(self):
    pinned = self.image(b"right")
    self.server.blobs[digest(b"right")] = b"wrong"
    with self.assertRaises(r.RegistryError):
      r.copy(f"ghcr.io/omacom/omarchy-local-ai/demo@{pinned}", self.bucket)
    self.assertFalse([path for path in self.server.order if "/manifests/" in path or digest(b"right") in path])

  def test_an_object_that_differs_is_refused_not_replaced(self):
    pinned = self.image(b"right")
    path = f"/omarchy-registry/v2/omacom/omarchy-local-ai/demo/blobs/{digest(b'right')}"
    self.server.objects[path] = (b"cut", "application/octet-stream")
    with self.assertRaises(r.RegistryError):
      r.copy(f"ghcr.io/omacom/omarchy-local-ai/demo@{pinned}", self.bucket)
    self.assertEqual(self.server.objects[path][0], b"cut")

  def test_only_pinned_images_are_accepted(self):
    for bad in ("ghcr.io/omacom/omarchy-local-ai/demo:latest", "debian@sha256:" + "a" * 64, "ghcr.io/../x@sha256:" + "a" * 64):
      with self.assertRaises(r.RegistryError):
        r.parse(bad)

  def test_without_credentials_it_warns_and_passes(self):
    out = io.StringIO()
    with patch.dict(os.environ, clear=True), contextlib.redirect_stdout(out):
      self.assertEqual(r.main(["copy", "ghcr.io/omacom/omarchy-local-ai/demo@sha256:" + "a" * 64]), 0)
    self.assertIn("::warning::", out.getvalue())

  def test_every_base_is_pinned_and_nvidia_stays_with_nvidia(self):
    bases = r.base_images(ROOT)
    self.assertTrue(any(base.startswith("docker.io/library/debian") for base in bases))
    self.assertTrue(any(base.startswith("docker.io/moby/buildkit:") for base in bases))
    self.assertFalse([base for base in bases if "/nvidia/" in base])


if __name__ == "__main__":
  unittest.main()
