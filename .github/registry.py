#!/usr/bin/env python3
"""Copies images, digest for digest, to registry.omarchy.org: the Cloudflare R2 bucket the engine pulls from before
ghcr.io (docs/engine.md, "Where images come from").

  registry.py copy ghcr.io/omacom/omarchy-local-ai/<name>@sha256:<digest> ...
  registry.py bases            the pinned base images the builds use, under bases/<their registry>/
  registry.py bases --list     only name them

The bucket is a registry clients only read from: each object is stored at the path a pull asks for, so nothing runs in
front of it. Blobs go up before the manifest naming them, and a manifest before the index naming it, so an image that
can be found can be pulled. Nothing there is ever overwritten.

Writing needs R2_ENDPOINT, R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY. Without them it warns and copies nothing."""
import concurrent.futures, datetime, hashlib, hmac, http.client, json, os, pathlib, re, sys, tempfile, time
import urllib.error, urllib.parse, urllib.request
import xml.etree.ElementTree as ElementTree

BUCKET = "omarchy-registry"
PUBLIC = "https://registry.omarchy.org"
OWN = "ghcr.io/omacom/omarchy-local-ai/"
INDEXES = ("application/vnd.oci.image.index.v1+json", "application/vnd.docker.distribution.manifest.list.v2+json")
MANIFESTS = ("application/vnd.oci.image.manifest.v1+json", "application/vnd.docker.distribution.manifest.v2+json")
# The architectures images are built on: a base's others stay behind.
ARCHITECTURES = ("amd64", "arm64")
REFERENCE = re.compile(r"([a-z0-9.-]+\.[a-z]+)/([a-z0-9][a-z0-9._/-]*)(?::[A-Za-z0-9._-]+)?@(sha256:[0-9a-f]{64})")
PART = 64 << 20
TRIES = 5


class RegistryError(Exception):
  pass


def parse(reference):
  match = REFERENCE.fullmatch(reference)
  if not match or ".." in reference:
    raise RegistryError(f"{reference} isn't an image pinned by digest")
  return match.groups()


def destination(host, repo):
  """The repository an image is stored under: our own under their own name, as the engine asks for them."""
  return repo if f"{host}/{repo}".startswith(OWN) else f"bases/{host}/{repo}"


def base_images(root="."):
  """The pinned images builds start from, less NVIDIA's, which .github/buildkitd.toml has fetched from its own registry."""
  root = pathlib.Path(root)
  found = set()
  for path in [*root.glob("images/*/Containerfile"), root / ".github/workflows/images.yml"]:
    for match in REFERENCE.finditer(path.read_text()):
      if not match[2].startswith("nvidia/") and not match[0].startswith(OWN):
        found.add(match[0])
  return sorted(found)


class _Redirect(urllib.request.HTTPRedirectHandler):
  """Registries answer a blob with a signed address elsewhere, which must not be sent the registry's token."""
  def redirect_request(self, request, *args):
    new = super().redirect_request(request, *args)
    if new is not None:
      new.remove_header("Authorization")
    return new


OPENER = urllib.request.build_opener(_Redirect)


def attempt(what, action):
  """Runs action until it works, waiting longer each time while the other side is busy or unreachable."""
  for tried in range(1, TRIES + 1):
    try:
      return action()
    except urllib.error.HTTPError as error:
      if (error.code < 500 and error.code not in (408, 429)) or tried == TRIES:
        raise RegistryError(f"{what}: {error} {error.read(300).decode(errors='replace')}".strip())
      reason = error
    except (OSError, http.client.HTTPException) as error:
      if tried == TRIES:
        raise RegistryError(f"{what}: {error}")
      reason = error
    print(f"  {what}: {reason}, trying again", flush=True)
    time.sleep(3 ** tried)


class Source:
  """A registry images are read from, without an account."""
  def __init__(self, host, repo, scheme="https"):
    self.base = f"{scheme}://{'registry-1.docker.io' if host == 'docker.io' else host}/v2/{repo}"
    self.token = None

  def open(self, path, accept="*/*"):
    for _ in range(2):
      headers = {"Accept": accept, "User-Agent": "omarchy-local-ai"}
      if self.token:
        headers["Authorization"] = f"Bearer {self.token}"
      try:
        return OPENER.open(urllib.request.Request(f"{self.base}/{path}", headers=headers), timeout=120)
      except urllib.error.HTTPError as error:
        challenge = dict(re.findall(r'(\w+)="([^"]*)"', error.headers.get("WWW-Authenticate", "")))
        if error.code != 401 or "realm" not in challenge:
          raise
        # Tokens last minutes, less than a large image takes, so a refused one is replaced once.
        query = urllib.parse.urlencode({key: challenge[key] for key in ("service", "scope") if key in challenge})
        with OPENER.open(f"{challenge['realm']}?{query}", timeout=60) as answer:
          answer = json.load(answer)
        self.token = answer.get("token") or answer.get("access_token")
    raise RegistryError(f"{self.base} refuses to be read without an account")

  def manifest(self, digest):
    def read():
      with self.open(f"manifests/{digest}", ", ".join(INDEXES + MANIFESTS)) as answer:
        return answer.read(), answer.headers.get("Content-Type", "").split(";")[0].strip()
    data, kind = attempt(f"reading {digest[:19]}", read)
    if sha256(data) != digest:
      raise RegistryError(f"{self.base} sent another manifest than {digest}")
    if kind not in INDEXES + MANIFESTS:
      raise RegistryError(f"{self.base} sent {digest} as {kind or 'nothing'}, which isn't an image's manifest")
    return data, kind

  def blob(self, digest, size, handle):
    def read():
      handle.seek(0)
      handle.truncate()
      sha = hashlib.sha256()
      with self.open(f"blobs/{digest}") as answer:
        while chunk := answer.read(1 << 20):
          sha.update(chunk)
          handle.write(chunk)
      handle.flush()
      if handle.tell() != size or f"sha256:{sha.hexdigest()}" != digest:
        raise OSError(f"got {handle.tell()} of {size} bytes, or the wrong ones")
    attempt(f"downloading {digest[:19]}", read)


def sha256(data):
  return "sha256:" + hashlib.sha256(data).hexdigest()


class Bucket:
  """The R2 bucket, through its S3 interface."""
  def __init__(self, endpoint, key, secret, name=BUCKET):
    self.endpoint, self.key, self.secret, self.name = endpoint.rstrip("/"), key, secret, name

  def request(self, method, path, query=None, body=b"", headers=None):
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = urllib.parse.quote(f"/{self.name}/{path}")
    query = urllib.parse.urlencode(sorted((query or {}).items()), quote_via=urllib.parse.quote)
    signed = {"host": urllib.parse.urlsplit(self.endpoint).netloc, "x-amz-content-sha256": hashlib.sha256(body).hexdigest(), "x-amz-date": now}
    names = ";".join(signed)
    scope = f"{now[:8]}/auto/s3/aws4_request"
    canonical = "\n".join([method, path, query, *(f"{name}:{value}" for name, value in signed.items()), "", names, signed["x-amz-content-sha256"]])
    signature = f"AWS4{self.secret}".encode()
    for part in (*scope.split("/"), "\n".join(["AWS4-HMAC-SHA256", now, scope, hashlib.sha256(canonical.encode()).hexdigest()])):
      signature = hmac.new(signature, part.encode(), hashlib.sha256).digest()
    headers = {**(headers or {}), **{name: value for name, value in signed.items() if name != "host"},
      "Authorization": f"AWS4-HMAC-SHA256 Credential={self.key}/{scope}, SignedHeaders={names}, Signature={signature.hex()}"}
    url = self.endpoint + path + (f"?{query}" if query else "")
    with OPENER.open(urllib.request.Request(url, data=body if method in ("PUT", "POST") else None, headers=headers, method=method), timeout=300) as answer:
      return answer.headers, answer.read()

  def stat(self, path):
    """An object's size and type, or None."""
    def head():
      try:
        headers, _ = self.request("HEAD", path)
        return int(headers["Content-Length"]), headers.get("Content-Type", "")
      except urllib.error.HTTPError as error:
        if error.code == 404:
          return None
        raise
    return attempt(f"looking for {path}", head)

  def create(self, path, size, kind, send):
    """Writes an object unless it is there. The timer that also fills the bucket may have got there first."""
    def write():
      try:
        send()
      except urllib.error.HTTPError as error:
        if error.code not in (409, 412):
          raise
    attempt(f"writing {path}", write)
    there = self.stat(path)
    if there is None or there[0] != size or there[1] != kind:
      raise RegistryError(f"{path} is {there} in the bucket, not {(size, kind)}")

  def put(self, path, data, kind):
    self.create(path, len(data), kind, lambda: self.request("PUT", path, body=data, headers={"Content-Type": kind, "If-None-Match": "*"}))

  def put_file(self, path, handle, size, kind):
    if size <= PART:
      handle.seek(0)
      return self.put(path, handle.read(), kind)
    _, answer = attempt(f"starting {path}", lambda: self.request("POST", path, {"uploads": ""}, headers={"Content-Type": kind}))
    upload = ElementTree.fromstring(answer).findtext("{*}UploadId")

    def part(number):
      data = os.pread(handle.fileno(), PART, (number - 1) * PART)
      headers, _ = attempt(f"writing part {number} of {path}", lambda: self.request("PUT", path, {"partNumber": str(number), "uploadId": upload}, data))
      return f"<Part><PartNumber>{number}</PartNumber><ETag>{headers['ETag']}</ETag></Part>"

    def finish():
      body = f"<CompleteMultipartUpload>{''.join(parts)}</CompleteMultipartUpload>".encode()
      _, answer = self.request("POST", path, {"uploadId": upload}, body, {"Content-Type": "application/xml", "If-None-Match": "*"})
      # S3 can answer 200 and only then fail.
      if b"<Error>" in answer:
        raise OSError(answer[:300].decode(errors="replace"))

    try:
      with concurrent.futures.ThreadPoolExecutor(8) as pool:
        parts = list(pool.map(part, range(1, -(-size // PART) + 1)))
      self.create(path, size, kind, finish)
    except BaseException:
      try:
        self.request("DELETE", path, {"uploadId": upload})
      except (OSError, http.client.HTTPException):
        pass
      raise


def copy(reference, bucket, scheme="https"):
  """Copies one image and returns the name it can be pulled by."""
  host, repo, digest = parse(reference)
  source = Source(host, repo, scheme)
  target = destination(host, repo)
  name = f"{target}@{digest}"
  # Written last, so with it there the rest is too.
  if bucket.stat(f"v2/{target}/manifests/{digest}"):
    print(f"{name} is there already", flush=True)
    return name
  data, kind = source.manifest(digest)
  manifests = [(digest, data, kind)]
  if kind in INDEXES:
    entries = json.loads(data)["manifests"]
    if target != repo:
      entries = [entry for entry in entries if (entry.get("platform") or {}).get("architecture") in ARCHITECTURES]
    if not entries:
      raise RegistryError(f"{reference} has no build for {' or '.join(ARCHITECTURES)}")
    manifests = [(entry["digest"], *source.manifest(entry["digest"])) for entry in entries] + manifests
  for digest, data, kind in manifests:
    if kind in MANIFESTS:
      manifest = json.loads(data)
      for blob in {blob["digest"]: blob for blob in [manifest["config"], *manifest["layers"]]}.values():
        path = f"v2/{target}/blobs/{blob['digest']}"
        there = bucket.stat(path)
        if there and there[0] == blob["size"]:
          continue
        print(f"  {blob['digest'][:19]} {blob['size'] / 1e6:.1f} MB", flush=True)
        with tempfile.TemporaryFile(dir=os.environ.get("RUNNER_TEMP")) as handle:
          source.blob(blob["digest"], blob["size"], handle)
          bucket.put_file(path, handle, blob["size"], "application/octet-stream")
    bucket.put(f"v2/{target}/manifests/{digest}", data, kind)
  print(f"{name} copied", flush=True)
  return name


def check_public(name, public=PUBLIC):
  """Asks for an image's manifest as a client would. The query passes by a "not found" Cloudflare may have kept."""
  repo, _, digest = name.partition("@")
  def read():
    request = urllib.request.Request(f"{public}/v2/{repo}/manifests/{digest}?check={time.time_ns()}", headers={"User-Agent": "omarchy-local-ai"})
    with OPENER.open(request, timeout=60) as answer:
      return answer.read()
  if sha256(attempt(f"reading {name} from {public}", read)) != digest:
    raise RegistryError(f"{public} serves another manifest for {name}")


def main(argv):
  if argv[:1] == ["copy"] and len(argv) > 1:
    references = argv[1:]
  elif argv in (["bases"], ["bases", "--list"]):
    references = base_images()
  else:
    sys.exit(__doc__)
  if argv[-1] == "--list":
    print("\n".join(references))
    return 0
  settings = [os.environ.get(name, "").strip() for name in ("R2_ENDPOINT", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")]
  if not all(settings):
    print("::warning::R2_ENDPOINT, R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY aren't all set, so nothing was copied to registry.omarchy.org")
    return 0
  bucket = Bucket(*settings)
  failed = 0
  for reference in references:
    try:
      check_public(copy(reference, bucket))
    except (RegistryError, KeyError, ValueError) as error:
      failed = 1
      print(f"::error::{reference}: {error}", flush=True)
  return failed


if __name__ == "__main__":
  sys.exit(main(sys.argv[1:]))
