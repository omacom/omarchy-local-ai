#!/usr/bin/env python3
"""Picks the images .github/workflows/images.yml builds, from what changed, and the machine each is built on.

images.json beside this has each image's runners and the check run in it once built. An image is built when its own
folder or its own entry there changes. A change to the workflow itself, to this script or to
where base images are pulled from builds SAMPLE: between them those go through its steps. Every image is built only when
asked for ("Run workflow", all)."""
import json, os, re, subprocess, sys

TABLE = ".github/images.json"
SHARED = {".github/workflows/images.yml", ".github/images.py", ".github/buildkitd.toml"}
# Both architectures and a manifest, each group's own checks, and GitHub's runner: a few minutes each.
SAMPLE = ["voice-lite", "voice-danish-cpu", "gufo", "acestep", "tensorfold", "tensorfold-glm53"]
# Images built from another's folder, by the files they take from it.
BORROWED = {
  "voice-cuda": {"voice-server", "voice_gpu.py", "gpu-requirements.txt", "kokoro-requirements.txt"},
  "voice-rocm": {"voice-server", "voice_gpu.py", "gpu-requirements.txt", "kokoro-requirements.txt"},
  "voice-danish-cpu": {"voice-server", "voice_cpu.py", "kokoro-requirements.txt"},
  "voice-npu": {"voice-server", "voice_npu.py"},
  "voice-npu-amd": {"voice-server", "voice_npu.py"},
  "voice-npu-intel": {"voice-server", "voice_npu.py"},
  "voice-lite-kokoro-cuda": {"Containerfile", "voice-server", "requirements-cuda.txt"},
}
RUNNERS = {
  "amd64": "namespace-profile-linux-amd64-16x32",
  "arm64": "namespace-profile-linux-arm64-16x32",
  # Apple's CPUs, for the builds that mostly wait for one core: Zig compiles an engine on one, which takes the machines
  # above over twice as long as GitHub's.
  "apple": "namespace-profile-untrusted-arm64-apple-12x32",
  # For builds that run what they have just compiled for the Spark's Cortex-X925, which Namespace's ARM machines can't.
  "spark": "ubuntu-24.04-arm",
}
# Fork pull requests run on restricted profiles with no shared cache.
FORK_RUNNERS = dict(RUNNERS, amd64="namespace-profile-untrusted-amd64-16x32", arm64="namespace-profile-untrusted-arm64-apple-12x32")


def changed_images(changed, table, before):
  """The images a change to these files builds; before is the table as it was, or None."""
  names = set()
  for path in changed:
    if match := re.match(r"images/([^/]+)/(.+)", path):
      names.add(match[1])
      if match[1] == "voice-lite":
        names.update(name for name, files in BORROWED.items() if match[2] in files)
  if SHARED & set(changed) or (TABLE in changed and before is None):
    names.update(SAMPLE)
  if TABLE in changed and before is not None:
    names.update(name for name in table.keys() | before.keys() if table.get(name) != before.get(name))
  return names


def folder(name):
  return "voice-lite" if name == "voice-lite-kokoro-cuda" else name


def matrices(names, table, runners):
  """The build jobs, and the images whose architectures are joined in one manifest afterwards."""
  build, multi = [], []
  for name in sorted(names):
    kinds = table[name]["runners"]
    for kind in kinds:
      build.append({"name": name, "runner": runners[kind], "check": table[name]["check"], "arch": kind if len(kinds) > 1 else ""})
    if len(kinds) > 1:
      multi.append({"name": name})
  return build, multi


def git(*args):
  return subprocess.run(["git", *args], capture_output=True, text=True)


def main():
  env = os.environ
  event = env["EVENT"]
  table = json.load(open(TABLE))
  everything = set(os.listdir("images")) | {"voice-lite-kokoro-cuda"}
  if event == "workflow_dispatch":
    names = everything if env["WANTED"].strip() == "all" else set(env["WANTED"].split())
    if missing := sorted(name for name in names if not os.path.isdir(f"images/{folder(name)}")):
      sys.exit(f"::error::no images/{missing[0]}")
  else:
    base = env["BASE"] if event == "pull_request" else env["BEFORE"]
    diff = git("diff", "--no-renames", "--name-only", base, "HEAD")
    if diff.returncode:
      # Nothing to compare with, as after a forced push.
      names = everything
    else:
      old = git("show", f"{base}:{TABLE}")
      names = changed_images(diff.stdout.splitlines(), table, json.loads(old.stdout) if old.returncode == 0 else None)
    # A folder a change removed builds nothing.
    names = {name for name in names if os.path.isdir(f"images/{folder(name)}")}
  if unlisted := sorted(names - set(table)):
    sys.exit(f"::error file={TABLE}::images/{unlisted[0]} needs its runners and a check here")
  fork = event == "pull_request" and env["HEAD_REPO"] != env["REPO"]
  build, multi = matrices(names, table, FORK_RUNNERS if fork else RUNNERS)
  with open(env["GITHUB_OUTPUT"], "a") as out:
    for key, jobs in (("matrix", build), ("multiarch", multi)):
      print(f"{key}={json.dumps({'include': jobs})}", file=out)
    print(f"any={int(bool(build))}\nany_multiarch={int(bool(multi))}", file=out)
  print("Building:", " ".join(sorted(names)) or "nothing")


if __name__ == "__main__":
  main()
