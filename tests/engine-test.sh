#!/bin/bash

set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
export HOME="$scratch" ENGINE_ROOT="$ROOT" PYTHONDONTWRITEBYTECODE=1
export XDG_CONFIG_HOME="$HOME/.config"

python3 -I <<'PY'
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import os
import re
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from types import SimpleNamespace
from unittest.mock import MagicMock, mock_open, patch

sys.path.insert(0, os.environ["ENGINE_ROOT"])
import agent_local as a
# The machine running these tests may be in Tiny itself, or have an NPU.
real_tiny_session, a.tiny_session = a.tiny_session, lambda: False
real_npus, a.npus = a.npus, lambda: []
import runpy
bench = SimpleNamespace(**runpy.run_path(str(Path(os.environ["ENGINE_ROOT"]) / "tools/bench")))


def check(name, condition, detail=""):
  if not condition:
    print(f"not ok - {name}", file=sys.stderr)
    if detail:
      print(detail, file=sys.stderr)
    raise SystemExit(1)
  print(f"ok - {name}", flush=True)


def skip(name):
  print(f"ok - {name} # SKIP", flush=True)


def raises(name, fn, message=""):
  try:
    fn()
  except a.LocalError as error:
    check(name, message in str(error), str(error))
    return
  check(name, False, "expected LocalError")


# The launchers put the key in /tmp on a read-only root. Exercise them without a
# GPU, substituting only the container's tmpfs path and the TensorFold binary.
launchers_exercised = 0
for folder, launcher_name, server, key_name in (
  ("sdcpp-cuda", "sdcpp-serve", "sd-server", "SD_API_KEY"),
  ("sdcpp-cuda-x86", "sdcpp-serve", "sd-server", "SD_API_KEY"),
  ("stable-audio-3-vulkan", "sa3-serve", "sa3-server", "SA3_API_KEY"),
  ("tensorfold-inkling2-small", "tensorfold-serve", "tensorfold-native", "TENSORFOLD_API_KEY"),
):
  launcher = Path(os.environ["ENGINE_ROOT"]) / "images" / folder / launcher_name
  if not launcher.is_file():
    continue
  launchers_exercised += 1
  with tempfile.TemporaryDirectory() as temporary:
    tmp = Path(temporary)
    stub = tmp / server
    stub.write_text("#!/bin/sh\n" + f'test -z "${{{key_name}+set}}${{OMARCHY_LOCAL_KEY+set}}" || exit 99\n'
                    + 'printf "%s\\0" "$@"\n')
    stub.chmod(0o700)
    script = tmp / launcher_name
    script.write_text(launcher.read_text().replace("/tmp/", f"{tmp}/").replace(
      "/opt/tensorfold/native/bin/tensorfold-native", str(stub)))
    env = {"PATH": f"{tmp}:{os.defpath}", "OMARCHY_LOCAL_KEY": "engine-fixture"}
    args = ["--name", "a model"]
    command = ["/bin/sh", str(script), *args]
    for label, extra in (("a missing", {}), ("an empty", {key_name: ""})):
      refused = subprocess.run(command, env={**env, **extra}, capture_output=True)
      check(f"{folder} refuses {label} head key before exec", refused.returncode not in (0, 99))
    head = subprocess.run(command, env={**env, key_name: "fixture"}, capture_output=True)
    forwarded = head.stdout.decode().rstrip("\0").split("\0")
    check(f"{folder} forwards arguments and clears key variables", head.returncode == 0
          and forwarded[:-1] == [*args, "--api-key-file"])
    key_file = Path(forwarded[-1])
    check(f"{folder} writes the key below the container tmpfs", key_file.parent == tmp)
    check(f"{folder} writes the key with mode 0600", key_file.stat().st_mode & 0o777 == 0o600,
          oct(key_file.stat().st_mode & 0o777))
    check(f"{folder} preserves the key text", key_file.read_text().removesuffix("\n") == "fixture")
    if server == "tensorfold-native":
      peer = subprocess.run(command, env={**env, "TF_INKLING2_RANK": "1"}, capture_output=True)
      check(f"{folder} starts the peer without a key", peer.returncode == 0
            and peer.stdout.decode().rstrip("\0").split("\0") == args)
check("at least one runtime launcher is exercised", launchers_exercised > 0)

# A failed encoder must still fail the unit when the engine shuts down cleanly.
serve = Path(os.environ["ENGINE_ROOT"]) / "images/tensorfold-dsv41/scripts/serve"
if serve.is_file():
  with tempfile.TemporaryDirectory() as temporary:
    tmp = Path(temporary)
    (tmp / "encoder").write_text('for ((i=0; i<100; i++)); do [[ -e started ]] && break; sleep 0.02; done\nexit 23\n')
    engine = tmp / "tensorfold-dsv41"
    engine.write_text("#!/bin/bash\ntrap 'exit 0' TERM\ntouch started\nfor ((i=0; i<100; i++)); do sleep 0.02; done\n")
    engine.chmod(0o700)
    script = serve.read_text().replace("/opt/omarchy/engine.env", "/dev/null").replace(
      "/opt/venv/bin/python3 /opt/omarchy/vision/vision_encoder.py", "bash encoder").replace('/dev/tcp/127.0.0.1/${TF_DSV41_VISION_ADDR##*:}', '/dev/null')
    env = {"PATH": f"{tmp}:{os.defpath}", "TF_DSV41_VISION_ADDR": "localhost:1", "TF_DSV41_VISION_MAX_IMAGES": "1", "TF_DSV41_VISION_MAX_ROWS": "1"}
    result = subprocess.run(["bash", "-c", script], cwd=tmp, env=env, capture_output=True, timeout=5)
    check("an encoder crash fails the pair even if the engine exits cleanly", (tmp / "started").exists() and result.returncode != 0, result.stderr)


runtime = {
  "image": "registry.example/test/server@sha256:" + "a" * 64,
  "tier": "third-party", "review": "reviews/server.toml", "port": 8080,
  "health": {"probe": ["curl", "http://localhost:8080/health"]},
  "command": ["server"], "reserved": ["--host", "API_KEY"], "gpus": ["amd"], "run": {"devices": ["render"]},
  "inputs": {"model": {"arg": "--model"}, "draft": {"arg": "--draft"},
             "ctx": {"arg": "--ctx"}, "alias": {"arg": "--alias"}, "key": {"env": "API_KEY"}},
}
variant = {"ctx": 4096, "peak_ram_gib": 16, "peak_gpu_gib": 16}
artifact = {"repo": "test/model", "revision": "b" * 40, "license": "mit",
            "files": ["model.gguf", "tokenizer/*.json"], "model": "model.gguf"}
recipe = {"name": "Test model", "runtime": "server",
          "hardware": [{"gpu": "amd-strix-halo", "measured": "measurements/model.toml"}],
          "artifacts": [artifact], "variant": [variant]}
gpu = {"vendor": "amd", "family": "amd-strix-halo", "memory_gib": 48, "render_node": "/dev/dri/renderD128"}
profile = {"platform": "x86", "ram_class": 64, "ram_gib": 64, "gpus": [gpu]}
entry = {"gpu": gpu["family"], "ram_class": 64, "recipes": ["model"]}
check("valid recipe and runtime fixtures are accepted", not a.validate_runtime("server", runtime) and not a.validate_recipe("model", recipe, {"server": runtime}))

for rid in ("..", "a..b", "-a", "a-", ".a", "a."):
  check(f"recipe and runtime reject unsafe id {rid}", bool(a.validate_runtime(rid, runtime)) and bool(a.validate_recipe(rid, recipe, {"server": runtime})))
for name, mutate, fragment in (
  ("reserved input target", lambda r: r["inputs"].update(model={"arg": "--host"}), "targets reserved"),
  ("duplicate input target", lambda r: r["inputs"].update(alias={"arg": "--model"}), "same target"),
  ("host IPC", lambda r: r.update(run={"ipc": "host"}), "not an allowed"),
  ("privileged container", lambda r: r.update(run={"privileged": True}), "not an allowed"),
  ("command line key without opt-in", lambda r: r["inputs"].update(key={"arg": "--key"}), "key_on_cmdline = true"),
  ("a positional input other than the model", lambda r: r["inputs"].update(alias={"positional": True}), "only the model can be positional"),
  ("command line key without shell", lambda r: (r.update(key_on_cmdline=True), r["inputs"].update(key={"arg": "--key"})), "needs shell"),
):
  changed = copy.deepcopy(runtime)
  mutate(changed)
  check(f"runtime rejects {name}", any(fragment in e for e in a.validate_runtime("server", changed)))
# A key may use its own reserved environment variable, as in the valid fixture.
changed = copy.deepcopy(runtime)
changed.update(key_on_cmdline=True, shell="/bin/bash")
changed["inputs"]["key"] = {"arg": "--host"}
check("key cannot commandeer a reserved argument", any("reserved" in e for e in a.validate_runtime("server", changed)))

for flag in ("--host", "--host=0.0.0.0", "--model", "--model=other"):
  changed = copy.deepcopy(recipe)
  changed["server"] = {"args": [flag]}
  check(f"server args cannot override {flag}", any("server.args" in e for e in a.validate_recipe("model", changed, {"server": runtime})))
for name, args, fragment in (("a reserved flag", ["--host"], "reserved"), ("an input's flag", ["--model=other"], "inputs"),
                             ("a shared flag", ["--threads", "2"], "already in server.args")):
  changed = copy.deepcopy(recipe)
  changed["server"] = {"args": ["--threads", "4"]}
  changed["variant"] = [dict(variant, args=args)]
  check(f"variant args reject {name}", any(".variant[0].args" in e and fragment in e for e in a.validate_recipe("model", changed, {"server": runtime})))
changed = copy.deepcopy(recipe)
changed["variant"] = [variant, dict(variant, gpus=["apple-m3-max"])]
check("a variant may name the GPUs it is for", not a.validate_recipe("model", changed, {"server": runtime}))
for name, gpus in (("no GPU", []), ("something other than a list", "apple-m3-max"), ("an empty name", [""])):
  changed["variant"] = [variant, dict(variant, gpus=gpus)]
  check(f"variant gpus reject {name}", any(".variant[1].gpus" in e for e in a.validate_recipe("model", changed, {"server": runtime})))
for field, value in (("files", ["../weights"]), ("files", ["/weights"]), ("dest", "../outside"), ("dest", "/outside")):
  changed = copy.deepcopy(recipe)
  changed["artifacts"][0][field] = value
  check(f"artifact rejects escaping {field} {value}", any("relative path" in e for e in a.validate_recipe("model", changed, {"server": runtime})))
for role in ("model", "draft"):
  changed = copy.deepcopy(recipe)
  changed["artifacts"][0][role] = "model.gguf"
  changed["artifacts"].append(copy.deepcopy(changed["artifacts"][0]))
  check(f"duplicate {role} role is rejected", any(f".{role}: already named" in e for e in a.validate_recipe("model", changed, {"server": runtime})))
check("hardware rejects ram_class", any("per chip" in e for e in a.validate_recipe("model", dict(recipe, hardware=[{"gpu": "amd-strix-halo", "ram_class": 64, "measured": "measurements/model.toml"}]), {"server": runtime})))
check("hardware rejects duplicate chip entries", any("duplicate measurement" in e for e in a.validate_recipe("model", dict(recipe, hardware=[{"gpu": "amd-strix-halo", "measured": "measurements/model.toml"}, {"gpu": "amd-strix-halo", "measured": "measurements/model.toml"}]), {"server": runtime})))
check("hardware rejects non-string platform without crashing", any(".platform" in e for e in a.validate_recipe("model", dict(recipe, hardware=[{"gpu": "amd-strix-halo", "platform": [], "measured": "measurements/model.toml"}]), {"server": runtime})))
# A field of the wrong type is an error to report, never a traceback, and a recipe on a runtime
# that fails its own check is told so rather than checked against it.
def no_crash(validate):
  try:
    return validate()
  except Exception as error:
    return [f"crashed: {type(error).__name__}: {error}"]
for name, mutate, fragment in (
  ("devices that aren't a list", lambda r: r.update(run={"devices": 1}), ".run.devices"),
  ("an argument input that isn't a string", lambda r: r["inputs"].update(ctx={"arg": []}), "bad argument name"),
  ("an environment input that isn't a string", lambda r: r["inputs"].update(key={"env": []}), "bad environment variable name"),
  ("a paired runtime's command that isn't a list", lambda r: r.update(pair={"nodes": 2, "master_port": 29500}, run={"network": "fabric"},
                                                                       listen={"host": "--host", "port": "--port"}, command=1), ".command"),
  ("a paired runtime's reserved that isn't a list", lambda r: r.update(pair={"nodes": 2, "master_port": 29500}, run={"network": "fabric"},
                                                                        listen={"host": "--host", "port": "--port"}, reserved=1), ".reserved"),
):
  changed = copy.deepcopy(runtime)
  mutate(changed)
  found = no_crash(lambda: a.validate_runtime("server", changed))
  check(f"runtime reports {name} without crashing", any(fragment in e for e in found) and not any(e.startswith("crashed") for e in found), "\n".join(found))
for field, value in (("gpus", 1), ("inputs", 1), ("reserved", 1), ("reserved", [[]])):
  catalog = a.Catalog.__new__(a.Catalog)
  catalog.root, catalog.meta, catalog.best = None, {"schema": a.SCHEMA}, {}
  catalog.runtimes, catalog.recipes = {"server": dict(copy.deepcopy(runtime), **{field: value})}, {"model": copy.deepcopy(recipe)}
  found = no_crash(catalog.errors)
  check(f"a runtime's {field} = {value!r} fails the runtime, and its recipes say so without crashing",
        any(e.startswith("runtimes/server") for e in found) and "recipes/model.runtime: runtime 'server' doesn't validate" in found
        and not any(e.startswith("crashed") for e in found), "\n".join(found))
cpu_rt = dict(copy.deepcopy(runtime), gpus=["cpu"], run={}, port=0)
found = no_crash(lambda: a.Catalog.errors(type("C", (), {"root": None, "meta": {"schema": a.SCHEMA}, "best": {},
                 "runtimes": {"server": cpu_rt}, "recipes": {"model": dict(recipe, variant=[dict(variant, peak_gpu_gib=0)])}})()))
check("a recipe on a broken runtime isn't held to a GPU runtime's rules",
      any(".port" in e for e in found) and not any(".peak_gpu_gib" in e for e in found), "\n".join(found))
check("a recipe on a GPU runtime that validates still needs GPU memory",
      any(".peak_gpu_gib" in e for e in a.validate_recipe("model", dict(recipe, variant=[dict(variant, peak_gpu_gib=0)]), {"server": runtime})))
with tempfile.TemporaryDirectory() as root:
  os.makedirs(os.path.join(root, "reviews"))
  with open(os.path.join(root, "reviews", "r.toml"), "wb") as handle:
    handle.write(b"image = \"\xff\"\n")
  found = no_crash(lambda: a.validate_runtime("server", dict(runtime, tier="third-party", review="reviews/r.toml"), root))
  check("a review that isn't UTF-8 is reported without crashing", any(".review:" in e for e in found) and not any(e.startswith("crashed") for e in found), "\n".join(found))
for name, changed, fragment in (
  ("a runtime that isn't a name", dict(recipe, runtime=[]), "unknown runtime"),
  ("file patterns that aren't strings", dict(recipe, artifacts=[dict(artifact, files=[1, {}, "model.gguf"])]), ".files[0]"),
):
  found = no_crash(lambda: a.validate_recipe("model", changed, {"server": runtime}))
  check(f"recipe reports {name} without crashing", any(fragment in e for e in found) and not any(e.startswith("crashed") for e in found), "\n".join(found))
for name, best, recipes, fragment in (
  ("a recipe name that isn't a string", {"class": [dict(entry, recipes=[{}])]}, {"model": recipe}, "unknown recipe"),
  ("a recipe whose hardware isn't a list", {"class": [entry]}, {"model": dict(recipe, hardware=1)}, "no measured"),
  ("a recipe whose GPU isn't a string", {"class": [entry]}, {"model": dict(recipe, hardware=[{"gpu": [], "measured": "m.toml"}])}, "no measured"),
):
  found = no_crash(lambda: a.validate_best(best, recipes))
  check(f"best.toml reports {name} without crashing", any(fragment in e for e in found) and not any(e.startswith("crashed") for e in found), "\n".join(found))
check("identical best selectors are rejected", any("same selectors" in e for e in a.validate_best({"class": [entry, entry]}, {"model": recipe})))
check("best accepts another RAM class for a measured GPU", not a.validate_best({"class": [dict(entry, ram_class=128)]}, {"model": recipe}))
check("best cannot recommend on an unmeasured GPU", any("no measured" in e for e in a.validate_best({"class": [dict(entry, gpu="nvidia-gb10")]}, {"model": recipe})))

catalog = SimpleNamespace(recipes={"model": copy.deepcopy(recipe)}, runtimes={"server": runtime}, best={"class": [entry]})
check("best requires the same GPU", a.match_class({"class": [entry]}, profile, dict(gpu, family="other")) is None)
check("a smaller machine doesn't take a bigger one's best", a.match_class({"class": [dict(entry, ram_class=128)]}, profile, gpu) is None)
check("a bigger machine takes the nearest smaller class's best", a.match_class({"class": [dict(entry, ram_class=32), entry]}, dict(profile, ram_class=192), gpu)["ram_class"] == 64)
check("a bigger machine keeps its own best", a.match_class({"class": [entry, dict(entry, ram_class=128, recipes=["other"])]}, dict(profile, ram_class=128), gpu)["recipes"] == ["other"])
check("a kind a bigger class doesn't list comes from a smaller one", a.match_class({"class": [dict(entry, music=["song"]), dict(entry, ram_class=128, recipes=["other"])]}, dict(profile, ram_class=128), gpu, "music")["music"] == ["song"])
check("best requires a GPU selector", any(".gpu" in e for e in a.validate_best({"class": [{"ram_class": 64, "recipes": ["model"]}]}, {"model": recipe})))
check("best rejects platform selectors", any(".platform" in e for e in a.validate_best({"class": [dict(entry, platform="x86")]}, {"model": recipe})))
catalog.recipes["model"]["variant"] = [variant, dict(variant, ctx=8192), dict(variant, ctx=16384, peak_ram_gib=60)]
check("largest fitting context wins", a.resolve_best(catalog, profile, gpu)[1]["ctx"] == 8192)
small = dict(variant, ctx=8192, args=["--parallel", "1"])
catalog.recipes["model"]["variant"] = [small, dict(variant, ctx=16384, peak_ram_gib=60, args=["--parallel", "3"])]
picked = a.resolve_best(catalog, profile, gpu)[1]
check("a smaller machine falls back to the variant sized for it", picked is small)
catalog.recipes["model"]["variant"] = [dict(small, ctx=16384, peak_ram_gib=40), dict(small, ctx=16384, peak_ram_gib=60, args=["--parallel", "3"])]
check("at the same context a smaller machine takes the smaller setup", a.resolve_best(catalog, profile, gpu)[1]["peak_ram_gib"] == 40)
check("at the same context a larger machine takes the larger setup", a.resolve_best(catalog, dict(profile, ram_gib=128), dict(gpu, memory_gib=96))[1]["args"] == ["--parallel", "3"])
_, argv, _, _ = a.server_invocation(runtime, dict(recipe, server={"args": ["--vision"]}), picked, {"model": "w"}, "model")
check("a variant's args follow the shared server args", argv[-3:] == ["--vision", "--parallel", "1"])
for reason, bad in (("non-fitting variants", dict(recipe, variant=[dict(variant, peak_gpu_gib=100)])),
                    ("a runtime that doesn't run on this GPU", dict(recipe, runtime="nvidia-only"))):
  catalog.runtimes["nvidia-only"] = dict(runtime, run={"devices": ["cdi-nvidia"]}, gpus=["nvidia"])
  catalog.recipes["first"] = bad
  catalog.best = {"class": [dict(entry, recipes=["first", "model"])]}
  result = a.resolve_best(catalog, profile, gpu)
  check(f"best falls through {reason}", result[0] == "model" and result[2][0][0] == "first")
catalog.recipes["first"] = recipe
catalog.recipes["model"]["variant"] = [variant, dict(variant, ctx=8192)]
result = a.resolve_best(catalog, profile, gpu, ctx=8192)
check("best falls through a recipe without the requested context", result[0] == "model" and result[1]["ctx"] == 8192 and "ctx 8192" in result[2][0][1])
catalog.best = {"class": []}
try:
  a.resolve_best(catalog, profile, gpu)
except a.LocalError as error:
  check("missing recommendation reports the profile", all(str(v) in str(error) for v in (gpu["family"], 64, "x86")))
else:
  check("missing recommendation raises", False)
rival = dict(gpu, family="amd-other")
tied = dict(profile, gpus=[gpu, rival])
check("the first of two GPUs tied for memory is chosen, unless --gpu names the other",
      a.choose_gpu(tied) == gpu and a.choose_gpu(tied, "amd-other") == rival)

# Several discrete cards: a setup without --gpu goes where it has room.
nv_card = lambda family, uuid, gib: {"vendor": "nvidia", "family": family, "render_node": "", "unified": False, "memory_gib": gib,
                                    "max_memory_gib": gib, "vram_class": int(gib), "compute_cap": "8.9", "nvidia_uuid": uuid}
nv_big, nv_small, nv_twin = nv_card("nvidia-rtx4090", "GPU-big", 24.0), nv_card("nvidia-rtx3080-ti", "GPU-small", 12.0), nv_card("nvidia-rtx4090", "GPU-twin", 24.0)
two_cards = {"platform": "x86", "ram_gib": 64.0, "ram_class": 64, "gpus": [nv_big, nv_small]}
cards_cat = SimpleNamespace(root="", best={"class": []}, runtimes={"cuda-x86": dict(runtime, gpus=["nvidia-discrete"], compute_caps=["8.9"])},
                            recipes={"cards": {"name": "Cards", "kind": "text", "runtime": "cuda-x86", "variant": [
                              {"ctx": 131072, "peak_ram_gib": 4, "peak_gpu_gib": 11}, {"ctx": 65536, "peak_ram_gib": 4, "peak_gpu_gib": 8}]}})
def card_placed(free, held=None, cards=two_cards, ctx=None, manifest=None):
  with (patch.object(a, "free_memory", side_effect=lambda card: (50.0, free[card["nvidia_uuid"]])),
        patch.object(a, "local_held_vram_gib", side_effect=lambda card: (held or {}).get(card["nvidia_uuid"], 0.0)),
        patch.object(a, "load_model", return_value=manifest)):
    return a.roomiest_card(cards_cat, "cards", cards, cards["gpus"][0], ctx)["nvidia_uuid"]
check("a setup goes to the strongest card while it has room", card_placed({"GPU-big": 20.0, "GPU-small": 11.6}) == "GPU-big")
check("a setup goes to the second card when the first is busy, with a smaller variant if need be",
      card_placed({"GPU-big": 6.0, "GPU-small": 11.6}) == "GPU-small" and card_placed({"GPU-big": 6.0, "GPU-small": 9.0}) == "GPU-small")
check("a card free now beats one that local models would have to leave, which beats none",
      card_placed({"GPU-big": 6.0, "GPU-small": 11.6}, {"GPU-big": 16.0}) == "GPU-small"
      and card_placed({"GPU-big": 6.0, "GPU-small": 9.0}, {"GPU-big": 16.0}, ctx=131072) == "GPU-big"
      and card_placed({"GPU-big": 6.0, "GPU-small": 6.0}) == "GPU-big")
check("a model set up on a card stays there when set up again",
      card_placed({"GPU-big": 6.0, "GPU-small": 11.6}, manifest={"gpu": "nvidia-rtx4090", "gpu_device": "GPU-big"}) == "GPU-big")
check("a model whose card is gone goes to the card with room",
      card_placed({"GPU-big": 6.0, "GPU-small": 11.6}, manifest={"gpu": "nvidia-rtx5090", "gpu_device": "GPU-gone"}) == "GPU-small")
twins = dict(two_cards, gpus=[nv_big, nv_twin])
check("two cards of one family are told apart by id, and a replaced card gives way to its family",
      card_placed({"GPU-big": 6.0, "GPU-twin": 20.0}, cards=twins) == "GPU-twin" and a.choose_gpu(twins, "GPU-twin") is nv_twin
      and a.manifest_gpu(twins, {"gpu": "nvidia-rtx4090", "gpu_device": "GPU-twin"}) is nv_twin
      and a.manifest_gpu(two_cards, {"gpu": "nvidia-rtx4090", "gpu_device": "GPU-twin"}) is nv_big)
with (patch.object(a, "load_catalog", return_value=cards_cat), patch.object(a, "machine_profile", return_value=two_cards),
      patch.object(a, "free_memory", side_effect=lambda card: (50.0, {"GPU-big": 6.0, "GPU-small": 9.0}[card["nvidia_uuid"]])),
      patch.object(a, "local_held_vram_gib", return_value=0.0), patch.object(a, "load_measurement", return_value={}), patch.object(a, "detach_use", return_value=0) as detached):
  a.cmd_use(["cards", "--detach"])
  placed = detached.call_args.kwargs
  check("use sets up on the card with room", placed["gpu"] is nv_small and placed["variant"]["ctx"] == 65536, repr(placed))
  raises("--gpu keeps to the card it names, even one without room",
         lambda: a.cmd_use(["cards", "--detach", "--gpu", "nvidia-rtx4090"]), "needs 11 GiB of GPU memory, and other apps leave 6.0 GiB")

with patch.object(a, "platform_name", return_value="aarch64-n1x"), patch.object(a, "amd_gpus", return_value=[]), patch.object(a, "intel_gpus", return_value=[]), patch.object(a, "apple_gpus", return_value=[]), patch.object(a, "meminfo", return_value={"MemTotal": 120 * 2**30}), \
     patch.object(a, "_nvidia_smi", return_value=[]):
  n1x = a.machine_profile()
check("an N1x laptop has a unified NVIDIA GPU of its own family", n1x["ram_class"] == 128 and [(g["vendor"], g["family"], g["memory_gib"]) for g in n1x["gpus"]] == [("nvidia", "nvidia-n1x", 120)])
spark = dict(recipe, hardware=[{"gpu": "nvidia-gb10", "measured": "measurements/model.toml"}])
check("an N1x runs what a GB10 with the same memory runs", a.runtime_supports(dict(runtime, gpus=["nvidia-gb10"]), n1x["gpus"][0]) and a.match_class({"class": [dict(entry, gpu="nvidia-gb10", ram_class=128)]}, n1x, n1x["gpus"][0]) is not None)
check("best treats the N1x and GB10 as one class", any("same selectors" in e for e in a.validate_best({"class": [dict(entry, gpu="nvidia-gb10", ram_class=128, recipes=["spark"]), dict(entry, gpu="nvidia-n1x", ram_class=128, recipes=["spark"])]}, {"spark": spark})))
spark_48 = dict(entry, gpu="nvidia-gb10", ram_class=48, recipes=["spark"])
check("best accepts the 48 GB RTX Spark class", not a.validate_best({"class": [spark_48]}, {"spark": spark}))
bounded_spark_catalog = a.load_catalog()
spark_48_picks = {
    "recipes": "muse-glimmer-1.5-30b-basalt-cuda",
    "voice_brains": "muse-glimmer-1.5-30b-basalt-cuda",
    "images": "flux2-klein-4b-sdcpp-cuda",
    "videos": "minimax-h3-sdcpp-cuda-bounded",
    "music": "ace-step-1.5-turbo-acestep-cuda",
}
with patch.object(a, "amd_gpus", return_value=[]), patch.object(a, "intel_gpus", return_value=[]), \
     patch.object(a, "apple_gpus", return_value=[]), patch.object(a, "nvidia_gpus", return_value=[]), patch.object(a, "cached_pair", return_value=None), \
     patch.object(a.platform, "machine", return_value="aarch64"), patch.object(a, "_nvidia_smi", return_value=[]), \
     patch.object(a, "meminfo", return_value={"MemTotal": 43_494_088 * 1024}):
  for spark_platform in ("aarch64-n1x", "aarch64-gb10", "x86"):
    with patch.object(a, "platform_name", return_value=spark_platform):
      capped_spark = a.machine_profile()
      with patch.object(a, "meminfo", return_value={"MemTotal": 60_315_896 * 1024}):
        stock_spark = a.machine_profile()
    if spark_platform == "x86":
      check("other platforms still classify 41.48 GiB of visible RAM as 64 GB", capped_spark["ram_class"] == 64)
      continue
    check(f"{spark_platform} classifies 41.48 GiB visible as 48 GB", capped_spark["ram_class"] == 48)
    for field, recipe_id in spark_48_picks.items():
      check(f"{spark_platform} selects the 48 GB Spark pick for {field}",
            a.resolve_best(bounded_spark_catalog, capped_spark, field=field)[0] == recipe_id)
    for spark_profile in (capped_spark, stock_spark):
      check(f"{spark_platform} retains the GPU Danish voice at {spark_profile['ram_class']} GB",
            a.resolve_best(bounded_spark_catalog, spark_profile, field="voice", language="da")[0] == "edda-supertonic-voice-gb10")
    check(f"{spark_platform} retains the 64 GB text and video picks at 57.52 GiB visible",
          stock_spark["ram_class"] == 64 and a.resolve_best(bounded_spark_catalog, stock_spark)[0] == "muse-glimmer-1.5-30b-basalt-cuda"
          and a.resolve_best(bounded_spark_catalog, stock_spark, field="videos")[0] == "minimax-h3-sdcpp-cuda")
    voice_pick, voice_variant, _, _ = a.resolve_best(bounded_spark_catalog, stock_spark, field="voice_brains")
    check(f"{spark_platform} selects Glimmer's 262K Voice preset at 57.52 GiB visible",
          voice_pick == "muse-glimmer-1.5-30b-basalt-cuda" and voice_variant["ctx"] == 262144
          and voice_variant["peak_ram_gib"] == 24)
    check(f"{spark_platform} offers Glimmer, then Inkling and Qwen4, for Voice at 64 GB",
          a.voice_brain_recommendations(bounded_spark_catalog, stock_spark)
          == ["muse-glimmer-1.5-30b-basalt-cuda", "inkling-2-mini-tensorfold", "qwen4-35b-a3b-llamacpp-cuda"])
spark_qwen = "qwen4-35b-a3b-iq3xxs-llamacpp-cuda-arm64"
experimental_qwen = "qwen4-35b-a3b-iq3s-llamacpp-cuda-arm64"
spark_inkling = "inkling-2-mini-iq3s-llamacpp-cuda-arm64"
with patch.object(a, "amd_gpus", return_value=[]), patch.object(a, "intel_gpus", return_value=[]), \
     patch.object(a, "apple_gpus", return_value=[]), patch.object(a, "cached_pair", return_value=None), \
     patch.object(a, "_nvidia_smi", return_value=[]), \
     patch.object(a.platform, "machine", return_value="aarch64"):
  with patch.object(a, "platform_name", return_value="aarch64-n1x"), \
       patch.object(a, "meminfo", return_value={"MemTotal": 26_661_776 * 1024}):
    bounded_n1x = a.machine_profile()
  with patch.object(a, "platform_name", return_value="aarch64-gb10"), \
       patch.object(a, "meminfo", return_value={"MemTotal": 30 * 2**30}):
    bounded_gb10 = a.machine_profile()
bounded_gpu = bounded_n1x["gpus"][0]
for image_id, image_peak in (("flux2-klein-4b-sdcpp-cuda", 14.30), ("z-image-turbo-sdcpp-cuda", 15.65)):
  image_variant, _ = a.pick_variant(bounded_spark_catalog.recipes[image_id], bounded_n1x, bounded_gpu)
  check(f"{image_id} budgets for its 48 GB measured peak and still fits the 32 GB capped N1x",
        image_variant is not None and image_variant["peak_ram_gib"] >= image_peak)
with patch.object(a.platform, "machine", return_value="aarch64"):
  for spark_profile in (bounded_n1x, bounded_gb10):
    for field in ("recipes", "voice_brains"):
      pick, picked_variant, skipped, spark_gpu = a.resolve_best(bounded_spark_catalog, spark_profile, field=field)
      check(f"{spark_profile['platform']} selects 128K Qwen4 for {field}",
            pick == spark_qwen and picked_variant["ctx"] == 131072,
            f"Selected {pick} at {picked_variant['ctx']} tokens on {spark_gpu['family']}, skipped {skipped!r}")
    check(f"{spark_profile['platform']} keeps Inkling as the second Voice-brain pick",
          a.voice_brain_recommendations(bounded_spark_catalog, spark_profile) == [spark_qwen, spark_inkling])
  inkling_pick, inkling_variant, _, _ = a.resolve_best(bounded_spark_catalog, bounded_n1x, ctx=65536)
  trial_variant, _ = a.compatibility(bounded_spark_catalog, experimental_qwen, bounded_n1x, bounded_gpu)
  spark_rows = {row["id"]: row for row in a.recipe_listing(bounded_spark_catalog, bounded_n1x, experimental=True)}
  default_spark_rows = {row["id"]: row for row in a.recipe_listing(bounded_spark_catalog, bounded_n1x)}
check("the capped N1x falls back to Inkling when 64K is requested",
      inkling_pick == spark_inkling and inkling_variant["ctx"] == 65536
      and inkling_variant["peak_ram_gib"] + a.RESERVE_GIB <= bounded_n1x["ram_gib"]
      and "n1x_desktop_reserve_gib" not in inkling_variant)
check("the capped N1x lists Qwen4 IQ3_XXS as the text recommendation",
      default_spark_rows[spark_qwen]["available"] and default_spark_rows[spark_qwen]["best"])
check("64K experimental Qwen4 fits by recipe ID and the listing offers IQ3_XXS",
      trial_variant is not None and trial_variant["ctx"] == 65536
      and spark_rows[experimental_qwen]["experimental"] and not spark_rows[experimental_qwen]["available"]
      and not spark_rows[experimental_qwen]["best"] and experimental_qwen not in default_spark_rows)
qwen_recipe = bounded_spark_catalog.recipes[spark_qwen]
qwen_variant = qwen_recipe["variant"][0]
check("the reduced reserve follows the N1x platform and still requires adequate RAM",
      a.fits(qwen_variant, bounded_n1x, bounded_gb10["gpus"][0])[0]
      and not a.fits(qwen_variant, dict(bounded_gb10, ram_gib=bounded_n1x["ram_gib"]), bounded_gb10["gpus"][0])[0]
      and not a.fits(qwen_variant, dict(bounded_n1x, ram_gib=25), bounded_gpu)[0])
tiny_id = "deepseek-v4.1-flash-tensorfold"
tiny_recipe = bounded_spark_catalog.recipes[tiny_id]
tiny_variant = tiny_recipe["variant"][0]
real_spark = dict(bounded_gb10, ram_gib=121.92, gpus=[dict(bounded_gb10["gpus"][0], family="nvidia-gb10", memory_gib=121.92, max_memory_gib=121.92)])
spark_in_tiny = dict(real_spark, tiny=True)
desktop_ok, desktop_reason = a.fits(tiny_variant, real_spark, real_spark["gpus"][0])
check("the one-Spark DeepSeek fits in Tiny only", a.fits(tiny_variant, spark_in_tiny, real_spark["gpus"][0])[0] and not desktop_ok)
check("the full desktop's refusal points to Tiny", "plus 8 GiB" in desktop_reason and "omarchy system tiny on" in desktop_reason, desktop_reason)
smaller_ok, smaller_reason = a.fits(tiny_variant, dict(spark_in_tiny, ram_gib=119.9), real_spark["gpus"][0])
check("Tiny still keeps its own reserve, and no hint where Tiny wouldn't help", not smaller_ok and "plus 6 GiB" in smaller_reason and "tiny on" not in smaller_reason, smaller_reason)
for tiny_mode, reserve in ((False, 8), (True, 6)):
  mode_spark = dict(real_spark, tiny=tiny_mode)
  check(f"every recipe leaves {reserve} GiB {'in Tiny' if tiny_mode else 'on the full desktop'}",
        a.fits({"peak_ram_gib": 121.9 - reserve, "peak_gpu_gib": 0}, mode_spark, real_spark["gpus"][0])[0]
        and not a.fits({"peak_ram_gib": 122 - reserve, "peak_gpu_gib": 0}, mode_spark, real_spark["gpus"][0])[0])
check("an N1x recipe's smaller reserve still counts in Tiny", a.fits(qwen_variant, dict(bounded_n1x, tiny=True), bounded_gpu)[0])
with patch.object(a, "free_memory", return_value=(118.0, 118.0)):
  check("the panel refuses on the desktop a model that fits only in Tiny, whatever is free",
        a.start_fit({"variant": tiny_variant, "gpu": "nvidia-gb10"}, real_spark) == (False, "Fits only in Tiny")
        and a.start_fit({"variant": tiny_variant, "gpu": "nvidia-gb10"}, spark_in_tiny) == (True, ""))
raises("so does a start, naming Tiny", lambda: a.check_tiny_only(tiny_variant, real_spark, real_spark["gpus"][0]), "omarchy system tiny on")
check("a start in Tiny, and one that Tiny wouldn't help, are left to the other checks",
      a.check_tiny_only(tiny_variant, spark_in_tiny, real_spark["gpus"][0]) is None
      and a.check_tiny_only(dict(tiny_variant, peak_ram_gib=200), real_spark, real_spark["gpus"][0]) is None)
tiny_manifest = {"recipe_id": tiny_id, "recipe": tiny_recipe, "variant": tiny_variant, "gpu": "nvidia-gb10"}
for make_room in (False, True):
  with patch.object(a, "resolve_model", return_value=tiny_manifest), patch.object(a, "unit_active", return_value=False), patch.object(a, "repair_unit_hooks"), \
       patch.object(a, "clear_error"), patch.object(a, "write_status"), patch.object(a, "evict_idle_weights"), patch.object(a, "record_error") as recorded, \
       patch.object(a, "make_room") as roomed, patch.object(a, "check_headroom") as headroom:
    raises(f"models start{' --make-room' if make_room else ''} on the desktop refuses it",
           lambda: a._start(SimpleNamespace(recipe=tiny_id, make_room=make_room), bounded_spark_catalog, real_spark), "it fits in Tiny")
    check("before stopping other models", not roomed.called and not headroom.called and recorded.call_args.args == (tiny_id, "Fits only in Tiny"))
tiny_halo = {"vendor": "amd", "family": "amd-strix-halo", "memory_gib": 31.6, "unified": True, "max_memory_gib": 54}
halo_machine = {"platform": "x86", "ram_gib": 62.0, "gpus": [tiny_halo]}
halo_variant = {"peak_ram_gib": 55.5, "peak_gpu_gib": 55.5}
check("an AMD GPU's limit follows Tiny too",
      a.gpu_memory_ceiling_gib(tiny_halo, 62.0) == 54 and a.gpu_memory_ceiling_gib(tiny_halo, 62.0, True) == 56
      and a.fits(halo_variant, dict(halo_machine, tiny=True), tiny_halo)[0] and "tiny on" in a.fits(halo_variant, halo_machine, tiny_halo)[1]
      and a.gpu_pages_limit(62 * 2**30, True) - a.gpu_pages_limit(62 * 2**30) == 2 * 2**30 // os.sysconf("SC_PAGE_SIZE"))
for peer_tiny, admitted in ((True, True), (False, False), (None, False)):
  peer_node = {"ram_available": 107 * 2**30, "ram_free": 107 * 2**30, "host": "spark-2"} | ({} if peer_tiny is None else {"tiny": peer_tiny})
  with patch.object(a, "pair_python", return_value=peer_node):
    try:
      a.peer_headroom("peer", {"peak_ram_gib": 100})
      went = True
    except a.LocalError:
      went = False
  check(f"a peer keeps its own mode's reserve (tiny: {peer_tiny})", went == admitted)
with tempfile.TemporaryDirectory() as runtime_dir, patch.dict(os.environ, {"XDG_RUNTIME_DIR": runtime_dir}):
  before_marker = real_tiny_session()
  Path(runtime_dir, "omarchy-tiny").touch()
  check("Tiny is read from this boot's marker", not before_marker and real_tiny_session())
  with patch.object(a, "tiny_session", real_tiny_session):
    check("and the machine's profile says so", a.machine_profile().get("tiny") is True)
check("a non-experimental recipe must reserve at least 6 GiB on N1x",
      any("must be at least 6" in error for error in
          a.validate_recipe(spark_qwen, dict(qwen_recipe, variant=[dict(qwen_variant, n1x_desktop_reserve_gib=5)]),
                            bounded_spark_catalog.runtimes)))
check("a non-experimental recipe needs native N1x evidence to override the reserve",
      any("requires an N1x measurement" in error for error in
          a.validate_recipe(spark_qwen, dict(qwen_recipe, hardware=[dict(qwen_recipe["hardware"][0], gpu="nvidia-gb10")]),
                            bounded_spark_catalog.runtimes)))

# Families that share a class may each have a measurement: a machine shows its own family's,
# and one chip measurement applies across every RAM class.
shared = Path(os.environ["HOME"]) / "shared-measurements"
shared.mkdir()
for family, speed in (("gb10", 60.0), ("n1x", 50.0), ("halo", 73.3)):
  (shared / f"{family}.toml").write_text(f"[long]\ndecode_tok_s = {speed}\n")
both_measured = {"hardware": [{"gpu": "nvidia-gb10", "measured": "gb10.toml"}, {"gpu": "nvidia-n1x", "measured": "n1x.toml"}]}
speeds = [a.load_measurement(SimpleNamespace(root=str(shared)), recipe, {"ram_class": 128, "platform": "aarch64"}, {"family": family})["long"]["decode_tok_s"]
          for recipe, family in ((both_measured, "nvidia-n1x"), (both_measured, "nvidia-gb10"), ({"hardware": both_measured["hardware"][:1]}, "nvidia-n1x"))]
check("a machine shows its own family's measurement, else its class's", speeds == [50.0, 60.0, 60.0], str(speeds))
halo_measured = {"hardware": [{"gpu": "amd-strix-halo", "measured": "halo.toml"}]}
chip_speeds = [
  a.load_measurement(SimpleNamespace(root=str(shared)), halo_measured, {"ram_class": ram, "platform": "x86"}, {"family": "amd-strix-halo"})["long"]["decode_tok_s"]
  for ram in (64, 128, 192)
]
check("a chip's measurement applies across every RAM class", chip_speeds == [73.3, 73.3, 73.3], str(chip_speeds))
# An Intel laptop: integrated graphics on the xe driver counts as a GPU.
drm = Path(os.environ["HOME"]) / "intel-drm"
for driver in ("xe", "i915"):
  (drm / "drivers" / driver).mkdir(parents=True)
for address, render, device in (("0000:00:02.0", "renderD128", "0xb080"), ("0000:03:00.0", "renderD129", "0xb080")):
  (drm / "devices" / address).mkdir(parents=True)
  (drm / "devices" / address / "vendor").write_text("0x8086\n")
  (drm / "devices" / address / "device").write_text(device + "\n")
  (drm / "devices" / address / "driver").symlink_to(drm / "drivers" / "xe")
  (drm / render).mkdir()
  (drm / render / "device").symlink_to(drm / "devices" / address)
with patch.object(a, "TTM_PAGES_LIMIT", str(drm / "no-limit")), patch.object(a, "xe_vram", return_value=None):
  arc = a.intel_gpus(64, str(drm))
with patch.object(a, "TTM_PAGES_LIMIT", str(drm / "no-limit")), \
     patch.object(a, "xe_vram", side_effect=lambda node: (int(11.93 * 2**30), 2**29) if node == "/dev/dri/renderD129" else None):
  arc_card = a.intel_gpus(64, str(drm))
check("an Arc card on xe is a discrete GPU judged by the VRAM xe reports, beside the unified iGPU",
      [(g["render_node"], g["unified"], g["memory_gib"], g.get("vram_class"), g.get("pdev")) for g in arc_card] == [
        ("/dev/dri/renderD128", True, 48, None, None), ("/dev/dri/renderD129", False, 11.93, 12, "0000:03:00.0")]
      and a.discrete_gpu(arc_card[1]) and not a.discrete_gpu(arc_card[0]), str(arc_card))
with patch.object(a, "xe_vram", return_value=(int(11.93 * 2**30), 2**29)), patch.object(a, "meminfo", return_value={"MemAvailable": 40 * 2**30}):
  check("free memory on an Arc card is the VRAM xe reports less what it reports used",
        a.free_memory(arc_card[1])[0] == 40.0 and abs(a.free_memory(arc_card[1])[1] - 11.43) < 0.01)
check("an Arc card's ceiling is its VRAM, not a share of RAM", a.gpu_memory_ceiling_gib(arc_card[1], 64) == 11.93)
check("xe's memory query on something that isn't an xe render node gives nothing", a.xe_vram(os.devnull) is None and a.xe_vram("/nonexistent") is None)
check("an Arc B390 is a unified GPU with three quarters of RAM, and a card beside it is not", [(g["family"], g["render_node"], g["memory_gib"]) for g in arc] == [("intel-arc-b390", "/dev/dri/renderD128", 48)])
(drm / "pages-limit").write_text(str(32 * 2**30 // os.sysconf("SC_PAGE_SIZE")))
with patch.object(a, "TTM_PAGES_LIMIT", str(drm / "pages-limit")):
  check("the kernel's page limit caps what an Intel GPU addresses", a.intel_gpus(64, str(drm))[0]["memory_gib"] == 32)
with patch.object(a, "meminfo", return_value={"MemAvailable": 20 * 2**30, "GPUReclaim": 28 * 2**30, "GPUActive": 2 * 2**30}):
  check("memory a GPU driver pooled counts as free, and what it holds as used", a.free_memory(arc[0]) == (48, 46))
with patch.object(a, "meminfo", return_value={"MemTotal": 32 * 2**30, "MemAvailable": 19 * 2**30, "MemFree": 5 * 2**30, "GPUReclaim": 129 * 2**30}):
  check("a GPU pool larger than RAM counts as no more than the RAM it could be", a.free_memory(arc[0]) == (32, 48))
(drm / "devices" / "0000:00:02.0" / "device").write_text("0x64a0\n")
with patch.object(a, "TTM_PAGES_LIMIT", str(drm / "no-limit")):
  arc140v = a.intel_gpus(32, str(drm))
check("an Arc 140V (Lunar Lake 0x64a0) is named intel-arc-140v", [(g["family"], g["memory_gib"]) for g in arc140v] == [("intel-arc-140v", 24)])
(drm / "devices" / "0000:00:02.0" / "device").write_text("0x6420\n")
with patch.object(a, "TTM_PAGES_LIMIT", str(drm / "no-limit")):
  lunar = a.intel_gpus(64, str(drm))
check("integrated graphics on xe with no name of its own is named by its device id", [g["family"] for g in lunar] == ["intel-xe-6420"])
(drm / "devices" / "0000:00:02.0" / "driver").unlink()
(drm / "devices" / "0000:00:02.0" / "driver").symlink_to(drm / "drivers" / "i915")
check("integrated graphics on the older i915 driver is no GPU", a.intel_gpus(64, str(drm)) == [])

# Apple Silicon: the SoC GPU is one unified render node, named by its chip, on the
# apple/asahi/aurora drivers. The device tree names the chip; the kernel's aurora limits bound it.
(drm / "drivers" / "apple").mkdir()
(drm / "drivers" / "aurora").mkdir()
for render, driver in (("renderD130", "apple"), ("renderD131", "aurora")):
  (drm / render).mkdir()
  (drm / render / "device").mkdir()
  (drm / render / "device" / "driver").symlink_to(drm / "drivers" / driver)
(drm / "compatible").write_bytes(b"apple,j415s\0apple,t6001\0apple,arm-platform\0")
with patch.object(a, "_read", side_effect=lambda p, d="": "" if p == "/proc/cmdline" else d):
  apple = a.apple_gpus(64, str(drm), str(drm))
check("the Apple GPU on Linux is one unified GPU named by its chip, on any Apple driver",
      len(apple) == 1 and apple[0]["vendor"] == "apple" and apple[0]["family"] == "apple-m1-max"
      and apple[0]["unified"] and apple[0]["memory_gib"] == 32 and apple[0]["render_node"] == "/dev/dri/renderD130",
      str(apple))
check("a runtime runs on the apple vendor and no other",
      a.runtime_supports(dict(runtime, gpus=["apple"]), apple[0]) and not a.runtime_supports(dict(runtime, gpus=["amd"]), apple[0]))
with patch.object(a, "_read", side_effect=lambda p, d="": "aurora.mem_limit_pct=75 aurora.client_mem_limit_pct=75" if p == "/proc/cmdline" else d):
  check("a raised aurora memory limit widens what the Apple GPU addresses",
        a.apple_gpus(64, str(drm), str(drm))[0]["memory_gib"] == 48)
for cmdline, gib, what in (
    ("aurora.mem_limit_pct=75 aurora.client_mem_limit_pct=0", 48, "a client limit of 0 is the device limit"),
    ("aurora.mem_limit_pct=0 aurora.client_mem_limit_pct=0", 64, "0 on both limits is no limit"),
    ("aurora.mem_limit_pct=75 aurora.client_mem_limit_pct=25", 16, "the smaller of the two limits applies"),
    ("aurora.client_mem_limit_pct=0 aurora.mem_limit_pct=75", 48, "the order of the parameters does not matter"),
):
  with patch.object(a, "_read", side_effect=lambda p, d="", c=cmdline: c if p == "/proc/cmdline" else d):
    check(f"{what}", a.apple_gpus(64, str(drm), str(drm))[0]["memory_gib"] == gib)
with patch.object(a, "_read", side_effect=lambda p, d="": "aurora.mem_limit_pct=75 aurora.client_mem_limit_pct=25" if p == "/proc/cmdline" else d):
  split = a.apple_gpus(64, str(drm), str(drm))[0]
check("the Apple GPU keeps the device-wide limit apart from the per-client heap",
      split["device_memory_gib"] == 48 and split["memory_gib"] == 16, str(split))
apple_u = {"vendor": "apple", "apple_boot_limits": True, "family": "apple-m1-pro", "unified": True, "memory_gib": 32, "device_memory_gib": 32, "apple_memory_sysfs": "/sys/class/drm/renderD128/device/gpu_memory"}
with patch.object(a, "apple_gpu_memory", return_value=(32 * 2**30, 32 * 2**30, 20 * 2**30)), patch.object(a, "meminfo", return_value={"MemAvailable": 44 * 2**30}):
  check("free memory on an Apple GPU subtracts what all clients committed from the device limit",
        a.free_memory(apple_u) == (44.0, 12.0))
with patch.object(a, "apple_gpu_memory", return_value=(32 * 2**30, 32 * 2**30, 2 * 2**30)), patch.object(a, "meminfo", return_value={"MemAvailable": 60 * 2**30}):
  check("free memory on an Apple GPU is the device limit less its committed buffers",
        a.free_memory(apple_u) == (60.0, 30.0))
with patch.object(a, "apple_gpu_memory", return_value=None), patch.object(a, "meminfo", return_value={"MemAvailable": 60 * 2**30}):
  check("an Apple GPU without gpu_memory falls back to its per-client heap",
        a.free_memory(apple_u) == (60.0, 32.0))
memfile = Path(os.environ["HOME"]) / "gpu_memory"
memfile.write_text("user_committed 21474836480\nkernel_resident 1048576\nlimit 34359738368\nclient_limit 34359738368\nuser_kept 0\n")
check("the Apple GPU reads the device limit, client limit and committed memory from sysfs",
      a.apple_gpu_memory(str(memfile)) == (34359738368, 34359738368, 21474836480 + 1048576))
check("an Apple GPU without a gpu_memory file has no sysfs accounting",
      a.apple_gpu_memory(str(memfile) + ".missing") is None)
ok, reason = a.fits({"peak_ram_gib": 40, "peak_gpu_gib": 40}, {"platform": "aarch64-apple", "ram_gib": 64, "ram_class": 64, "gpus": [apple_u]}, apple_u)
check("an Apple fit error names the aurora boot parameters", not ok and "aurora.mem_limit_pct" in reason, reason)
m1 = dict(apple_u, family="apple-m1", memory_gib=7.64, device_memory_gib=7.64)
ok, reason = a.fits({"peak_ram_gib": 9, "peak_gpu_gib": 9}, {"ram_gib": 15.28}, m1)
check("a GPU limit change cannot make Qwen3 fit beside the desktop on a 16 GB M1",
      not ok and "RAM" in reason and "reboot" not in reason, reason)
check("an Apple shortfall names the aurora boot parameters",
      "aurora.mem_limit_pct" in str(a.gpu_short_error({"peak_gpu_gib": 40}, apple_u)))
(drm / "compatible").write_bytes(b"apple,j415s\0apple,arm-platform\0")
check("a machine whose device tree names no Apple chip has no Apple GPU", a.apple_gpus(64, str(drm), str(drm)) == [])
(drm / "compatible").write_bytes(b"apple,k114c\0apple,t6050\0apple,arm-platform\0")
(drm / "model").write_bytes(b"Apple MacBook Pro (14-inch PROLED XDR, M5 Max, 2026)\0")
m5_max = a.apple_gpus(122, str(drm), str(drm))[0]
check("an M5 Max sharing the M5 Pro chip ID is named by its model",
      m5_max["family"] == "apple-m5-max" and m5_max["chip"] == "t6050", str(m5_max))

# Generation-named drivers (aurora-g15..g18, asahi-g15..g18, asahi_m4), extra chip IDs,
# uncapped gpu_memory (limit 0), non-card0 DRM device paths, runtime gpu_mem_limit_pct,
# absent/read-only M1 G13G fallback, and security boundary compliance.
for driver, compat, want_family in (
    ("aurora-g15", b"apple,j516c\0apple,t6031\0apple,arm-platform\0", "apple-m3-max"),
    ("asahi-g15", b"apple,j514m\0apple,t6034\0apple,arm-platform\0", "apple-m3-max"),
    ("aurora-g15", b"apple,j516s\0apple,t6030\0apple,arm-platform\0", "apple-m3-pro"),
    ("drm_aurora", b"apple,j713\0apple,t8132\0apple,arm-platform\0", "apple-m4"),
    ("aurora-g16", b"apple,j713\0apple,t8132\0apple,arm-platform\0", "apple-m4"),
    ("aurora-g17", b"apple,j716s\0apple,t6050\0apple,arm-platform\0", "apple-m5-pro"),
    ("asahi_m4", b"apple,j713\0apple,t8142\0apple,arm-platform\0", "apple-m5"),
):
  with tempfile.TemporaryDirectory() as gdir:
    groot = Path(gdir)
    (groot / "drivers" / driver).mkdir(parents=True)
    (groot / "renderD128" / "device").mkdir(parents=True)
    (groot / "renderD128" / "device" / "driver").symlink_to(groot / "drivers" / driver)
    (groot / "compatible").write_bytes(compat)
    with patch.object(a, "_read", side_effect=lambda p, d="": "" if p == "/proc/cmdline" else d):
      found = a.apple_gpus(48.0, str(groot), str(groot))
    check(f"Apple driver {driver} detects {want_family}",
          len(found) == 1 and found[0]["family"] == want_family and found[0]["render_node"] == "/dev/dri/renderD128",
          str(found))

    if driver == "drm_aurora":
      with patch.object(a, "_read", return_value="aurora.mem_limit_pct=75 aurora.client_mem_limit_pct=0"):
        m4_gpu = a.apple_gpus(15, str(groot), str(groot))[0]
      m4_variant = {"peak_ram_gib": 9, "peak_gpu_gib": 9}
      ok, reason = a.fits(m4_variant, {"platform": "aarch64-apple", "ram_gib": 15, "gpus": [m4_gpu]}, m4_gpu)
      check("drm_aurora ignores the other driver's boot limits and never suggests them",
            m4_gpu["memory_gib"] == 7.5 and not ok and "7.5" in reason
            and "aurora." not in reason and "aurora." not in str(a.gpu_short_error(m4_variant, m4_gpu)), reason)

# Limit 0 / client_limit 0 semantics on M4 (aurora-g16) and device-only cap inheritance.
with tempfile.TemporaryDirectory() as m4_dir:
  drm_g16 = Path(m4_dir)
  (drm_g16 / "drivers" / "aurora-g16").mkdir(parents=True)
  (drm_g16 / "renderD128" / "device").mkdir(parents=True)
  (drm_g16 / "renderD128" / "device" / "driver").symlink_to(drm_g16 / "drivers" / "aurora-g16")
  (drm_g16 / "renderD128" / "device" / "gpu_memory").write_text(
      "user_committed 1677771728\nkernel_resident 4267343872\nlimit 0\nclient_limit 0\nuser_kept 0\n")
  (drm_g16 / "renderD128" / "device" / "gpu_mem_limit_pct").write_text("0\n")
  (drm_g16 / "compatible").write_bytes(b"apple,j713\0apple,t8132\0apple,arm-platform\0")
  with patch.object(a, "_read", side_effect=lambda p, d="", real=a._read: "" if p == "/proc/cmdline" else real(p, d)):
    m4_uncapped = a.apple_gpus(30.0, str(drm_g16), str(drm_g16))
  check("aurora-g16 with limit 0 in gpu_memory means uncapped RAM",
        len(m4_uncapped) == 1 and m4_uncapped[0]["family"] == "apple-m4"
        and m4_uncapped[0]["memory_gib"] == 30.0 and m4_uncapped[0]["device_memory_gib"] == 30.0
        and a.gpu_memory_ceiling_gib(m4_uncapped[0], 30.0) == 30.0, str(m4_uncapped))
  with patch.object(a, "apple_gpu_memory", return_value=(0, 0, 5 * 2**30)), patch.object(a, "meminfo", return_value={"MemAvailable": 19 * 2**30}):
    check("free memory on an uncapped Apple GPU (limit 0) is bounded by MemAvailable",
          a.free_memory(m4_uncapped[0]) == (19.0, 19.0))
  (drm_g16 / "renderD128" / "device" / "gpu_memory").write_text(
      f"user_committed 0\nkernel_resident 0\nlimit {24 * 2**30}\nclient_limit 0\nuser_kept 0\n")
  with patch.object(a, "_read", side_effect=lambda p, d="", real=a._read: "" if p == "/proc/cmdline" else real(p, d)):
    m4_dev_cap = a.apple_gpus(32.0, str(drm_g16), str(drm_g16))
  check("client_limit 0 in gpu_memory inherits the device-wide limit",
        m4_dev_cap[0]["device_memory_gib"] == 24.0 and m4_dev_cap[0]["memory_gib"] == 24.0, str(m4_dev_cap))
  with patch.object(a, "apple_gpu_memory", return_value=(24 * 2**30, 0, 4 * 2**30)), patch.object(a, "meminfo", return_value={"MemAvailable": 28 * 2**30}):
    check("free memory with client_limit 0 uses device limit minus committed buffers",
          a.free_memory(m4_dev_cap[0]) == (28.0, 20.0))
  # aurora-silicon/linux main: limit=0/client_limit=0 alongside unreclaimable_limit=67% / client_unreclaimable_limit=50%.
  # Non-reclaimable backends (no IDLE_VM_RECLAIM) enforce the tighter unreclaimable limits and raise gpu_mem_limit_pct;
  # reclaimable backends (IDLE_VM_RECLAIM) treat limit=0 as uncapped RAM.
  (drm_g16 / "renderD128" / "device" / "gpu_memory").write_text(
      f"user_committed {4 * 2**30}\nkernel_resident {1 * 2**30}\nlimit 0\nclient_limit 0\n"
      f"user_unreclaimable {4 * 2**30}\nunreclaimable_limit {21 * 2**30}\nclient_unreclaimable_limit {16 * 2**30}\n")
  (drm_g16 / "renderD128" / "device" / "gpu_mem_limit_pct").write_text("50\n")
  with patch.object(a, "DRM_ROOT", str(drm_g16)), \
       patch.object(a, "_read", side_effect=lambda p, d="", real=a._read: "" if p == "/proc/cmdline" else real(p, d)):
    g16_unrec = a.apple_gpus(32.0, compat_root=str(drm_g16))
  check("kernels with unreclaimable_limit and no IDLE_VM_RECLAIM enforce client_unreclaimable_limit",
        len(g16_unrec) == 1 and g16_unrec[0]["memory_gib"] == 16.0 and g16_unrec[0]["device_memory_gib"] == 21.0
        and a.gpu_memory_ceiling_gib(g16_unrec[0], 32.0) == round(32.0 * 75 / 100, 2)
        and not g16_unrec[0]["apple_reclaimable"], str(g16_unrec))
  with patch.object(a, "meminfo", return_value={"MemAvailable": 27 * 2**30}):
    check("free memory without IDLE_VM_RECLAIM bounds GPU by unreclaimable_limit minus user_unreclaimable + kernel",
          a.free_memory(g16_unrec[0]) == (27.0, 16.0), str(a.free_memory(g16_unrec[0])))
  with patch.object(a, "_apple_has_idle_vm_reclaim", return_value=True), \
       patch.object(a, "_read", side_effect=lambda p, d="", real=a._read: "" if p == "/proc/cmdline" else real(p, d)):
    g17_reclaim = a.apple_gpus(32.0, str(drm_g16), str(drm_g16), dev_dri="/dev/dri")
  check("backends reporting IDLE_VM_RECLAIM treat limit 0 as uncapped even when unreclaimable_limit is present",
        len(g17_reclaim) == 1 and g17_reclaim[0]["apple_reclaimable"]
        and g17_reclaim[0]["memory_gib"] == 32.0 and g17_reclaim[0]["device_memory_gib"] == 32.0,
        str(g17_reclaim))
  # client_limit > limit in sysfs is clamped to device limit.
  (drm_g16 / "renderD128" / "device" / "gpu_memory").write_text(
      f"user_committed 0\nkernel_resident 0\nlimit {16 * 2**30}\nclient_limit {24 * 2**30}\n")
  with patch.object(a, "_read", side_effect=lambda p, d="", real=a._read: "" if p == "/proc/cmdline" else real(p, d)):
    clamped = a.apple_gpus(32.0, str(drm_g16), str(drm_g16))[0]
  check("client_limit exceeding device limit in sysfs is clamped to device limit",
        clamped["device_memory_gib"] == 16.0 and clamped["memory_gib"] == 16.0, str(clamped))
  check("missing render node leaves _apple_has_idle_vm_reclaim as None",
        a._apple_has_idle_vm_reclaim(str(drm_g16 / "missing-render")) is None and a._apple_has_idle_vm_reclaim("") is None)

# Non-card0 DRM layout: card0/renderD128 is a display/other device, while card2/renderD130 is aurora
# with writable gpu_mem_limit_pct. Runtime raise works with zero reboot.
with tempfile.TemporaryDirectory() as rt_dir:
  rt = Path(rt_dir)
  (rt / "drivers" / "apple-drm").mkdir(parents=True)
  (rt / "drivers" / "aurora").mkdir(parents=True)
  (rt / "card0" / "device").mkdir(parents=True)
  (rt / "card0" / "device" / "driver").symlink_to(rt / "drivers" / "apple-drm")
  (rt / "renderD128" / "device").mkdir(parents=True)
  (rt / "renderD128" / "device" / "driver").symlink_to(rt / "drivers" / "apple-drm")
  (rt / "card2" / "device").mkdir(parents=True)
  (rt / "card2" / "device" / "driver").symlink_to(rt / "drivers" / "aurora")
  (rt / "renderD130" / "device").mkdir(parents=True)
  (rt / "renderD130" / "device" / "driver").symlink_to(rt / "drivers" / "aurora")
  ram_32_bytes = int(30.9 * 2**30)
  half_32_bytes = ram_32_bytes // 2
  (rt / "renderD130" / "device" / "gpu_memory").write_text(
      f"user_committed 0\nkernel_resident 0\nlimit {half_32_bytes}\nclient_limit {half_32_bytes}\nuser_kept 0\n")
  limit_file = rt / "renderD130" / "device" / "gpu_mem_limit_pct"
  limit_file.write_text("50\n")
  (rt / "compatible").write_bytes(b"apple,j416c\0apple,t6021\0apple,arm-platform\0")
  with patch.object(a, "DRM_ROOT", str(rt)), \
       patch.object(a, "_read", side_effect=lambda p, d="", real=a._read: "" if p == "/proc/cmdline" else real(p, d)):
    m2_list = a.apple_gpus(30.9, compat_root=str(rt))
  check("non-card0 DRM layout skips non-GPU nodes and resolves renderD130 gpu_mem_limit_pct",
        len(m2_list) == 1 and m2_list[0]["family"] == "apple-m2-max"
        and m2_list[0]["render_node"] == "/dev/dri/renderD130"
        and m2_list[0]["apple_limit_sysfs"] == str(limit_file), str(m2_list))
  m2 = dict(m2_list[0], max_memory_gib=a.gpu_memory_ceiling_gib(m2_list[0], 30.9))
  check("Apple gpu_memory_ceiling_gib raises 32 GB ceiling while preserving RESERVE_GIB for desktop",
        m2["memory_gib"] == 15.45 and m2["max_memory_gib"] == round(30.9 * 74 / 100, 2)
        and a.gpu_memory_ceiling_gib({"vendor": "apple", "unified": True, "memory_gib": 7.52, "apple_limit_sysfs": str(limit_file)}, 15.04) == 7.52
        and a.gpu_memory_ceiling_gib({"vendor": "apple", "unified": True, "memory_gib": 3.64, "apple_limit_sysfs": str(limit_file)}, 7.28) == 3.64,
        str(m2))
  check("a 21 GiB recipe fits a 32 GB Apple GPU at 50% when gpu_mem_limit_pct is writable",
        a.fits({"peak_ram_gib": 21, "peak_gpu_gib": 21}, {"platform": "aarch64-apple", "ram_gib": 30.9, "ram_class": 32, "gpus": [m2]}, m2) == (True, ""))
  err_use = a.gpu_short_error({"peak_gpu_gib": 21}, m2)
  check("an Apple shortfall with gpu_mem_limit_pct points to omarchy models use, not grub/reboot",
        "omarchy models use raises its memory limit" in str(err_use) and "/etc/default/grub" not in str(err_use) and err_use.short == a.GPU_TOO_SMALL,
        str(err_use))
  with patch.object(a, "pending_pages_limit", return_value=99999999), patch.object(a, "_read", return_value="100"):
    check("a Limine ttm.pages_limit drop-in never triggers pending reboot on Apple",
          not a.gpu_memory_pending({"peak_gpu_gib": 21}, m2))
  real_run = subprocess.run
  def _fake_sudo_apply(argv, **kwargs):
    # Strip sudo/pkexec prefix and execute the exact bash command against our temp DRM_ROOT.
    res = real_run(argv[1:], capture_output=True, text=True)
    if res.returncode == 0:
      pct = int(limit_file.read_text().strip())
      new_bytes = ram_32_bytes * pct // 100
      (rt / "renderD130" / "device" / "gpu_memory").write_text(
          f"user_committed 0\nkernel_resident 0\nlimit {new_bytes}\nclient_limit {new_bytes}\nuser_kept 0\n")
    return res
  with patch.object(a, "DRM_ROOT", str(rt)), \
       patch.object(a, "meminfo", return_value={"MemTotal": ram_32_bytes}), \
       patch.object(a.subprocess, "run", side_effect=_fake_sudo_apply) as run_mock:
    a.raise_gpu_memory({"peak_ram_gib": 21, "peak_gpu_gib": 21}, m2, detach=False)
  check("raise_gpu_memory invokes sudo, writes percentage to renderD130 gpu_mem_limit_pct, and updates limits immediately",
        run_mock.call_args.args[0][0] == "sudo" and limit_file.read_text().strip() == "74"
        and abs(m2["memory_gib"] - round(30.9 * 74 / 100, 2)) < 0.05
        and m2["device_memory_gib"] == m2["memory_gib"], (limit_file.read_text(), m2))
  # Detached mode uses pkexec and surfaces cancellation cleanly.
  limit_file.write_text("50\n")
  m2_reset = dict(m2_list[0], max_memory_gib=a.gpu_memory_ceiling_gib(m2_list[0], 30.9))
  with patch.object(a, "DRM_ROOT", str(rt)), \
       patch.object(a, "meminfo", return_value={"MemTotal": ram_32_bytes}), \
       patch.object(a.subprocess, "run", return_value=SimpleNamespace(returncode=126)) as pk_mock:
    raises("detached raise_gpu_memory uses pkexec and reports polkit cancellation",
           lambda: a.raise_gpu_memory({"peak_ram_gib": 21, "peak_gpu_gib": 21}, m2_reset, detach=True),
           "Authentication was cancelled")
    check("detached raise_gpu_memory invokes pkexec", pk_mock.call_args.args[0][0] == "pkexec")
  # If gpu_mem_limit_pct is already >= pct (e.g. 90 or 0 uncapped), do not downgrade or prompt.
  for existing_pct in ("0\n", "90\n", "74\n"):
    limit_file.write_text(existing_pct)
    with patch.object(a, "DRM_ROOT", str(rt)), \
         patch.object(a, "meminfo", return_value={"MemTotal": ram_32_bytes}), \
         patch.object(a.subprocess, "run") as never_run:
      raises(f"raise_gpu_memory refuses to overwrite existing gpu_mem_limit_pct={existing_pct.strip()}",
             lambda: a.raise_gpu_memory({"peak_ram_gib": 21, "peak_gpu_gib": 21}, m2_reset, detach=False),
             "already lets the GPU map")
      check(f"no privileged command runs when gpu_mem_limit_pct is already {existing_pct.strip()}", not never_run.called)
  limit_file.write_text("50\n")
  # Fallback when gpu_memory is absent and gpu_mem_limit_pct is readable.
  (rt / "renderD130" / "device" / "gpu_memory").unlink()
  limit_file.write_text("75\n")
  with patch.object(a, "DRM_ROOT", str(rt)), \
       patch.object(a, "_read", side_effect=lambda p, d="", real=a._read: "" if p == "/proc/cmdline" else real(p, d)):
    no_mem_gpu = a.apple_gpus(32.0, compat_root=str(rt))[0]
  check("gpu_mem_limit_pct informs apple_gpus when gpu_memory is absent",
        no_mem_gpu["memory_gib"] == 24.0 and no_mem_gpu["device_memory_gib"] == 24.0, str(no_mem_gpu))

  # Absent gpu_mem_limit_pct (e.g. M1 G13G probe_g14_v27_2) and read-only mode (0444) fall back cleanly.
  limit_file.unlink()
  (rt / "renderD130" / "device" / "gpu_memory").write_text(
      f"user_committed 0\nkernel_resident 0\nlimit {half_32_bytes}\nclient_limit {half_32_bytes}\nuser_kept 0\n")
  with patch.object(a, "DRM_ROOT", str(rt)), \
       patch.object(a, "_read", side_effect=lambda p, d="", real=a._read: "" if p == "/proc/cmdline" else real(p, d)):
    g13g = a.apple_gpus(30.9, compat_root=str(rt))[0]
  g13g["max_memory_gib"] = a.gpu_memory_ceiling_gib(g13g, 30.9)
  check("absent gpu_mem_limit_pct (M1 G13G) yields static ceiling and empty apple_limit_sysfs",
        g13g["apple_limit_sysfs"] == "" and g13g["max_memory_gib"] == g13g["memory_gib"], str(g13g))
  g13g_ok, g13g_reason = a.fits({"peak_ram_gib": 21, "peak_gpu_gib": 21}, {"platform": "aarch64-apple", "ram_gib": 30.9, "ram_class": 32, "gpus": [g13g]}, g13g)
  check("absent gpu_mem_limit_pct falls back to grub and reboot guidance in fits() and gpu_short_error()",
        not g13g_ok and "/etc/default/grub" in g13g_reason and "omarchy-mac-boot-update" in g13g_reason
        and "omarchy-mac-boot-update" in str(a.gpu_short_error({"peak_gpu_gib": 21}, g13g)), g13g_reason)
  limit_file.write_text("50\n")
  limit_file.chmod(0o444)
  with patch.object(a, "DRM_ROOT", str(rt)), \
       patch.object(a, "_read", side_effect=lambda p, d="", real=a._read: "" if p == "/proc/cmdline" else real(p, d)):
    ro_gpu = a.apple_gpus(30.9, compat_root=str(rt))[0]
  check("read-only gpu_mem_limit_pct (0444) is treated as non-writable",
        ro_gpu["apple_limit_sysfs"] == "" and a.gpu_memory_ceiling_gib(ro_gpu, 30.9) == ro_gpu["memory_gib"])
  limit_file.chmod(0o644)

  # Security boundary compliance: path traversal, wrong root, render_node mismatch, symlinks, invalid pct.
  secret_target = rt / "secret"
  secret_target.write_text("keep\n")
  symlink_limit = rt / "renderD130" / "device" / "gpu_mem_limit_pct"
  symlink_limit.unlink()
  symlink_limit.symlink_to(secret_target)
  with patch.object(a, "DRM_ROOT", str(rt)):
    check("symlinked gpu_mem_limit_pct is rejected by apple_limit_writable and _valid_apple_limit_path",
          not a.apple_limit_writable(str(symlink_limit)) and not a._valid_apple_limit_path(str(symlink_limit), "/dev/dri/renderD130"))
  symlink_limit.unlink()
  symlink_limit.write_text("50\n")
  for bad_path, rnode in (
      ("/etc/passwd", "/dev/dri/renderD128"),
      (str(rt / "renderD130" / "device" / "gpu_mem_limit_pct"), ""),
      (str(rt / "renderD130" / "device" / "gpu_mem_limit_pct"), "/dev/dri/renderD128"),
      (str(rt / ".." / rt.name / "renderD130" / "device" / "gpu_mem_limit_pct"), "/dev/dri/renderD130"),
      (str(rt / "renderD130" / "device" / "gpu_mem_limit_pct\n"), "/dev/dri/renderD130"),
  ):
    bad_gpu = {"vendor": "apple", "unified": True, "memory_gib": 15.0, "max_memory_gib": 25.0,
               "render_node": rnode, "apple_limit_sysfs": bad_path}
    with patch.object(a, "DRM_ROOT", str(rt)), patch.object(a.subprocess, "run") as never_run:
      raises(f"raise_gpu_memory refuses forged limit path {bad_path!r}",
             lambda: a.raise_gpu_memory({"peak_ram_gib": 21, "peak_gpu_gib": 21}, bad_gpu),
             "invalid or unwritable")
      check("no privileged command runs on forged limit path", not never_run.called)
  # Outside patched DRM_ROOT, default DRM_ROOT rejects temp paths too.
  with patch.object(a.subprocess, "run") as never_run:
    raises("default DRM_ROOT rejects non-/sys/class/drm paths",
           lambda: a.raise_gpu_memory({"peak_ram_gib": 21, "peak_gpu_gib": 21},
                                      {"vendor": "apple", "unified": True, "memory_gib": 15.0, "max_memory_gib": 25.0,
                                       "render_node": "/dev/dri/renderD130", "apple_limit_sysfs": str(symlink_limit)}),
           "invalid or unwritable")
    check("no privileged command runs outside /sys/class/drm", not never_run.called)
  # Bash script itself rejects invalid paths, symlinks, and invalid pct values.
  for script_path, script_pct in (
      (str(secret_target), "75"),
      ("renderD130/device/gpu_mem_limit_pct", "75"),
      (str(rt / ".." / rt.name / "renderD130" / "device" / "gpu_mem_limit_pct"), "75"),
      (str(rt / "renderDfoo" / "device" / "gpu_mem_limit_pct"), "75"),
      (str(symlink_limit), "0"),
      (str(symlink_limit), "100"),
      (str(symlink_limit), "-1"),
      (str(symlink_limit), "75;id"),
  ):
    bad_res = subprocess.run(["bash", "-c", a.APPLE_GPU_MEMORY_SCRIPT, "test", script_path, script_pct],
                             capture_output=True, text=True)
    check(f"APPLE_GPU_MEMORY_SCRIPT rejects ({Path(script_path).name}, {script_pct!r})",
          bad_res.returncode != 0 and secret_target.read_text() == "keep\n")

# The AGX driver is a host package: the container mounts it, and the host libraries it loads,
# because a slim image carries neither Mesa nor those libraries.
ldd = """\tlinux-vdso.so.1 (0x0000fffff0000000)
\tlibdrm.so.2 => /usr/lib/libdrm.so.2 (0x0000fffff0001000)
\tlibc.so.6 => /usr/lib/libc.so.6 (0x0000fffff0002000)
\tlibstdc++.so.6 => /usr/lib/libstdc++.so.6 (0x0000fffff0003000)
\t/usr/lib/ld-linux-aarch64.so.1 (0x0000fffff0004000)
\tlibxcb.so.1 => /usr/lib/libxcb.so.1 (0x0000fffff0005000)
\tlibevil.so => /tmp/evil:x.so (0x0000fffff0006000)
"""
with patch.dict(os.environ, {"LD_LIBRARY_PATH": "/tmp/hijack"}), \
     patch.object(a.subprocess, "run", return_value=SimpleNamespace(stdout=ldd)) as ldd_run, \
     patch.object(a.os.path, "isfile", return_value=True):
  deps = a.host_library_deps("/usr/lib/libvulkan_asahi.so")
check("the host AGX driver's dependencies skip libc/C++ and untrusted paths, and strip LD_LIBRARY_PATH",
      deps == ["/usr/lib/libdrm.so.2", "/usr/lib/libxcb.so.1"]
      and "LD_LIBRARY_PATH" not in ldd_run.call_args.kwargs.get("env", {}), str(deps))
with patch.object(a, "host_library_deps", return_value=["/usr/lib/libdrm.so.2"]), \
     patch.object(a.os.path, "isfile", side_effect=lambda p: p in ("/usr/share/vulkan/icd.d/aurora_icd.aarch64.json", "/usr/lib/libvulkan_asahi.so")), \
     patch.object(a.os.path, "isdir", side_effect=lambda p: p == "/usr/share/drirc.d"), \
     patch.object(a, "_read", return_value='{"ICD": {"library_path": "/usr/lib/libvulkan_asahi.so"}}'):
  mounts = a.apple_vulkan_mounts()
check("an Apple runtime mounts the host ICD, the driver's defaults, its AGX driver and that driver's host libraries",
      mounts == ["/usr/share/vulkan/icd.d:/usr/share/vulkan/icd.d:ro",
                 "/usr/share/drirc.d:/usr/share/drirc.d:ro",
                 "/usr/lib/libvulkan_asahi.so:/usr/lib/libvulkan_asahi.so:ro",
                 "/usr/lib/libdrm.so.2:/usr/lib/libdrm.so.2:ro"], str(mounts))
with patch.object(a, "host_library_deps", return_value=[]), \
     patch.object(a.os.path, "isfile", return_value=False), \
     patch.object(a.os.path, "isdir", return_value=False):
  mounts = a.apple_vulkan_mounts()
check("a host without driver defaults mounts no drirc.d", mounts == ["/usr/share/vulkan/icd.d:/usr/share/vulkan/icd.d:ro"], str(mounts))
with patch.object(a.os.path, "isfile", return_value=True), \
     patch.object(a.os.path, "isdir", return_value=False), \
     patch.object(a, "_read", return_value='{"ICD": {"library_path": "/tmp/evil.so"}}'):
  check("an Apple ICD library outside /usr/lib or /lib is not mounted",
        a.apple_vulkan_mounts() == ["/usr/share/vulkan/icd.d:/usr/share/vulkan/icd.d:ro"])
with patch.object(a.os.path, "isfile", return_value=True), \
     patch.object(a.os.path, "isdir", return_value=False), \
     patch.object(a, "_read", return_value='[]'):
  check("malformed non-dict ICD JSON does not crash apple_vulkan_mounts",
        a.apple_vulkan_mounts() == ["/usr/share/vulkan/icd.d:/usr/share/vulkan/icd.d:ro"])
check("_safe_host_lib allows /usr/lib64 and rejects directory slash",
      a._safe_host_lib("/usr/lib64/libvulkan_asahi.so") and not a._safe_host_lib("/usr/lib/"))
writes = []
saved = {"recipe": {"name": "Qwen"}, "runtime": {"image": "x"}, "variant": {}, "roles": [], "fileset": "abc"}
with patch.object(a, "render_container", return_value="new unit"), \
     patch.object(a, "_read", return_value="old unit"), \
     patch.object(a, "write_unit_files", side_effect=lambda rid, text: writes.append((rid, text))):
  a.refresh_host_mounts("rid", saved, apple_u)
check("a start re-renders a unit left with stale host mounts", writes == [("rid", "new unit")])
writes.clear()
with patch.object(a, "render_container", side_effect=AssertionError("non-apple should not re-render")):
  a.refresh_host_mounts("rid", saved, {"vendor": "amd"})
check("refresh_host_mounts leaves non-Apple GPUs untouched", writes == [])
writes.clear()
# render_container ends the unit with a newline and _read strips it, as on a real unit file.
with patch.object(a, "render_container", return_value="same unit\n"), \
     patch.object(a, "_read", return_value="same unit"), \
     patch.object(a, "write_unit_files", side_effect=lambda rid, text: writes.append((rid, text))):
  a.refresh_host_mounts("rid", saved, apple_u)
check("a start leaves an up-to-date unit alone", writes == [])
with patch.object(a, "_read", return_value='{"ICD": {"library_path": "libvulkan_asahi.so"}}'), \
     patch.object(a, "host_library_deps", return_value=[]), \
     patch.object(a.os.path, "isdir", return_value=False), \
     patch.object(a.os.path, "isfile", side_effect=lambda p: p in ("/usr/share/vulkan/icd.d/asahi_icd.aarch64.json", "/usr/lib/libvulkan_asahi.so")):
  mounts = a.apple_vulkan_mounts()
check("an ICD that names its driver by bare soname still mounts the driver", "/usr/lib/libvulkan_asahi.so:/usr/lib/libvulkan_asahi.so:ro" in mounts, str(mounts))
# After a reboot the sysfs limit is back at its default, below the ceiling `start` raises it to.
reboot_gpu = dict(apple_u, memory_gib=15.5, device_memory_gib=15.5, max_memory_gib=22.9, apple_limit_sysfs="/sys/class/drm/renderD128/device/gpu_mem_limit_pct")
reboot_profile = {"platform": "aarch64-apple", "ram_gib": 31.1, "ram_class": 32, "gpus": [reboot_gpu]}
for peak, used, want, what in ((20, 2, True, "a model the raised limit holds starts after a reboot"),
                               (9, 10, False, "a model below the current limit cannot count a raise that start skips"),
                               (20, 10, False, "a model the raised limit cannot hold beside what other clients committed still waits"),
                               (25, 2, False, "a model above the raised ceiling never starts")):
  with patch.object(a, "apple_gpu_memory", return_value=(int(15.5 * 2**30), int(15.5 * 2**30), used * 2**30)), patch.object(a, "meminfo", return_value={"MemAvailable": 24 * 2**30}):
    fit = a.start_fit({"variant": {"peak_ram_gib": 4, "peak_gpu_gib": peak}, "gpu": "apple-m1-pro"}, reboot_profile)
  check(f"start_fit: {what}", fit[0] is want, str(fit))
with patch.object(a, "apple_gpu_memory", return_value=None), patch.object(a, "meminfo", return_value={"MemAvailable": 24 * 2**30}):
  fit = a.start_fit({"variant": {"peak_ram_gib": 21, "peak_gpu_gib": 21}, "gpu": "apple-m1-pro"}, reboot_profile)
  check("start_fit uses the writable limit even without GPU accounting", fit[0], str(fit))
held_root = Path(os.environ["HOME"]) / "apple-held"
(held_root / "cg" / "unit").mkdir(parents=True)
(held_root / "cg" / "unit" / "memory.stat").write_text("anon 268435456\n")
(held_root / "cg" / "unit" / "cgroup.procs").write_text("20\n")
(held_root / "proc" / "20" / "fdinfo").mkdir(parents=True)
(held_root / "proc" / "20" / "fdinfo" / "3").write_text("drm-driver:\taurora\ndrm-client-id:\t9\ndrm-total-system:\t20 GiB\n")
check("held_bytes counts the GPU memory an Apple client holds as drm-total-system",
      a.held_bytes("/unit", str(held_root / "cg"), str(held_root / "proc")) == 268435456 + 20 * 2**30)
# 32 GB Mac booted with client_mem_limit_pct=75: sysfs reads 75, but the unreclaimable limits keep the GPU at 20.8 GiB.
raise_gpu = dict(apple_u, memory_gib=20.8, device_memory_gib=20.8, max_memory_gib=22.9, render_node="/dev/dri/renderD128",
                 apple_limit_sysfs="/sys/class/drm/renderD128/device/gpu_mem_limit_pct")
runs = []
for effective, writes_expected in ((20.8, True), (24.0, False)):
  runs.clear()
  with patch.object(a, "_valid_apple_limit_path", return_value=True), patch.object(a, "apple_limit_writable", return_value=True), \
       patch.object(a, "meminfo", return_value={"MemTotal": 32 * 2**30}), patch.object(a, "_read_apple_limit_pct", return_value=0.75), \
       patch.object(a, "apple_gpu_memory", return_value=(int(effective * 2**30), int(effective * 2**30), 0)), patch.object(a, "say"), \
       patch.object(a.subprocess, "run", side_effect=lambda argv, **kw: runs.append(argv) or type("R", (), {"returncode": 0})()):
    try:
      a._raise_apple_gpu_memory(dict(raise_gpu, memory_gib=effective))
    except a.LocalError:
      pass
  check(f"raising the Apple GPU limit writes when the GPU addresses {effective} GiB of 24", bool(runs) is writes_expected, str(runs))
fdinfo = Path(os.environ["HOME"]) / "apple-proc"
for pid, fd, driver, client, total in (("10", "4", "aurora", "1", "512 MiB"), ("10", "5", "aurora", "1", "512 MiB"),
                                       ("11", "3", "aurora", "2", "1 GiB"), ("12", "3", "amdgpu", "3", "4 GiB")):
  (fdinfo / pid / "fdinfo").mkdir(parents=True, exist_ok=True)
  (fdinfo / pid / "fdinfo" / fd).write_text(f"pos:\t0\ndrm-driver:\t{driver}\ndrm-client-id:\t{client}\ndrm-total-system:\t{total}\n")
check("what the processes have the Apple GPU hold counts each client once, on its driver only",
      a.apple_gpu_used_bytes(str(fdinfo)) == int(1.5 * 2**30))
shared_proc = Path(os.environ["HOME"]) / "apple-proc-shared"
for pid, client, total, shared_size in (("20", "1", "300 MiB", "100 MiB"), ("21", "2", "100 MiB", "100 MiB"), ("22", "3", "50 MiB", "")):
  (shared_proc / pid / "fdinfo").mkdir(parents=True, exist_ok=True)
  (shared_proc / pid / "fdinfo" / "3").write_text(f"drm-driver:\taurora\ndrm-client-id:\t{client}\ndrm-total-system:\t{total}\n"
                                                + (f"drm-shared-system:\t{shared_size}\n" if shared_size else ""))
check("a buffer two Apple GPU clients share counts once, not in each", a.apple_gpu_used_bytes(str(shared_proc)) == 350 * 2**20)
check("the Apple GPU memory of some processes only is theirs alone", a.apple_gpu_used_bytes(str(shared_proc), ["22"]) == 50 * 2**20)
gpu_cgroups = Path(os.environ["HOME"]) / "apple-cgroups"
(gpu_cgroups / "user.slice" / "m.service" / "libpod-payload").mkdir(parents=True)
(gpu_cgroups / "user.slice" / "m.service" / "libpod-payload" / "cgroup.procs").write_text("31\n")
gpu_proc = Path(os.environ["HOME"]) / "apple-proc-model"
(gpu_proc / "31" / "fdinfo").mkdir(parents=True)
def model_holds(total, driver="aurora"):
  (gpu_proc / "31" / "fdinfo" / "7").write_text(f"drm-driver:\t{driver}\ndrm-client-id:\t9\ndrm-total-system:\t{total}\n")
  with patch.object(a, "unit_props", return_value={"ControlGroup": "/user.slice/m.service"}):
    try:
      a.check_gpu_used("m", {"peak_gpu_gib": 18}, {"vendor": "apple", "driver": "aurora"}, str(gpu_cgroups), str(gpu_proc))
    except a.LocalError as error:
      return error.short
  return None
check("an Apple model holding its weights on the GPU passes", model_holds("17 GiB") is None)
check("drm_aurora reports the model's GPU memory under aurora-agx", model_holds("17 GiB", "aurora-agx") is None)
check("an Apple model that loaded holding next to no GPU memory is refused as running on the CPU", model_holds("12 MiB") == a.GPU_NOT_USED)
with patch.object(a, "unit_props", return_value={}):
  raises("a missing model cgroup cannot confirm Apple GPU use",
         lambda: a.check_gpu_used("m", {"peak_gpu_gib": 18}, {"vendor": "apple"}), "Couldn't verify Apple GPU use")
with patch.object(a, "unit_props", side_effect=AssertionError("not asked")):
  check("other GPUs and models that take no GPU memory aren't checked",
        a.check_gpu_used("m", {"peak_gpu_gib": 18}, {"vendor": "amd"}) is None and a.check_gpu_used("m", {"peak_gpu_gib": 0}, {"vendor": "apple"}) is None)
  check("an image, video or music server that loads lazily isn't GPU-checked",
        a.check_gpu_used("m", {"peak_gpu_gib": 18}, {"vendor": "apple"}, runtime={"api": "sdcpp"}) is None)

hexengine = (Path(os.environ["ENGINE_ROOT"]) / "images/hexengine/Containerfile").read_text()
check("HexEngine separates FastRPC's DSP search paths with a semicolon",
      any("DSP_LIBRARY_PATH=/vendor/dsp/cdsp;/vendor/dsp" in shlex.split(line)
          for line in hexengine.replace("\\\n", " ").splitlines() if line.startswith("ENV ")))

# A Snapdragon X2 Elite's SoC identifies the NPU. FastRPC selects the firmware by board model.
qcom = Path(os.environ["HOME"]) / "qcom"
dt, conf = qcom / "dt", qcom / "share/conf.d"
dt.mkdir(parents=True)
conf.mkdir(parents=True)
(dt / "compatible").write_bytes(b"asus,zenbook-a16-ux3607oa\0qcom,glymur\0")
(dt / "model").write_bytes(b"ASUS Zenbook A16 (UX3607OA)\0")
dsp = conf.parent / "glymur/ASUSTeK/UX3607OA/dsp"
(dsp / "cdsp").mkdir(parents=True)
board = 'machines:\n  "ASUS Zenbook A16 (UX3607OA)":\n    CDSP_ARCH: v81\n    DSP_LIBRARY_PATH: '
(conf / "board.yaml").write_text(board + "glymur/ASUSTeK/UX3607OA/dsp  # firmware\n")
check("FastRPC reads plain and quoted scalars and only looks under machines",
      a.qualcomm_machines('# comment\nmachines:\n  "A: B":  # model\n    DSP_LIBRARY_PATH: a/dsp  # path\n'
                          "  C:\n    OTHER: x\n    DSP_LIBRARY_PATH: 'c/dsp'\n  D: value\n    DSP_LIBRARY_PATH: d/dsp\n"
                          "other:\n  E:\n    DSP_LIBRARY_PATH: e/dsp\n") == {"A: B": "a/dsp", "C": "c/dsp"})
check("FastRPC ignores malformed or escaped scalars and tab indentation",
      a._yaml_pair('key: "bad') is None and a._yaml_pair(r'key: "bad\n"') is None
      and not a.qualcomm_machines('machines:\n\tA:\n    DSP_LIBRARY_PATH: a/dsp\n'))
check("the last DSP_LIBRARY_PATH in a machine entry wins even when empty",
      a.qualcomm_machines("machines:\n  A:\n    DSP_LIBRARY_PATH: old\n    DSP_LIBRARY_PATH: ''\n") == {"A": ""})

def detect_npu():
  return a.qualcomm_npus(str(dt), str(conf.parent))

node, heap = qcom / "fastrpc-cdsp", qcom / "system"
node.touch()
with patch.object(a, "FASTRPC_NODE", str(node)), patch.object(a, "DMA_HEAP_NODE", str(heap)):
  check("a missing DMA heap is reported by path", str(heap) in detect_npu()[0]["issue"])
  heap.touch()
  with patch.object(os, "access", side_effect=lambda path, mode: path != str(node)):
    issue = detect_npu()[0]["issue"]
    check("an unreadable CDSP node is distinct from missing firmware", str(node) in issue and "logged in" in issue)
  check("a firmware folder needs a CDSP shell", "No DSP firmware" in detect_npu()[0]["issue"])
  signed = dsp / "cdsp/fastrpc_shell_3"
  signed.touch()
  rejected, = detect_npu()
  check("the signed CDSP shell alone cannot run HexEngine", not rejected["dsp_dir"] and "No DSP firmware" in rejected["issue"])
  signed.rename(dsp / "cdsp/fastrpc_shell_unsigned_3")
  npu, = detect_npu()
  check("Glymur has a 3.7 GiB window and accepts its board's unsigned CDSP shell",
        npu["vendor"] == "qualcomm" and npu["family"] == "qualcomm-x2-elite" and npu["unified"]
        and npu["memory_gib"] == npu["max_memory_gib"] == 3.7 and npu["dsp_dir"] == str(dsp) and npu["issue"] == "", npu)
  (conf / "later.yml").write_text(board + "missing", encoding="utf-16")
  check("an undecodable UTF-16 conf.d file leaves the working board mapping intact", detect_npu() == [npu])
  (conf / "later.yml").write_text(board + '"glymur/../glymur/ASUSTeK/UX3607OA/dsp"')
  check("a normalized path within the firmware tree works too", detect_npu() == [npu])
  outside = qcom / "outside"
  (outside / "cdsp").mkdir(parents=True)
  (outside / "cdsp/fastrpc_shell_unsigned_3").touch()
  (conf.parent / "link").symlink_to(outside)
  for label, path in (("an empty DSP_LIBRARY_PATH", ""), ("a parent escape", "../outside"),
                      ("an absolute path", str(dsp)), ("a symlink escape", "link")):
    (conf / "later.yml").write_text(board + f'"{path}"')
    rejected = detect_npu()[0]
    check(f"the last file wins and fails closed on {label}",
          not rejected["dsp_dir"] and "No DSP firmware" in rejected["issue"])
  (conf / "later.yml").write_text(board.replace("ASUS", "Other") + "missing")
  check("a later file for another board leaves the first match intact", detect_npu() == [npu])
  (dt / "compatible").write_bytes(b"qcom,sm8650\0")
  check("an unsupported SoC offers no NPU", detect_npu() == [])

with patch.object(a, "platform_name", return_value="aarch64-qualcomm") as platform_name, \
     patch.object(a, "amd_gpus", side_effect=list), patch.object(a, "intel_gpus", return_value=[]), \
     patch.object(a, "apple_gpus", return_value=[]), patch.object(a, "nvidia_gpus", return_value=[]), \
     patch.object(a, "qualcomm_npus", return_value=[npu]), \
     patch.object(a, "meminfo", return_value={"MemTotal": 32 * 2**30}), patch("sys.stdout", new_callable=io.StringIO) as out:
  a.cmd_profile(["--json"])
  npu_profile = json.loads(out.getvalue())
  platform_name.return_value = "x86"
  other_profile = a.machine_profile()
check("profile --json only reports the NPU on Qualcomm hosts", npu_profile["gpus"] == [npu] and not other_profile["gpus"])
npu_runtime = dict(runtime, gpus=["qualcomm-x2-elite"], run={"devices": ["fastrpc"]})
check("a Qualcomm runtime may target the vendor or the X2 Elite",
      not a.validate_runtime("server", npu_runtime) and not a.validate_runtime("server", dict(npu_runtime, gpus=["qualcomm"])))
check("the NPU runtime matches only its target", a.runtime_supports(npu_runtime, npu)
      and not a.runtime_supports(npu_runtime, gpu) and not a.runtime_supports(runtime, npu))
for devices in ([], ["render"], ["fastrpc", "render"], ["fastrpc", "kfd"], ["fastrpc", "cdi-nvidia"]):
  check(f"an NPU runtime refuses {devices}", bool(a.validate_runtime("server", dict(npu_runtime, run={"devices": devices}))))
for vendor, devices in (("amd", ["render"]), ("intel", ["render"]), ("nvidia", ["cdi-nvidia"]), ("cpu", [])):
  check(f"FastRPC is unavailable to {vendor} runtimes",
        bool(a.validate_runtime("server", dict(runtime, gpus=[vendor], run={"devices": devices + ["fastrpc"]}))))
check("FastRPC exposes only the CDSP, system DMA heap and read-only DSP folder",
      a.device_lines(npu_runtime, npu) == ["AddDevice=/dev/fastrpc-cdsp", "AddDevice=/dev/dma_heap/system",
                                           f"Volume={dsp}:/vendor/dsp:ro"])
raises("Quadlet refuses an unsafe DSP folder", lambda: a.device_lines(npu_runtime, dict(npu, dsp_dir="/a b:/etc")))
subids = f"{os.environ.get('USER') or Path(os.environ['HOME']).name}:100000:65536\n"
with patch.object(a, "_read", return_value=subids), patch.object(os, "access", return_value=True) as access:
  a.preflight(npu_runtime, npu)
  check("FastRPC preflight checks both devices for read access only",
        [c.args for c in access.call_args_list] == [(a.FASTRPC_NODE, os.R_OK), (a.DMA_HEAP_NODE, os.R_OK)])
  access.return_value = False
  raises("preflight rechecks access after detection", lambda: a.preflight(npu_runtime, npu), a.FASTRPC_NODE)
  raises("preflight rejects removed firmware", lambda: a.preflight(npu_runtime, dict(npu, dsp_dir=str(qcom / "gone"))), "is gone")
  raises("preflight reports the NPU issue", lambda: a.preflight(npu_runtime, dict(npu, issue="missing shell")), "missing shell")

# The NPUs beside an AMD or Intel GPU.
accel, dev_accel = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
for name, vendor, device in (("accel0", "0x1022", "0x17f0"), ("accel1", "0x8086", "0xb03e"), ("accel2", "0x1022", "0x1502"), ("accel3", "0x1da3", "0x1000")):
  (accel / name / "device").mkdir(parents=True)
  (accel / name / "device/vendor").write_text(vendor + "\n")
  (accel / name / "device/device").write_text(device + "\n")
  (dev_accel / name).touch()
def detect_accel(memlock=2 * 2**30):
  with patch.object(a, "user_memlock_bytes", return_value=memlock), patch.object(a, "meminfo", return_value={"MemTotal": 32 * 2**30}):
    return real_npus(str(accel), str(dev_accel))
amd_npu, intel_npu = detect_accel()
check("XDNA2 and Intel NPUs are found, an older or unknown one isn't",
      (amd_npu["family"], intel_npu["family"]) == ("npu-amd-xdna2", "npu-intel") and not amd_npu["issue"] and not intel_npu["issue"]
      and amd_npu["accel_node"] == str(dev_accel / "accel0") and amd_npu["memory_gib"] == 16, (amd_npu, intel_npu))
check("only AMD's NPU needs a session that may lock its memory",
      ["lock 2 GiB" in found["issue"] for found in detect_accel(8 * 2**20)] == [True, False])
(dev_accel / "accel1").unlink()
check("an NPU whose node can't be opened says so", "accel1" in detect_accel()[1]["issue"])
check("a machine without NPUs has none", real_npus("/nonexistent") == [])
check("an NPU ranks below the GPU beside it, however large",
      a.choose_gpu({"gpus": [dict(amd_npu, memory_gib=999), gpu]}) is gpu)
accel_runtime = dict(runtime, gpus=["npu-amd-xdna2"], run={"devices": ["accel"], "memlock": "2g"})
check("an NPU runtime runs on its own NPU only", not a.validate_runtime("server", accel_runtime) and a.runtime_supports(accel_runtime, amd_npu)
      and not any(a.runtime_supports(accel_runtime, other) for other in (intel_npu, gpu, npu)) and not a.runtime_supports(runtime, amd_npu))
for gpus, devices in ((["npu-intel"], ["render"]), (["npu-intel"], ["accel", "render"]), (["amd"], ["render", "accel"]), (["nvidia"], ["cdi-nvidia", "accel"]), (["qualcomm"], ["fastrpc", "accel"]), (["cpu"], ["accel"])):
  check(f"{gpus[0]} can't be reached through {devices}", bool(a.validate_runtime("server", dict(runtime, gpus=gpus, run={"devices": devices}))))
with patch.object(a, "port_for", return_value=11499):
  accel_text = a.render_container("server", recipe, accel_runtime, variant, {"model": "model"}, amd_npu, "b" * 16)
check("an NPU's container gets its node, and inherits the memory it may lock, so health checks can enter it",
      f"AddDevice={dev_accel / 'accel0'}" in accel_text and "Ulimit=memlock" not in accel_text and "LimitMEMLOCK=2G" in accel_text.split("[Service]")[1], accel_text)
with patch.object(a, "need_disk"), patch.object(a, "stream") as streamed, patch.object(a.subprocess, "run"):
  a.prepare_setup("npu", "b" * 16, dict(accel_runtime, prepare={"command": ["compile"], "gib": 1}), intel_npu)
argv = streamed.call_args.args[0]
check("a prepare step gets the NPU it compiles for", argv[argv.index("--device") + 1] == intel_npu["accel_node"], argv)

npu_variant = dict(variant, peak_ram_gib=6, peak_gpu_gib=3.7)
npu_catalog = SimpleNamespace(recipes={"model": dict(recipe, variant=[npu_variant])}, runtimes={"server": npu_runtime})
check("the NPU fits at the window limit and cannot exceed it even in Tiny",
      a.compatibility(npu_catalog, "model", npu_profile, npu) == (npu_variant, "")
      and not a.fits(dict(npu_variant, peak_gpu_gib=3.8), dict(npu_profile, tiny=True), npu)[0])
unready = dict(npu, issue="missing shell")
npu_manifest = {"recipe_id": "model", "variant": npu_variant, "gpu": npu["family"]}
unready_profile = dict(npu_profile, gpus=[unready])
check("an unavailable NPU explains why at setup and start",
      a.compatibility(npu_catalog, "model", npu_profile, unready) == (None, "missing shell")
      and a.start_fit(npu_manifest, unready_profile) == (False, "missing shell"))
with patch.object(a, "resolve_model", return_value=npu_manifest), patch.object(a, "unit_active", return_value=False), \
     patch.object(a, "write_status"), patch.object(a, "evict_idle_weights"), patch.object(a, "repair_unit_hooks"), \
     patch.object(a, "check_headroom") as headroom, patch.object(a, "systemctl") as ctl:
  raises("a start rechecks the NPU after setup", lambda: a._start(SimpleNamespace(recipe="model"), npu_catalog, unready_profile), "missing shell")
  check("an NPU issue prevents the memory check and unit start", not headroom.called and not ctl.called)

# A firmware package can move the board's DSP folder after use wrote the Quadlet.
old_npu = dict(npu, dsp_dir=str(conf.parent / "old"))
saved_setup = dict(npu_manifest, recipe=npu_catalog.recipes["model"], runtime=npu_runtime, image=npu_runtime["image"],
                   roles={"model": "model.gguf"}, fileset="a" * 16, profile=dict(npu_profile, gpus=[old_npu]))
with patch.object(a, "home", return_value=str(qcom)), patch.object(a, "write_status"), patch.object(a, "evict_idle_weights"), \
     patch.object(a, "free_memory", return_value=(24, 3.7)), patch.object(a, "reclaim_page_cache"), \
     patch.object(a, "ensure_image"), patch.object(a, "ensure_key"), \
     patch.object(a, "systemctl", return_value=SimpleNamespace(returncode=0, stdout="ActiveState=inactive")) as ctl:
  a.save_model(saved_setup, started=False)
  old_unit = a.render_container("model", saved_setup["recipe"], npu_runtime, npu_variant,
                                saved_setup["roles"], old_npu, saved_setup["fileset"])
  a.write_atomic(a.quadlet_path("model"), old_unit)
  check("moving DSP firmware needs no catalog update", a.pending_update(saved_setup, npu_catalog, npu_profile) is None)
  start_model = SimpleNamespace(recipe="model")
  check("start replaces the stale DSP mount and reloads systemd before starting",
        a._start(start_model, npu_catalog, npu_profile) == 0
        and Path(a.quadlet_path("model")).read_text() == old_unit.replace(old_npu["dsp_dir"], str(dsp))
        and [c.args[0] for c in ctl.call_args_list if c.args[0] in ("daemon-reload", "start")] == ["daemon-reload", "start"])
  ctl.reset_mock()
  check("a matching DSP mount needs no further reload",
        a._start(start_model, npu_catalog, npu_profile) == 0 and not any(c.args[0] == "daemon-reload" for c in ctl.call_args_list))

# A 32 GB Arc 140V gets Inkling with 64K unless asked for more: 131K took its desktop down (#220).
inkling = a.load_catalog().recipes["inkling-2-mini-llamacpp"]
for family, ctx, want in (("intel-arc-140v", None, 65536), ("intel-arc-140v", 131072, 131072), ("intel-arc-b390", None, 131072)):
  igpu = {"vendor": "intel", "family": family, "memory_gib": 23.1, "max_memory_gib": 23.1, "unified": True}
  laptop = {"platform": "x86", "ram_gib": 30.8, "ram_class": 32, "gpus": [igpu]}
  picked = a.pick_variant(inkling, laptop, igpu, ctx)[0]
  check(f"Inkling on a 32 GB {family} with ctx {ctx} gets {want}", picked["ctx"] == want, repr(picked))
  with patch.object(a, "free_memory", return_value=(28.0, 23.0)):
    check(f"Voice picks the same Inkling on a 32 GB {family} with ctx {ctx}", a.voice_variant(inkling, picked, laptop, igpu, ctx)["ctx"] == want)

# Weak display-only AMD iGPUs (< 8 CUs, e.g. Radeon 610M / gfx1036) are excluded, while
# compute-capable APUs and discrete AMD cards remain.
kfd = Path(os.environ["HOME"]) / "amd-kfd"
amd_drm = Path(os.environ["HOME"]) / "amd-drm"
for idx, (ver, minor, simd, per_cu, vram_gb, gtt_gb) in enumerate((
    (100306, 128, 4, 2, 0.5, 22.63),    # Radeon 610M (2 CUs, unified) -> excluded
    (110003, 129, 24, 2, 0.5, 22.63),   # Radeon 780M (12 CUs, unified) -> kept
    (110501, 130, 80, 2, 0.5, 60.0),    # Strix Halo (40 CUs, unified) -> kept
    (110000, 131, 4, 2, 24.0, 32.0),    # Discrete AMD card (VRAM >= 4 GiB) -> kept
)):
  node = kfd / str(idx + 1)
  node.mkdir(parents=True)
  (node / "properties").write_text(f"gfx_target_version {ver}\ndrm_render_minor {minor}\nsimd_count {simd}\nsimd_per_cu {per_cu}\n")
  dev = amd_drm / f"renderD{minor}" / "device"
  dev.mkdir(parents=True)
  (dev / "mem_info_vram_total").write_text(f"{int(vram_gb * 2**30)}\n")
  (dev / "mem_info_gtt_total").write_text(f"{int(gtt_gb * 2**30)}\n")
found_amd = a.amd_gpus(str(kfd), str(amd_drm))
check("display-only AMD iGPUs (< 8 CUs) are excluded while APUs and discrete cards stay",
      [g["family"] for g in found_amd] == ["amd-gfx1103", "amd-strix-halo", "amd-gfx1100"], str([g["family"] for g in found_amd]))
amd_card = found_amd[-1]
check("a discrete AMD card is judged by its own VRAM, classed by vram_class, while APUs keep VRAM plus GTT",
      (amd_card["unified"], amd_card["memory_gib"], amd_card["max_memory_gib"], amd_card["vram_class"]) == (False, 24.0, 24.0, 24)
      and amd_card["pdev"] == os.path.basename(os.path.realpath(amd_drm / "renderD131" / "device"))
      and found_amd[1]["memory_gib"] == 60.5 and "vram_class" not in found_amd[1], str(found_amd))
check("a discrete AMD card is a discrete GPU and an APU is not",
      a.discrete_gpu(amd_card) and not a.discrete_gpu(found_amd[1]) and a.gpu_memory_class({"ram_class": 32}, amd_card) == ("vram_class", 24))
(amd_drm / "renderD131" / "device" / "mem_info_vram_used").write_text(f"{6 * 2**30}\n")
(amd_drm / "renderD131" / "device" / "mem_info_gtt_used").write_text(f"{3 * 2**30}\n")
with patch.object(a, "meminfo", return_value={"MemAvailable": 10 * 2**30}):
  check("free memory on a discrete AMD card is its VRAM less what's used of it, GTT apart", a.free_memory(amd_card) == (10.0, 18.0))
card_variant = {"peak_ram_gib": 4, "peak_gpu_gib": 12}
shared_variant = {"peak_ram_gib": 12, "peak_gpu_gib": 12}
small_ram = {"platform": "x86", "ram_gib": 13.3, "ram_class": 32, "gpus": [amd_card]}
check("a variant needing less RAM than GPU memory is sized for a discrete card, and only a discrete GPU takes it",
      a.fits(card_variant, small_ram, amd_card) == (True, "")
      and a.fits(card_variant, {"platform": "x86", "ram_gib": 64, "ram_class": 64, "gpus": [found_amd[1]]}, found_amd[1])[1].startswith("sized for a discrete GPU"))
both = {"kind": "image", "variant": [shared_variant, card_variant]}
apu_profile = {"platform": "x86", "ram_gib": 64, "ram_class": 64, "gpus": [found_amd[1]]}
big_card = {"platform": "x86", "ram_gib": 64, "ram_class": 64, "gpus": [amd_card]}
check("a discrete card picks the variant sized for its VRAM, an APU the one sized for shared memory, and a card short of RAM still fits",
      a.pick_variant(both, big_card, amd_card)[0] is card_variant
      and a.pick_variant(both, apu_profile, found_amd[1])[0] is shared_variant
      and a.pick_variant(both, small_ram, amd_card)[0] is card_variant)
text_both = {"variant": [{"ctx": 131072, "peak_ram_gib": 22, "peak_gpu_gib": 21}, {"ctx": 65536, "peak_ram_gib": 4, "peak_gpu_gib": 15}]}
card_16 = dict(amd_card, family="amd-gfx1200", vram_gib=15.92, memory_gib=15.92, max_memory_gib=15.92, vram_class=16)
check("a longer context that outgrows a card's VRAM gives way to the shorter one sized for it",
      a.pick_variant(text_both, dict(big_card, gpus=[card_16]), card_16)[0]["ctx"] == 65536
      and a.pick_variant(text_both, big_card, amd_card)[0]["ctx"] == 131072
      and a.pick_variant(text_both, apu_profile, found_amd[1])[0]["ctx"] == 131072)
# A variant that names GPUs is for them alone: they take it over the ones that name none, and
# every other GPU never sees it. Qwen3.6 on an M3, whose driver ends a 2048-token batch.
any_gpu_variant = {"ctx": 32768, "peak_ram_gib": 21, "peak_gpu_gib": 21, "args": ["-ub", "2048"]}
m3_variant = dict(any_gpu_variant, gpus=["apple-m3", "apple-m3-pro", "apple-m3-max"], args=["-ub", "512"])
by_gpu = {"kind": "text", "variant": [any_gpu_variant, m3_variant]}
def apple(family):
  return {"vendor": "apple", "family": family, "unified": True, "memory_gib": 24, "vram_gib": 0, "gtt_gib": 0}
mac_profile = {"ram_gib": 48, "gpus": []}
check("a variant that names GPUs is the one they take",
      a.pick_variant(by_gpu, mac_profile, apple("apple-m3-max"))[0] is m3_variant
      and a.pick_variant(by_gpu, mac_profile, apple("apple-m3-pro"), ctx=32768)[0] is m3_variant)
check("a variant that names GPUs is not offered to another",
      a.pick_variant(by_gpu, mac_profile, apple("apple-m1-pro"))[0] is any_gpu_variant
      and a.pick_variant(by_gpu, mac_profile, apple("apple-m4-pro"))[0] is any_gpu_variant
      and a.ordered_variants(by_gpu, apple("apple-m1-pro")) == [any_gpu_variant])
check("a variant may name a vendor", a.pick_variant({"variant": [any_gpu_variant, dict(m3_variant, gpus=["apple"])]}, mac_profile, apple("apple-m2"))[0]["args"] == ["-ub", "512"])
check("a recipe with variants for other GPUs only has none here",
      a.pick_variant({"variant": [m3_variant]}, mac_profile, apple("apple-m1-pro")) == (None, "no variants"))
raises("a context no variant for this GPU has names each of its contexts once",
       lambda: a.pick_variant(by_gpu, mac_profile, apple("apple-m3-max"), ctx=4096), "have: 32768)")

# Fit goes by the card's size: a card that also drives a desktop can't give the largest variant its
# 15 GiB, however many models stop, so use sets up the next one that fits what the card can give.
full_variant = {"peak_ram_gib": 4, "peak_gpu_gib": 15}
offload_variant = {"peak_ram_gib": 14, "peak_gpu_gib": 8, "args": ["--offload-to-cpu"]}
shared_card = {"kind": "image", "variant": [full_variant, offload_variant]}
card_profile = dict(big_card, gpus=[card_16])
def roomy(recipe, variant, free_vram, held=0.0, gpu=card_16, profile=card_profile, allow_shorter=False):
  with (patch.object(a, "free_memory", return_value=(40.0, free_vram)),
        patch.object(a, "local_held_vram_gib", return_value=held)):
    return a.roomy_variant(recipe, variant, profile, gpu, allow_shorter=allow_shorter)
check("a card with room for the largest variant keeps it, counting what running models would free",
      a.pick_variant(shared_card, card_profile, card_16)[0] is full_variant
      and roomy(shared_card, full_variant, 15.2) is full_variant
      and roomy(shared_card, full_variant, 4.0, held=11.5) is full_variant)
check("a card whose desktop leaves less than the largest variant needs takes the next one that fits the room",
      roomy(shared_card, full_variant, 13.6) is offload_variant
      and roomy(shared_card, full_variant, 6.6, held=7.0) is offload_variant)
check("the largest variant stays where no other fits the room, the RAM, or the same context",
      roomy(shared_card, full_variant, 5.0) is full_variant
      and roomy(shared_card, full_variant, 13.6, profile=dict(card_profile, ram_gib=16)) is full_variant
      and roomy(text_both, text_both["variant"][1], 13.6) is text_both["variant"][1]
      and roomy({"variant": [dict(full_variant, ctx=65536), dict(offload_variant, ctx=32768)]}, full_variant, 13.6) is full_variant)
check("a unified GPU, whose desktop shares its RAM by design, is left alone",
      roomy(shared_card, full_variant, 13.6, gpu=found_amd[1], profile=apu_profile) is full_variant)
rtx_laptop = dict(amd_card, vendor="nvidia", family="nvidia-rtx5090-laptop")
laptop_profile = dict(big_card, gpus=[rtx_laptop])
laptop_qwen = bounded_spark_catalog.recipes["qwen4-35b-a3b-llamacpp-cuda-x86"]
laptop_variant, _ = a.pick_variant(laptop_qwen, laptop_profile, rtx_laptop)
check("a busy RTX 5090 Laptop uses 96K when the context was left to the engine",
      laptop_variant["ctx"] == 131072
      and roomy(laptop_qwen, laptop_variant, 23.45, gpu=rtx_laptop, profile=laptop_profile, allow_shorter=True) is laptop_variant
      and roomy(laptop_qwen, laptop_variant, 23.2, gpu=rtx_laptop, profile=laptop_profile, allow_shorter=True)["ctx"] == 98304
      and roomy(laptop_qwen, laptop_variant, 23.2, gpu=rtx_laptop, profile=laptop_profile) is laptop_variant)
rtx_desktop = dict(amd_card, vendor="nvidia", family="nvidia-rtx4090")
smaller_rtx = dict(card_16, vendor="nvidia", family="nvidia-rtx5080")
for offload_id in ("qwen4-35b-a3b-llamacpp-cuda-offload", "inkling-2-mini-llamacpp-cuda-offload"):
  offload_recipe = bounded_spark_catalog.recipes[offload_id]
  check(f"{offload_id} uses 128K on the measured RTX 4090 and 64K on a 16 GiB card",
        a.pick_variant(offload_recipe, dict(big_card, gpus=[rtx_desktop]), rtx_desktop)[0]["ctx"] == 131072
        and a.pick_variant(offload_recipe, dict(card_profile, gpus=[smaller_rtx]), smaller_rtx)[0]["ctx"] == 65536)
with (patch.object(a, "known_models", return_value=["running", "stopping", "idle"]),
      patch.object(a, "unit_props", side_effect=lambda rid, *_: {
        "running": {"ActiveState": "active", "ControlGroup": "/running"},
        "stopping": {"ActiveState": "deactivating", "ControlGroup": "/stopping"},
        "idle": {"ActiveState": "inactive", "ControlGroup": ""},
      }[rid]),
      patch.object(a, "gpu_held_vram_bytes", side_effect=lambda cg, g: (4 if cg == "/running" else 7) * 2**30)):
  check("local_held_vram_gib counts VRAM held by both running and deactivating models",
        a.local_held_vram_gib(card_16) == 11.0)

amd_cg = Path(os.environ["HOME"]) / "amd-cg"
amd_proc = Path(os.environ["HOME"]) / "amd-proc"
(amd_cg / "unit").mkdir(parents=True)
(amd_cg / "unit" / "cgroup.procs").write_text("4242\n4243\n")
for pid, fds in (("4242", {"3": ("7", amd_card["pdev"], "4194304 KiB"), "4": ("7", amd_card["pdev"], "4194304 KiB")}),
                 ("4243", {"5": ("9", amd_card["pdev"], "1024 MiB"), "6": ("11", "0000:00:02.0", "2048 MiB")})):
  (amd_proc / pid / "fdinfo").mkdir(parents=True)
  for fd, (client, pdev, vram) in fds.items():
    (amd_proc / pid / "fdinfo" / fd).write_text(f"drm-driver:\tamdgpu\ndrm-pdev:\t{pdev}\ndrm-client-id:\t{client}\ndrm-memory-vram:\t{vram}\n")
(amd_proc / "4243" / "fdinfo" / "7").write_text("drm-driver:\txe\ndrm-pdev:\t0000:0a:00.0\ndrm-client-id:\t21\ndrm-total-vram0:\t3 GiB\ndrm-resident-vram0:\t2097152 KiB\n")
check("an xe client's resident VRAM counts for an Arc card", a.drm_held_vram_bytes("/unit", "0000:0a:00.0", str(amd_cg), str(amd_proc)) == 2 * 2**30)
check("discrete AMD VRAM held by a cgroup counts each GPU client once, on that card only",
      a.drm_held_vram_bytes("/unit", amd_card["pdev"], str(amd_cg), str(amd_proc)) == 5 * 2**30)
with patch.object(a, "drm_held_vram_bytes", return_value=3 * 2**30) as amd_vram, patch.object(a, "held_vram_bytes", side_effect=AssertionError("AMD VRAM isn't NVIDIA's")):
  check("the VRAM a model holds on a discrete AMD card comes from fdinfo, by the card's PCI address",
        a.gpu_held_vram_bytes("/unit", amd_card) == 3 * 2**30 and amd_vram.call_args.args == ("/unit", amd_card["pdev"]))

# AMD APU unified detection across BIOS UMA carve-out sizes (4 GiB, 64 GiB, 96 GiB) vs discrete GPUs.
uma_kfd = Path(os.environ["HOME"]) / "amd-uma-kfd"
uma_drm = Path(os.environ["HOME"]) / "amd-uma-drm"
# CPU-only KFD Node 0 (always present on real Linux systems) must be skipped and never leak onto dGPUs.
(uma_kfd / "0").mkdir(parents=True)
(uma_kfd / "0" / "properties").write_text("cpu_cores_count 32\ngfx_target_version 0\ndrm_render_minor 0\n")
uma_cases = (
    (110501, 128, 80, 2, 0, 4.0, 176.57),    # Framework Desktop Gorgon Halo: 4.0 GiB BIOS UMA + 176.57 GiB GTT
    (110501, 129, 80, 2, 0, 64.0, 54.0),     # Strix/Gorgon Halo with 64 GiB BIOS UMA
    (110501, 130, 80, 2, 0, 96.0, 15.0),     # Strix/Gorgon Halo with 96 GiB BIOS UMA
    (110000, 131, 96, 2, 0, 24.0, 32.0),     # Discrete RX 7900 XTX (24 GiB VRAM)
    (120001, 132, 64, 2, 0, 16.0, 32.0),     # Discrete RX 9070 XT (16 GiB VRAM)
    (120500, 133, 64, 2, 16, 8.0, 56.0),     # Unknown gfx with KFD cpu_cores_count > 0 -> unified
)
for idx, (ver, minor, simd, per_cu, cpu_cores, vram_gb, gtt_gb) in enumerate(uma_cases):
  node = uma_kfd / str(idx + 1)
  node.mkdir(parents=True)
  (node / "properties").write_text(
      f"cpu_cores_count {cpu_cores}\ngfx_target_version {ver}\ndrm_render_minor {minor}\nsimd_count {simd}\nsimd_per_cu {per_cu}\n"
  )
  dev = uma_drm / f"renderD{minor}" / "device"
  dev.mkdir(parents=True)
  (dev / "vendor").write_text("0x1002\n")
  (dev / "mem_info_vram_total").write_text(f"{int(round(vram_gb * 2**30))}\n")
  (dev / "mem_info_gtt_total").write_text(f"{int(round(gtt_gb * 2**30))}\n")
uma_amd = a.amd_gpus(str(uma_kfd), str(uma_drm))
check("AMD APUs with >= 4 GiB BIOS UMA (4/64/96 GiB) are unified while discrete AMD cards are not",
      [(g["gfx"], g["vram_gib"], g["unified"]) for g in uma_amd] == [
          ("gfx1151", 4.0, True),
          ("gfx1151", 64.0, True),
          ("gfx1151", 96.0, True),
          ("gfx1100", 24.0, False),
          ("gfx1201", 16.0, False),
          ("gfx1250", 8.0, True),
      ], str([(g["gfx"], g["vram_gib"], g["unified"]) for g in uma_amd]))
check("Gorgon Halo 4.0 GiB UMA + 176.57 GiB GTT reports unified=True and 180.57 GiB memory",
      uma_amd[0]["unified"] and uma_amd[0]["vram_gib"] == 4.0 and uma_amd[0]["gtt_gib"] == 176.57 and uma_amd[0]["memory_gib"] == 180.57,
      str(uma_amd[0]))
check("discrete AMD GPUs size memory_gib and max_memory_gib by VRAM only, not PCIe GTT",
      uma_amd[3]["memory_gib"] == 24.0 and a.gpu_memory_ceiling_gib(uma_amd[3], 128.0) == 24.0
      and uma_amd[4]["memory_gib"] == 16.0 and a.gpu_memory_ceiling_gib(uma_amd[4], 128.0) == 16.0,
      str((uma_amd[3], uma_amd[4])))

# DRM_IOCTL_AMDGPU_INFO (AMDGPU_IDS_FLAGS_FUSION) authoritatively distinguishes future APUs from dGPUs.
import ctypes as _ctypes, errno as _errno, struct as _struct
ioctl_kfd = Path(os.environ["HOME"]) / "amd-ioctl-kfd"
ioctl_drm = Path(os.environ["HOME"]) / "amd-ioctl-drm"
for idx, (ver, minor, cpu_cores, vram_gb, gtt_gb, vendor_id) in enumerate((
    (120500, 128, 0, 16.0, 64.0, "0x1002"),  # Future unlisted APU with 16 GiB UMA -> FUSION=1 -> unified=True
    (110000, 129, 0, 2.0, 32.0, "0x1002"),   # Small-VRAM dGPU -> FUSION=0 -> unified=False
)):
  node = ioctl_kfd / str(idx + 1)
  node.mkdir(parents=True)
  (node / "properties").write_text(
      f"cpu_cores_count {cpu_cores}\ngfx_target_version {ver}\ndrm_render_minor {minor}\nsimd_count 64\nsimd_per_cu 2\n"
  )
  dev = ioctl_drm / f"renderD{minor}" / "device"
  dev.mkdir(parents=True)
  if vendor_id is not None:
    (dev / "vendor").write_text(f"{vendor_id}\n")
  (dev / "mem_info_vram_total").write_text(f"{int(vram_gb * 2**30)}\n")
  (dev / "mem_info_gtt_total").write_text(f"{int(gtt_gb * 2**30)}\n")
fake_fds = {"/fake-dri/renderD128": (1001, a.AMDGPU_IDS_FLAGS_FUSION), "/fake-dri/renderD129": (1002, 0)}
fd_to_flags = {fd: flags for fd, flags in fake_fds.values()}
def _fake_ioctl(fd, request, req):
  assert request == a.DRM_IOCTL_AMDGPU_INFO
  ptr, size, query = _struct.unpack_from("=QII", req, 0)
  assert query == a.AMDGPU_INFO_DEV_INFO and size >= a.AMDGPU_IDS_FLAGS_OFFSET + 8
  _ctypes.memmove(ptr + a.AMDGPU_IDS_FLAGS_OFFSET, _struct.pack("=Q", fd_to_flags[fd]), 8)
  return 0
with patch.object(a.os, "open", side_effect=lambda path, flags: fake_fds[path][0]), \
     patch.object(a.os, "close"), \
     patch.object(a.fcntl, "ioctl", side_effect=_fake_ioctl):
  ioctl_amd = a.amd_gpus(str(ioctl_kfd), str(ioctl_drm), dev_dri="/fake-dri")
check("DRM AMDGPU_INFO FUSION flag detects unlisted APUs and keeps small-VRAM dGPUs discrete",
      [(g["gfx"], g["unified"], g["memory_gib"]) for g in ioctl_amd] == [("gfx1250", True, 80.0), ("gfx1100", False, 2.0)],
      str([(g["gfx"], g["unified"], g["memory_gib"]) for g in ioctl_amd]))

# Unverified/non-AMD vendor never receives DRM_IOCTL_AMDGPU_INFO; open/ioctl errors fall back cleanly.
fallback_kfd = Path(os.environ["HOME"]) / "amd-fallback-kfd"
fallback_drm = Path(os.environ["HOME"]) / "amd-fallback-drm"
for idx, (ver, minor, cpu_cores, vram_gb, gtt_gb, vendor_id) in enumerate((
    (120500, 128, 16, 8.0, 56.0, "0x1002"),   # KFD cpu_cores_count > 0 fallback -> unified=True
    (110501, 129, 0, 64.0, 54.0, "0x1002"),   # AMD_APU_GFX fallback -> unified=True
    (120500, 130, 0, 2.0, 30.0, "0x1002"),    # vram < 4 GiB fallback -> unified=True
    (110000, 131, 0, 24.0, 32.0, "0x1002"),   # discrete fallback -> unified=False
    (110000, 132, 0, 24.0, 32.0, None),       # missing vendor -> ioctl never attempted -> unified=False
)):
  node = fallback_kfd / str(idx + 1)
  node.mkdir(parents=True)
  (node / "properties").write_text(
      f"cpu_cores_count {cpu_cores}\ngfx_target_version {ver}\ndrm_render_minor {minor}\nsimd_count 64\nsimd_per_cu 2\n"
  )
  dev = fallback_drm / f"renderD{minor}" / "device"
  dev.mkdir(parents=True)
  if vendor_id is not None:
    (dev / "vendor").write_text(f"{vendor_id}\n")
  (dev / "mem_info_vram_total").write_text(f"{int(vram_gb * 2**30)}\n")
  (dev / "mem_info_gtt_total").write_text(f"{int(gtt_gb * 2**30)}\n")
expected_fallback = [("gfx1250", True), ("gfx1151", True), ("gfx1250", True), ("gfx1100", False), ("gfx1100", False)]
for err_name, err in (("PermissionError", PermissionError("EACCES")), ("FileNotFoundError", FileNotFoundError("ENOENT"))):
  opened_paths = []
  def _fail_open(path, flags, _err=err, _paths=opened_paths):
    _paths.append(path)
    raise _err
  with patch.object(a.os, "open", side_effect=_fail_open):
    fb_amd = a.amd_gpus(str(fallback_kfd), str(fallback_drm), dev_dri="/fake-dri")
  check(f"AMD unified detection falls back cleanly when render node open raises {err_name}",
        [(g["gfx"], g["unified"]) for g in fb_amd] == expected_fallback
        and "/fake-dri/renderD132" not in opened_paths,
        str(([(g["gfx"], g["unified"]) for g in fb_amd], opened_paths)))
closed_fds = []
with patch.object(a.os, "open", return_value=777), \
     patch.object(a.os, "close", side_effect=closed_fds.append), \
     patch.object(a.fcntl, "ioctl", side_effect=OSError(_errno.ENOTTY, "Inappropriate ioctl for device")):
  enotty_amd = a.amd_gpus(str(fallback_kfd), str(fallback_drm), dev_dri="/fake-dri")
check("AMD unified detection closes fd and falls back cleanly when ioctl raises ENOTTY",
      [(g["gfx"], g["unified"]) for g in enotty_amd] == expected_fallback and closed_fds == [777, 777, 777, 777],
      str(([(g["gfx"], g["unified"]) for g in enotty_amd], closed_fds)))

# Discrete NVIDIA GPUs on x86: detected via nvidia-smi, classed by vram_class, and outrank iGPUs.
smi_rows = [
    "0, NVIDIA GeForce RTX 5070 Laptop GPU, 8151, 12.0, GPU-1111",
    "1, NVIDIA GeForce RTX 4090, 24576, 8.9, GPU-2222",
    "2, NVIDIA GeForce RTX 5090, 32607, 12.0, GPU-3333",
]
with patch.object(a, "_nvidia_smi", return_value=smi_rows):
  nv_cards = a.nvidia_gpus()
check("discrete NVIDIA GPUs parse name, VRAM, vram_class and unified=False",
      [(g["family"], g["vram_class"], g["unified"]) for g in nv_cards] == [
          ("nvidia-rtx5070-laptop", 8, False),
          ("nvidia-rtx4090", 24, False),
          ("nvidia-rtx5090", 32, False),
      ], str(nv_cards))
with patch.object(a, "platform_name", return_value="aarch64-gb10"), patch.object(a, "amd_gpus", return_value=[]), \
     patch.object(a, "intel_gpus", return_value=[]), patch.object(a, "apple_gpus", return_value=[]), patch.object(a, "nvidia_gpus", side_effect=AssertionError("unified platform should not probe discrete nvidia")), \
     patch.object(a, "meminfo", return_value={"MemTotal": 120 * 2**30}), patch.object(a, "_nvidia_smi", return_value=[]):
  check("unified NVIDIA platforms do not also probe discrete NVIDIA cards", [g["family"] for g in a.machine_profile()["gpus"]] == ["nvidia-gb10"])
gb10_rt = {"gpus": ["nvidia-gb10"], "run": {"devices": ["cdi-nvidia"]}}
def gb10_profile(smi):
  with patch.object(a, "platform_name", return_value="aarch64-gb10"), patch.object(a, "amd_gpus", side_effect=lambda: []), \
       patch.object(a, "intel_gpus", side_effect=lambda ram: []), patch.object(a, "apple_gpus", side_effect=lambda ram: []), \
       patch.object(a, "meminfo", return_value={"MemTotal": 120 * 2**30}), \
       patch.object(a, "_nvidia_smi", return_value=smi):
    return a.machine_profile()["gpus"][0]
gb10_580, gb10_unread = gb10_profile(["580.95.05"]), gb10_profile([])
check("unified NVIDIA platforms read the driver that CUDA runtimes are gated on",
      gb10_580["driver_version"] == "580.95.05" and not a.runtime_supports(gb10_rt, gb10_580)
      and a.runtime_supports(gb10_rt, dict(gb10_580, driver_version="620.70.06"))
      and gb10_unread["driver_version"] == "" and a.runtime_supports(gb10_rt, gb10_unread), str((gb10_580, gb10_unread)))

igpu_big_gtt = {"vendor": "amd", "family": "amd-gfx1103", "render_node": "/dev/dri/renderD128", "unified": True, "memory_gib": 54.4}
dgpu_card = {"vendor": "amd", "family": "amd-gfx1100", "render_node": "/dev/dri/renderD129", "unified": False, "memory_gib": 24.0}
dual_amd = {"platform": "x86", "ram_gib": 64, "ram_class": 64, "gpus": [igpu_big_gtt, dgpu_card]}
small_img = {"kind": "image", "variant": [{"peak_ram_gib": 11, "peak_gpu_gib": 11}]}
big_vid = {"kind": "video", "variant": [{"peak_ram_gib": 38, "peak_gpu_gib": 38}]}
amd_rt = {"gpus": ["amd"]}
check("recipe_gpu prefers a discrete GPU when it fits, and falls back to a larger fitting integrated GPU",
      a.recipe_gpu(dual_amd, small_img, runtime=amd_rt) == dgpu_card
      and a.recipe_gpu(dual_amd, big_vid, runtime=amd_rt) == igpu_big_gtt)
halo_catalog = a.load_catalog()
halo_qwen = "qwen4-35b-a3b-iq4-llamacpp"
halo_gpu = dict(igpu_big_gtt, family="amd-strix-halo", vram_gib=0.5, memory_gib=23)
mi210 = dict(dgpu_card, family="amd-gfx90a", vram_gib=64, memory_gib=64, vram_class=64)
halo_profile = dict(dual_amd, ram_gib=31, ram_class=32, gpus=[halo_gpu, mi210])
halo_runtime = halo_catalog.runtimes[halo_catalog.recipes[halo_qwen]["runtime"]]
halo_rows = {row["id"]: row for row in a.recipe_listing(halo_catalog, halo_profile)}
check("the Halo Qwen4 preset stays offered and uses the Halo GPU beside a larger discrete card",
      halo_rows[halo_qwen]["available"]
      and a.recipe_gpu(halo_profile, halo_catalog.recipes[halo_qwen], runtime=halo_runtime) == halo_gpu
      and a.compatibility(halo_catalog, halo_qwen, halo_profile, mi210)[0] is None)

dual_cat = SimpleNamespace(
  recipes={"big-vid": dict(big_vid, runtime="amd-rt", hardware=[{"gpu": "amd-gfx1103", "ram_class": 64, "measured": "m.toml"}])},
  runtimes={"amd-rt": amd_rt},
  best={"class": [{"gpu": "amd-gfx1103", "ram_class": 64, "recipes": ["big-vid"], "videos": ["big-vid"]}]},
)
check("resolve_best preserves the fitting GPU it selected",
      a.resolve_best(dual_cat, dual_amd, field="videos")[3] == igpu_big_gtt)
dgpu_5070 = nv_cards[0]
dual_profile = {"platform": "x86", "ram_gib": 30.63, "ram_class": 32, "gpus": [igpu_big_gtt, dgpu_5070]}
check("a discrete GPU outranks an integrated GPU even when GTT exceeds VRAM", a.choose_gpu(dual_profile) == dgpu_5070)
pair_gpu = {"vendor": "nvidia", "family": "nvidia-gb10-pair", "nodes": 2, "unified": True, "memory_gib": 120}
check("a paired unified GPU still outranks a single discrete GPU", a.choose_gpu({"platform": "aarch64-gb10", "ram_gib": 120, "ram_class": 128, "gpus": [dgpu_5070, pair_gpu]}) == pair_gpu)

with patch.object(a, "_nvidia_smi", return_value=["7168"]), patch.object(a, "meminfo", return_value={"MemAvailable": 20 * 2**30}):
  check("free memory on a discrete NVIDIA GPU reads free VRAM from nvidia-smi", a.free_memory(dgpu_5070) == (20.0, 7.0))

nv_cg = Path(os.environ["HOME"]) / "nv-cg"
(nv_cg / "unit").mkdir(parents=True)
(nv_cg / "unit" / "memory.stat").write_text(f"anon {2**30}\n")
(nv_cg / "unit" / "cgroup.procs").write_text("424242\n")
with patch.object(a.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="424242, 4096\n999999, 8192\n")):
  check("held_bytes includes discrete NVIDIA VRAM held by processes in the cgroup",
        a.held_bytes("/unit", str(nv_cg), str(nv_cg / "no-proc")) == 5 * 2**30)
  check("held_vram_bytes reports only discrete NVIDIA VRAM held by processes in the cgroup",
        a.held_vram_bytes("/unit", str(nv_cg)) == 4 * 2**30)

# Discrete GPU list and status records report VRAM rather than host RAM.
dgpu_profile = {"platform": "x86", "ram_gib": 128.0, "ram_class": 128, "gpus": [nv_cards[1]]}
dgpu_cat = SimpleNamespace(
  root=str(shared),
  recipes={"music-dgpu": {
    "name": "Music", "kind": "music", "runtime": "cuda-x86",
    "hardware": [{"gpu": "nvidia-rtx4090", "measured": "gb10.toml"}],
    "artifacts": [artifact], "variant": [{"peak_ram_gib": 4, "peak_gpu_gib": 8}],
  }},
  runtimes={"cuda-x86": dict(runtime, gpus=["nvidia-discrete"], compute_caps=["8.6", "8.9", "12.0+"], run={"devices": ["cdi-nvidia"]})},
  best={"class": [{"gpu": "nvidia-rtx4090", "vram_class": 24, "music": ["music-dgpu"]}]},
)
dgpu_rows = a.recipe_listing(dgpu_cat, dgpu_profile)
check("recipe_listing reports peak_gpu_gib and memory_kind=vram on a discrete GPU",
      len(dgpu_rows) == 1 and dgpu_rows[0]["memory_gib"] == 8 and dgpu_rows[0]["memory_kind"] == "vram", str(dgpu_rows))
with patch.object(a, "_nvidia_smi", return_value=["16384"]), patch.object(a, "meminfo", return_value={"MemTotal": 128 * 2**30, "MemAvailable": 100 * 2**30}):
  dgpu_status = a.status_record(dgpu_cat, dgpu_profile)
check("status_record reports vram_total_gib, vram_free_gib and vram_device on a discrete NVIDIA GPU",
      dgpu_status.get("vram_total_gib") == 24.0
      and dgpu_status.get("vram_free_gib") == 16.0
      and dgpu_status.get("vram_device") == "GPU-2222", str(dgpu_status))
check("gpu_used_gib uses peak_gpu_gib for media models and observed gpu_used_gib for text models",
      a.gpu_used_gib({"recipe": {"kind": "music"}, "variant": {"peak_ram_gib": 4, "peak_gpu_gib": 8}, "observed": {"gpu_used_gib": 0.2}}) == 8
      and a.gpu_used_gib({"recipe": {"kind": "text"}, "variant": {"peak_ram_gib": 4, "peak_gpu_gib": 23.3}, "observed": {"gpu_used_gib": 22.9}}) == 22.9)

# With two GPUs and nothing measured on either, a model is offered in its build for the stronger one.
hybrid_nvidia = {"vendor": "nvidia", "family": "nvidia-rtx5070-ti-laptop", "memory_gib": 12.0, "max_memory_gib": 12.0, "vram_class": 12, "compute_cap": "12.0", "unified": False}
hybrid_intel = {"vendor": "intel", "family": "intel-arc-140v", "memory_gib": 23.1, "max_memory_gib": 23.1, "unified": True}
hybrid = {"platform": "x86", "ram_gib": 62.0, "ram_class": 64, "gpus": [hybrid_intel, hybrid_nvidia]}
upscalers = {row["id"] for row in a.recipe_listing(a.load_catalog(), hybrid) if row["kind"] == "upscale" and row["available"]}
check("a laptop with Intel and NVIDIA graphics is offered the NVIDIA upscaler", upscalers == {"realesrgan-x4plus-nvidia"}, repr(upscalers))

cdi_rt = {"run": {"devices": ["cdi-nvidia"]}}
check("device_lines binds the selected discrete NVIDIA card by UUID and keeps all for unified NVIDIA",
      a.device_lines(cdi_rt, nv_cards[0]) == ["AddDevice=nvidia.com/gpu=GPU-1111"]
      and a.device_lines(cdi_rt, nv_cards[1]) == ["AddDevice=nvidia.com/gpu=GPU-2222"]
      and a.device_lines(cdi_rt, {"vendor": "nvidia", "family": "nvidia-gb10", "unified": True}) == ["AddDevice=nvidia.com/gpu=all"])

# Discrete vram_class matching, measurement lookup and validation.
vram_entry = {"gpu": "nvidia-rtx4090", "vram_class": 24, "recipes": ["dgpu-model"]}
vram_recipe = dict(recipe, runtime="cuda", hardware=[{"gpu": "nvidia-rtx4090", "measured": "gb10.toml"}])
check("vram_class matches a discrete GPU regardless of host ram_class, inheriting smaller classes only",
      a.match_class({"class": [vram_entry]}, {"ram_class": 64, "platform": "x86"}, nv_cards[1]) == vram_entry
      and a.match_class({"class": [dict(vram_entry, vram_class=16)]}, {"ram_class": 64, "platform": "x86"}, nv_cards[1]) == dict(vram_entry, vram_class=16)
      and a.match_class({"class": [dict(vram_entry, vram_class=32)]}, {"ram_class": 64, "platform": "x86"}, nv_cards[1]) is None)
check("load_measurement resolves per-chip entries for discrete GPUs",
      a.load_measurement(SimpleNamespace(root=str(shared)), vram_recipe, {"ram_class": 64, "platform": "x86"}, nv_cards[1]).get("long", {}).get("decode_tok_s") == 60.0)
check("best entries require exactly one of ram_class or vram_class, and hardware rejects vram_class",
      not a.validate_best({"class": [vram_entry]}, {"dgpu-model": vram_recipe})
      and any("ram_class" in e and "vram_class" in e for e in a.validate_best({"class": [dict(vram_entry, ram_class=64)]}, {"dgpu-model": vram_recipe}))
      and any("vram_class" in e for e in a.validate_recipe("m", dict(vram_recipe, hardware=[{"gpu": "nvidia-rtx4090", "vram_class": 24, "measured": "gb10.toml"}]), {"cuda": dict(runtime, gpus=["nvidia"], run={"devices": ["cdi-nvidia"]})})))
check("a runtime runs on the vendors and classes it lists, and no other",
      a.runtime_supports(dict(runtime, gpus=["intel"]), lunar[0]) and a.runtime_supports(dict(runtime, gpus=["intel-arc-b390"]), arc[0])
      and not a.runtime_supports(dict(runtime, gpus=["intel-arc-b390"]), lunar[0]) and not a.runtime_supports(dict(runtime, gpus=["amd"]), arc[0]))
check("nvidia-discrete matches discrete NVIDIA GPUs without matching unified NVIDIA, AMD or Intel",
      a.runtime_supports(dict(runtime, gpus=["nvidia-discrete"]), nv_cards[0])
      and a.runtime_supports(dict(runtime, gpus=["nvidia-discrete"]), nv_cards[1])
      and not a.runtime_supports(dict(runtime, gpus=["nvidia-discrete"]), {"vendor": "nvidia", "family": "nvidia-gb10", "unified": True})
      and not a.runtime_supports(dict(runtime, gpus=["nvidia-discrete"]), {"vendor": "nvidia", "family": "nvidia-n1x", "unified": True})
      and not a.runtime_supports(dict(runtime, gpus=["nvidia-discrete"]), dgpu_card)
      and not a.runtime_supports(dict(runtime, gpus=["nvidia-discrete"]), arc[0]))
cuda_caps_rt = dict(runtime, gpus=["nvidia-discrete"], compute_caps=["8.6", "8.9", "12.0+"], run={"devices": ["cdi-nvidia"]})
check("compute_caps gates CUDA runtimes to the architectures their kernels support",
      a.runtime_supports(cuda_caps_rt, nv_cards[0])
      and a.runtime_supports(cuda_caps_rt, nv_cards[1])
      and a.runtime_supports(cuda_caps_rt, {"vendor": "nvidia", "family": "nvidia-rtx3090", "unified": False, "compute_cap": "8.6"})
      and a.runtime_supports(cuda_caps_rt, {"vendor": "nvidia", "family": "nvidia-rtx6090", "unified": False, "compute_cap": "12.1"})
      and not a.runtime_supports(cuda_caps_rt, {"vendor": "nvidia", "family": "nvidia-quadro-rtx6000", "unified": False, "compute_cap": "7.5"})
      and not a.runtime_supports(cuda_caps_rt, {"vendor": "nvidia", "family": "nvidia-a100", "unified": False, "compute_cap": "8.0"})
      and not a.runtime_supports(cuda_caps_rt, {"vendor": "nvidia", "family": "nvidia-h100", "unified": False, "compute_cap": "9.0"})
      and not a.runtime_supports(cuda_caps_rt, {"vendor": "nvidia", "family": "nvidia-unknown", "unified": False}))
with patch.object(a, "_nvidia_smi", return_value=["0, NVIDIA GeForce RTX 3090, 24576, 8.6, GPU-4444, 580.196.11"]):
  rtx3090_580 = a.nvidia_gpus()[0]
driver_rt = cuda_caps_rt
check("CUDA runtimes stay off drivers too old to load their kernels",
      rtx3090_580["driver_version"] == "580.196.11"
      and not a.runtime_supports(driver_rt, rtx3090_580)
      and a.runtime_supports(driver_rt, dict(rtx3090_580, driver_version="615.0"))
      and a.runtime_supports(driver_rt, dict(rtx3090_580, driver_version="620.70.06"))
      and a.runtime_supports(driver_rt, dict(rtx3090_580, driver_version=""))
      and a.runtime_supports(dict(runtime, gpus=["nvidia-discrete"]), rtx3090_580), str(rtx3090_580))
older_driver_rt = dict(driver_rt, nvidia_driver=580)
check("a runtime that works on an older driver sets its own minimum",
      a.runtime_supports(older_driver_rt, rtx3090_580)
      and not a.runtime_supports(older_driver_rt, dict(rtx3090_580, driver_version="575.64.05")))
check("validate_runtime checks nvidia_driver's format and requires cdi-nvidia",
      not a.validate_runtime("cuda-x86", older_driver_rt)
      and any("nvidia_driver" in e for e in a.validate_runtime("cuda-x86", dict(driver_rt, nvidia_driver="580")))
      and any("nvidia_driver" in e for e in a.validate_runtime("test", dict(runtime, nvidia_driver=580))))
driver_reason = a.compatibility(SimpleNamespace(recipes={"model": dict(recipe, runtime="cuda-x86")}, runtimes={"cuda-x86": driver_rt}),
                                "model", profile, rtx3090_580)
check("a recipe whose runtime needs a newer driver says so",
      driver_reason[0] is None and "needs NVIDIA driver 615 or newer, this machine has 580.196.11" in driver_reason[1], str(driver_reason))
check("validate_runtime checks compute_caps format and requires cdi-nvidia",
      not a.validate_runtime("cuda-x86", cuda_caps_rt)
      and any("compute_caps" in e for e in a.validate_runtime("cuda-x86", dict(cuda_caps_rt, compute_caps=[])))
      and any("compute_caps" in e for e in a.validate_runtime("cuda-x86", dict(cuda_caps_rt, compute_caps=["sm_86"])))
      and any("compute_caps" in e for e in a.validate_runtime("intel-rt", dict(runtime, gpus=["intel"], compute_caps=["8.6"]))))
check("a recipe nobody measured on this machine is available when its runtime runs here and it fits",
      a.compatibility(SimpleNamespace(recipes={"model": recipe}, runtimes={"server": dict(runtime, gpus=["intel"])}), "model", profile, arc[0])[0] is not None)
check("a runtime's gpus must be vendors or GPU classes its devices reach",
      any("gpus" in e for e in a.validate_runtime("server", dict(runtime, gpus=[])))
      and any("gpus" in e for e in a.validate_runtime("server", dict(runtime, gpus=["arm"])))
      and any("can't be reached" in e for e in a.validate_runtime("server", dict(runtime, gpus=["nvidia-gb10"], run={"devices": ["render"]})))
      and any("can't be reached" in e for e in a.validate_runtime("server", dict(runtime, gpus=["intel"], run={"devices": ["render", "kfd"]})))
      and any("can't be reached" in e for e in a.validate_runtime("server", dict(runtime, gpus=["amd"], run={"devices": []}))))
check("GPU peak exceeding capacity does not fit", not a.fits(dict(variant, peak_gpu_gib=49), profile, gpu)[0])
check("RAM fit preserves desktop reserve", not a.fits(dict(variant, peak_ram_gib=57), profile, gpu)[0])
near_8gb_gpu = {"vendor": "nvidia", "family": "nvidia-rtx5070-laptop", "memory_gib": 7.96, "max_memory_gib": 7.96, "unified": False}
check("a memory shortfall never rounds up to what the model needs",
      a.fits({"peak_ram_gib": 4, "peak_gpu_gib": 8}, profile, near_8gb_gpu) == (False, "needs 8 GiB GPU-addressable memory, this GPU has 7.9")
      and "this machine has 15.9;" in a.fits({"peak_ram_gib": 8, "peak_gpu_gib": 4}, dict(profile, ram_gib=15.96), gpu)[1]
      and "7.9 GiB" in str(a.gpu_short_error({"peak_ram_gib": 4, "peak_gpu_gib": 8}, near_8gb_gpu)))
with patch.object(a, "free_memory", return_value=(20.0, 7.96)), patch.object(a, "top_memory_users", return_value="app (1 GiB)"), patch.object(a.time, "sleep"):
  raises("a start's GPU shortfall never rounds up either",
         lambda: a.check_headroom({"peak_ram_gib": 4, "peak_gpu_gib": 8}, dict(gpu, memory_gib=8.0)), "and 7.9 GiB GPU are free.")
with patch.object(a, "free_memory", return_value=(1, 1)), patch.object(a, "top_memory_users", return_value="browser (12 GiB), editor (4 GiB)"), patch.object(a.time, "sleep"):
  raises("headroom failure lists largest memory users", lambda: a.check_headroom(variant, gpu), "browser (12 GiB), editor (4 GiB)")

# make_room stops only the running models holding enough memory in the short pool.
nv_gpu = {"vendor": "nvidia", "family": "nvidia-rtx5090-laptop", "memory_gib": 24, "unified": False, "nvidia_uuid": "GPU-1"}
nv_profile = {"gpus": [nv_gpu], "ram_gib": 128}
h3_var = {"peak_ram_gib": 8, "peak_gpu_gib": 21.8}
props_map = {
  "flux2": {"ActiveState": "active", "ControlGroup": "/flux2"},
  "z": {"ActiveState": "active", "ControlGroup": "/z"},
  "ace": {"ActiveState": "active", "ControlGroup": "/ace"},
  "h3": {"ActiveState": "inactive", "ControlGroup": ""},
}
vram_map = {"/flux2": int(8.1 * 2**30), "/z": int(10.7 * 2**30), "/ace": 0}
seen_devices = []
def fake_vram(cg, device=None):
  seen_devices.append(device)
  return vram_map[cg] if device in (None, "GPU-1") else 0
with (patch.object(a, "free_memory", return_value=(108.0, 4.7)),
      patch.object(a, "known_models", return_value=list(props_map)),
      patch.object(a, "unit_props", side_effect=lambda rid, *_: props_map[rid]),
      patch.object(a, "load_model", return_value={"variant": {"peak_gpu_gib": 10}}),
      patch.object(a, "held_vram_bytes", side_effect=fake_vram),
      patch.object(a, "stop_unit") as stop,
      patch.object(a, "evict_idle_weights") as evict):
  check("make_room on discrete NVIDIA stops only VRAM holders on the selected GPU (skipping idle 0 GiB model)",
        a.make_room(h3_var, nv_gpu, nv_profile, keep="h3")
        and [c.args[0] for c in stop.call_args_list] == ["z", "flux2"]
        and seen_devices == ["GPU-1", "GPU-1", "GPU-1"]
        and evict.called)
with (patch.object(a, "free_memory", return_value=(108.0, 14.0)),
      patch.object(a, "known_models", return_value=list(props_map)),
      patch.object(a, "unit_props", side_effect=lambda rid, *_: props_map[rid]),
      patch.object(a, "load_model", return_value={"variant": {"peak_gpu_gib": 10}}),
      patch.object(a, "held_vram_bytes", side_effect=fake_vram),
      patch.object(a, "stop_unit") as stop,
      patch.object(a, "evict_idle_weights")):
  check("make_room picks the smallest single holder that frees enough VRAM",
        a.make_room(h3_var, nv_gpu, nv_profile, keep="h3")
        and [c.args[0] for c in stop.call_args_list] == ["flux2"])
with (patch.object(a, "free_memory", return_value=(108.0, 1.0)),
      patch.object(a, "known_models", return_value=list(props_map)),
      patch.object(a, "unit_props", side_effect=lambda rid, *_: props_map[rid]),
      patch.object(a, "load_model", return_value={"variant": {"peak_gpu_gib": 10}}),
      patch.object(a, "held_vram_bytes", side_effect=fake_vram),
      patch.object(a, "stop_unit") as stop):
  check("make_room stops nothing when even stopping every model wouldn't free enough",
        not a.make_room(h3_var, nv_gpu, nv_profile, keep="h3") and not stop.called)
# On a discrete AMD or Intel card, the VRAM each model holds comes from fdinfo by the card's PCI
# address: a model on another card holds none of it and keeps running.
card_props = dict(props_map, other={"ActiveState": "active", "ControlGroup": "/other"})
card_vram = {("/flux2", "0000:03:00.0"): int(8.1 * 2**30), ("/z", "0000:03:00.0"): int(10.7 * 2**30), ("/other", "0000:0b:00.0"): 12 * 2**30}
seen_pdevs = []
def fake_card_vram(cg, pdev):
  seen_pdevs.append(pdev)
  return card_vram.get((cg, pdev), 0)
for vendor, need, free_vram, expected in (("amd", 15, 2.0, ["z", "flux2"]), ("intel", 11.5, 3.0, ["z"])):
  card_gpu = {"vendor": vendor, "family": f"{vendor}-card", "memory_gib": 15.92, "max_memory_gib": 15.92, "vram_class": 16,
              "unified": False, "pdev": "0000:03:00.0", "render_node": "/dev/dri/renderD129", "sysfs": ""}
  seen_pdevs.clear()
  with (patch.object(a, "free_memory", return_value=(40.0, free_vram)),
        patch.object(a, "known_models", return_value=list(card_props)),
        patch.object(a, "unit_props", side_effect=lambda rid, *_: card_props[rid]),
        patch.object(a, "load_model", return_value={"variant": {"peak_gpu_gib": 10}}),
        patch.object(a, "drm_held_vram_bytes", side_effect=fake_card_vram),
        patch.object(a, "held_vram_bytes", side_effect=AssertionError("not an NVIDIA card")),
        patch.object(a, "stop_unit") as stop,
        patch.object(a, "evict_idle_weights")):
    check(f"make_room on a discrete {vendor.upper() if vendor == 'amd' else 'Intel'} card stops only the models holding its VRAM, leaving one on another card",
          a.make_room({"peak_ram_gib": 4, "peak_gpu_gib": need}, card_gpu, {"gpus": [card_gpu], "ram_gib": 64}, keep="h3")
          and [c.args[0] for c in stop.call_args_list] == expected
          and set(seen_pdevs) == {"0000:03:00.0"}, str([c.args[0] for c in stop.call_args_list]))
with (patch.object(a, "free_memory", return_value=(4.0, 24.0)),
      patch.object(a, "known_models", return_value=["nv_model"]),
      patch.object(a, "unit_props", return_value={"ActiveState": "active", "ControlGroup": "/nv"}),
      patch.object(a, "load_model", return_value={"variant": {"peak_gpu_gib": 20}}),
      patch.object(a, "held_bytes", return_value=21 * 2**30),
      patch.object(a, "held_vram_bytes", return_value=20 * 2**30),
      patch.object(a, "stop_unit") as stop):
  check("make_room does not count discrete NVIDIA VRAM toward a CPU model's RAM gap",
        not a.make_room({"peak_ram_gib": 10, "peak_gpu_gib": 0}, {"vendor": "cpu", "memory_gib": 0, "unified": True}, nv_profile, keep="cpu")
        and not stop.called)
with (patch.object(a, "free_memory", return_value=(10.0, 10.0)),
      patch.object(a, "known_models", return_value=["qwen", "z"]),
      patch.object(a, "unit_props", side_effect=lambda rid, *_: {"ActiveState": "active", "ControlGroup": f"/{rid}"} if rid == "qwen" else {"ActiveState": "inactive", "ControlGroup": ""}),
      patch.object(a, "load_model", return_value={"variant": {"peak_gpu_gib": 40}}),
      patch.object(a, "held_bytes", return_value=40 * 2**30),
      patch.object(a, "stop_unit") as stop,
      patch.object(a, "evict_idle_weights")):
  check("make_room stops unified-memory holders when RAM/GPU pool is short",
        a.make_room({"peak_ram_gib": 14, "peak_gpu_gib": 14}, gpu, profile, keep="z")
        and [c.args[0] for c in stop.call_args_list] == ["qwen"])
with (patch.object(a, "free_memory", return_value=(4.0, 4.0)),
      patch.object(a, "known_models", return_value=["small", "both"]),
      patch.object(a, "unit_props", side_effect=lambda rid, *_: {"ActiveState": "active", "ControlGroup": f"/{rid}"}),
      patch.object(a, "load_model", return_value={"variant": {"peak_gpu_gib": 5}}),
      patch.object(a, "held_vram_bytes", side_effect=lambda cg, device=None: (4 if cg == "/small" else 5) * 2**30),
      patch.object(a, "held_bytes", side_effect=lambda cg: (5 if cg == "/small" else 10) * 2**30),
      patch.object(a, "stop_unit") as stop,
      patch.object(a, "evict_idle_weights")):
  check("make_room prefers a single model covering both RAM and VRAM gaps",
        a.make_room({"peak_ram_gib": 8, "peak_gpu_gib": 8}, nv_gpu, nv_profile, keep="target")
        and [c.args[0] for c in stop.call_args_list] == ["both"])
pair_gpu = dict(gpu, nodes=2, peer="spark-2", memory_gib=120)
with (patch.object(a, "pair_limits"),
      patch.object(a, "pair_python", return_value={"ram_available": 20 * 2**30}),
      patch.object(a, "free_memory", return_value=(20.0, 20.0)),
      patch.object(a, "known_models", return_value=["old_pair"]),
      patch.object(a, "unit_props", return_value={"ActiveState": "active", "ControlGroup": "/old_pair"}),
      patch.object(a, "load_model", return_value={"pair": {"nodes": 2, "peer": "spark-2"}, "variant": {"peak_gpu_gib": 80}}),
      patch.object(a, "held_bytes", return_value=80 * 2**30),
      patch.object(a, "stop_unit") as stop,
      patch.object(a, "evict_idle_weights")):
  check("make_room stops a running paired model on the same peer when switching to another paired model",
        a.make_room({"peak_ram_gib": 80, "peak_gpu_gib": 80}, pair_gpu, {"gpus": [pair_gpu], "ram_gib": 128}, keep="new_pair")
        and [c.args[0] for c in stop.call_args_list] == ["old_pair"])
with (patch.object(a, "pair_limits"),
      patch.object(a, "pair_python", return_value={"ram_available": 20 * 2**30}),
      patch.object(a, "free_memory", return_value=(100.0, 100.0)),
      patch.object(a, "known_models", return_value=["other_pair"]),
      patch.object(a, "unit_props", return_value={"ActiveState": "active", "ControlGroup": "/other_pair"}),
      patch.object(a, "load_model", return_value={"pair": {"nodes": 2, "peer": "spark-old"}, "variant": {"peak_gpu_gib": 80}}),
      patch.object(a, "held_bytes", return_value=80 * 2**30),
      patch.object(a, "stop_unit") as stop):
  check("make_room does not stop a paired model linked to a different peer to satisfy the new peer's gap",
        not a.make_room({"peak_ram_gib": 80, "peak_gpu_gib": 80}, pair_gpu, {"gpus": [pair_gpu], "ram_gib": 128}, keep="new_pair")
        and not stop.called)
with patch.object(a.subprocess, "run", side_effect=lambda argv, **_: SimpleNamespace(returncode=0, stdout="123, 2048\n" if "-i" in argv and argv[argv.index("-i") + 1] == "GPU-1" else "123, 9999\n")):
  check("_nvidia_compute_vram_bytes passes -i device to isolate per-GPU VRAM",
        a._nvidia_compute_vram_bytes(["123"], device="GPU-1") == 2 * 2**30
        and a._nvidia_compute_vram_bytes(["123"], device="GPU-2") == int(9999 * 2**20))
amd_dgpu = {"vendor": "amd", "family": "amd-gfx1200", "render_node": "/dev/dri/renderD129", "unified": False, "memory_gib": 16.0, "pdev": "0000:03:00.0"}
amd_dgpu_profile = {"gpus": [amd_dgpu], "ram_gib": 32}
with (patch.object(a, "free_memory", return_value=(24.0, 4.0)),
      patch.object(a, "known_models", return_value=["on_card", "on_other_card"]),
      patch.object(a, "unit_props", side_effect=lambda rid, *_: {"ActiveState": "active", "ControlGroup": f"/{rid}"}),
      patch.object(a, "load_model", return_value={"variant": {"peak_gpu_gib": 10}}),
      patch.object(a, "drm_held_vram_bytes", side_effect=lambda cg, pdev: (10 * 2**30) if (cg == "/on_card" and pdev == amd_dgpu["pdev"]) else 0),
      patch.object(a, "held_bytes", return_value=0),
      patch.object(a, "stop_unit") as stop,
      patch.object(a, "evict_idle_weights")):
  check("make_room stops discrete AMD VRAM holders on that card and leaves other cards alone",
        a.make_room({"peak_ram_gib": 4, "peak_gpu_gib": 10}, amd_dgpu, amd_dgpu_profile, keep="target")
        and [c.args[0] for c in stop.call_args_list] == ["on_card"])

# A 64 GB Strix Halo whose desktop holds 13 GiB: fit kept its reserve, so start needs only the peak.
long_ctx = {"ctx": 262144, "peak_ram_gib": 42, "peak_gpu_gib": 40}
with patch.object(a, "free_memory", return_value=(48.6, 54)), patch.object(a, "choose_gpu", return_value=dict(gpu, memory_gib=54)), patch.object(a, "reclaim_page_cache"):
  check("start counts the desktop's reserve once", a.check_headroom(long_ctx, dict(gpu, memory_gib=54)) == (48.6, 54)
        and a.start_fit({"variant": long_ctx}, profile) == (True, ""))
# Its 48.6 GiB free is 20 not cached and 28.6 of cache: a 42 GiB start reclaims the 22 short and
# a margin, file pages only, and a 16 GiB one leaves the cache alone.
uid = os.getuid()
with patch.object(a, "meminfo", return_value={"MemFree": 16 * 2**30, "GPUReclaim": 4 * 2**30}), patch("builtins.open", mock_open()) as opened:
  a.reclaim_page_cache(16)
  untouched = not opened.called
  a.reclaim_page_cache(42)
  check("a start reclaims only the file cache it is short of, from the user's own cgroup",
        untouched and opened.call_args.args == (f"/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service/memory.reclaim", "w")
        and opened().write.call_args.args == (f"{24 * 2**30} swappiness=0",))
with patch.object(a, "meminfo", return_value={"MemFree": 16 * 2**30}), patch("builtins.open", side_effect=OSError(22, "Invalid argument")):
  check("a kernel that refuses the reclaim leaves the start as it was", a.reclaim_page_cache(42) is None)

# A 64 GB Strix Halo on a stock kernel: the GPU maps half of RAM until use raises the cap.
halo = {"vendor": "amd", "family": "amd-strix-halo", "memory_gib": 31.6, "unified": True}
with patch.object(a, "platform_name", return_value="x86"), patch.object(a, "amd_gpus", return_value=[dict(halo)]), patch.object(a, "intel_gpus", return_value=[]), patch.object(a, "apple_gpus", return_value=[]), patch.object(a, "nvidia_gpus", return_value=[]), patch.object(a, "meminfo", return_value={"MemTotal": 62 * 2**30}):
  halo = a.machine_profile()["gpus"][0]
needs_more = dict(variant, peak_gpu_gib=38, peak_ram_gib=38)
check("a unified AMD GPU fits by the cap use can raise it to", halo["max_memory_gib"] == 54 and a.fits(needs_more, profile, halo)[0])
# A 64 GB Arc B390 on a stock kernel: the page limit holds it to half of RAM, Mesa to three quarters.
arc_b390 = {"vendor": "intel", "family": "intel-arc-b390", "memory_gib": 31.15, "unified": True}
with patch.object(a, "platform_name", return_value="x86"), patch.object(a, "amd_gpus", return_value=[]), patch.object(a, "intel_gpus", return_value=[dict(arc_b390)]), patch.object(a, "apple_gpus", return_value=[]), patch.object(a, "nvidia_gpus", return_value=[]), patch.object(a, "meminfo", return_value={"MemTotal": 62.3 * 2**30}):
  arc_b390 = a.machine_profile()["gpus"][0]
check("an Intel GPU fits by the three quarters Mesa lets it address once use raises the cap", abs(arc_b390["max_memory_gib"] - 46.7) < 0.1 and a.fits(needs_more, profile, arc_b390)[0]
      and not a.fits(dict(needs_more, peak_gpu_gib=48), profile, arc_b390)[0])
check("a GPU with VRAM of its own fits only by what it has", not a.fits(needs_more, profile, dict(halo, max_memory_gib=a.gpu_memory_ceiling_gib(dict(halo, unified=False), 62)))[0])
# Unified AMD APUs with large BIOS UMA carve-outs: vram_gib is carved out before Linux MemTotal,
# so ceiling is vram_gib + (ram_gib - RESERVE_GIB) without double-counting VRAM + GTT.
gorgon_stock = {"vendor": "amd", "family": "amd-strix-halo", "vram_gib": 4.0, "gtt_gib": 92.28, "memory_gib": 96.28, "unified": True}
gorgon_raised = {"vendor": "amd", "family": "amd-strix-halo", "vram_gib": 4.0, "gtt_gib": 176.57, "memory_gib": 180.57, "unified": True}
uma64_stock = {"vendor": "amd", "family": "amd-strix-halo", "vram_gib": 64.0, "gtt_gib": 31.0, "memory_gib": 95.0, "unified": True}
uma64_full = {"vendor": "amd", "family": "amd-strix-halo", "vram_gib": 64.0, "gtt_gib": 64.0, "memory_gib": 128.0, "unified": True}
uma96_stock = {"vendor": "amd", "family": "amd-strix-halo", "vram_gib": 96.0, "gtt_gib": 15.0, "memory_gib": 111.0, "unified": True}
dgpu_amd = {"vendor": "amd", "family": "amd-gfx1100", "vram_gib": 24.0, "gtt_gib": 32.0, "memory_gib": 24.0, "unified": False}
page = os.sysconf("SC_PAGE_SIZE")
check("gpu_memory_ceiling_gib accounts for BIOS UMA carve-out without double-counting VRAM and GTT",
      a.gpu_memory_ceiling_gib(gorgon_stock, 184.57) == 180.57
      and a.gpu_memory_ceiling_gib(gorgon_raised, 184.57) == 180.57
      and a.gpu_memory_ceiling_gib(uma64_stock, 62.0) == 118.0
      and a.gpu_memory_ceiling_gib(uma64_full, 64.0) == 128.0
      and a.gpu_memory_ceiling_gib(uma96_stock, 30.0) == 118.0
      and a.gpu_pages_limit(30 * 2**30) == 22 * 2**30 // page
      and a.gpu_memory_ceiling_gib(dgpu_amd, 128.0) == 24.0
      and a.gpu_pages_limit(6 * 2**30) == 0)

# machine_profile ram_class includes BIOS-carved UMA VRAM for unified AMD APUs only.
for label, mem_gib, gpu_fixture, want_class, want_max in (
    ("128 GB APU with 64 GiB UMA classifies as 128 GB", 62.0, uma64_stock, 128, 118.0),
    ("128 GB APU with 96 GiB UMA classifies as 128 GB", 30.0, uma96_stock, 128, 118.0),
    ("192 GB Gorgon Halo with 4 GiB UMA classifies as 192 GB", 184.57, gorgon_raised, 192, 180.57),
    ("64 GB host with discrete AMD 24 GiB card keeps 64 GB ram_class and 24 GiB max_memory_gib", 62.0, dgpu_amd, 64, 24.0),
):
  with patch.object(a, "platform_name", return_value="x86"), \
       patch.object(a, "amd_gpus", return_value=[dict(gpu_fixture)]), \
       patch.object(a, "intel_gpus", return_value=[]), \
       patch.object(a, "apple_gpus", return_value=[]), \
       patch.object(a, "nvidia_gpus", return_value=[]), \
       patch.object(a, "meminfo", return_value={"MemTotal": int(round(mem_gib * 2**30))}):
    mp = a.machine_profile()
  check(label, mp["ram_class"] == want_class and mp["gpus"][0]["max_memory_gib"] == want_max, str(mp))

# High-UMA 96 GiB APU (MemTotal=30 GiB): fits() checks both total unified memory and host RAM reserve.
uma96_sysfs = Path(os.environ["HOME"]) / "amd-uma96-sysfs"
uma96_sysfs.mkdir()
(uma96_sysfs / "mem_info_vram_total").write_text(f"{96 * 2**30}\n")
(uma96_sysfs / "mem_info_vram_used").write_text(f"{1 * 2**30}\n")
(uma96_sysfs / "mem_info_gtt_used").write_text("0\n")
uma96_raised = {"vendor": "amd", "family": "amd-strix-halo", "vram_gib": 96.0, "gtt_gib": 22.0, "memory_gib": 118.0, "max_memory_gib": 118.0, "unified": True, "sysfs": str(uma96_sysfs)}
uma96_profile = {"platform": "x86", "ram_gib": 30.0, "ram_class": 128, "gpus": [uma96_raised]}
big_unified_v = {"ctx": 65536, "peak_ram_gib": 100, "peak_gpu_gib": 92}
check("96 GiB UMA APU fits models within unified memory and host RAM reserve",
      a.fits(big_unified_v, uma96_profile, uma96_raised)[0]
      and a.fits({"peak_ram_gib": 115, "peak_gpu_gib": 115}, uma96_profile, uma96_raised)[0]
      and not a.fits({"peak_ram_gib": 119, "peak_gpu_gib": 115}, uma96_profile, uma96_raised)[0]
      and not a.fits({"peak_ram_gib": 40, "peak_gpu_gib": 15}, uma96_profile, uma96_raised)[0]
      and not a.fits({"peak_ram_gib": 25, "peak_gpu_gib": 0}, uma96_profile, uma96_raised)[0])

# free_memory(), start_fit(), check_headroom() and reclaim_page_cache() on 96 GiB UMA and discrete AMD GPUs.
with patch.object(a, "meminfo", return_value={"MemTotal": 30 * 2**30, "MemAvailable": 22 * 2**30, "MemFree": 10 * 2**30}):
  check("free_memory includes free BIOS UMA VRAM on unified AMD APU without double-counting",
        a.free_memory(uma96_raised) == (117.0, 117.0), str(a.free_memory(uma96_raised)))
  check("start_fit admits a 100 GiB model on 96 GiB UMA APU when UMA VRAM + host RAM suffice",
        a.start_fit({"variant": big_unified_v}, uma96_profile) == (True, ""))
  with patch.object(a, "reclaim_page_cache") as reclaim_mock:
    check("check_headroom admits the 100 GiB model and reclaims only the 8 GiB Linux host RAM need",
          a.check_headroom(big_unified_v, uma96_raised) == (117.0, 117.0) and reclaim_mock.call_args.args == (8.0,))
  with patch("builtins.open", mock_open()) as opened:
    a.reclaim_page_cache(0)
    check("reclaim_page_cache skips reclamation when host RAM need is 0", not opened.called)
# Host RAM shortage (only 6 GiB MemAvailable, model needs 8 GiB host RAM outside UMA VRAM) is rejected.
with patch.object(a, "meminfo", return_value={"MemTotal": 30 * 2**30, "MemAvailable": 6 * 2**30, "MemFree": 2 * 2**30}), \
     patch.object(a.time, "sleep"), patch.object(a, "top_memory_users", return_value="browser (16 GiB)"):
  check("start_fit rejects a model whose host RAM exceeds free host RAM even when UMA VRAM is free",
        a.start_fit({"variant": big_unified_v}, uma96_profile) == (False, "Needs 8 GiB host RAM (only 6.0 GiB free)"))
  raises("check_headroom reports host RAM shortage outside UMA VRAM",
         lambda: a.check_headroom(big_unified_v, uma96_raised), "host RAM outside UMA VRAM")
  with patch.object(a, "known_models", return_value=["other"]), \
       patch.object(a, "unit_props", return_value={"ActiveState": "active", "ControlGroup": "/other"}), \
       patch.object(a, "load_model", return_value={"variant": {"peak_gpu_gib": 0}}), \
       patch.object(a, "held_bytes", return_value=4 * 2**30), \
       patch.object(a, "stop_unit") as stop, \
       patch.object(a, "evict_idle_weights"):
    check("make_room stops a host-RAM holder when UMA VRAM is free but host RAM is short",
          a.make_room(big_unified_v, uma96_raised, uma96_profile, keep="big")
          and [c.args[0] for c in stop.call_args_list] == ["other"])
# Model A running in UMA VRAM (68 GiB used) + 2 GiB host RAM -> 27 GiB UMA free, 20 GiB host free -> 47 GiB available, 49 GiB GPU free.
(uma96_sysfs / "mem_info_vram_used").write_text(f"{69 * 2**30}\n")
with patch.object(a, "meminfo", return_value={"MemTotal": 30 * 2**30, "MemAvailable": 20 * 2**30, "MemFree": 10 * 2**30}):
  check("free_memory tracks remaining UMA VRAM and GTT without double-counting when a model is running",
        a.free_memory(uma96_raised) == (47.0, 49.0), str(a.free_memory(uma96_raised)))
  check("start_fit admits a second model spilling into GTT when host RAM covers spillover, and rejects one that doesn't",
        a.start_fit({"variant": {"peak_ram_gib": 42, "peak_gpu_gib": 40}}, uma96_profile) == (True, "")
        and a.start_fit({"variant": {"peak_ram_gib": 48, "peak_gpu_gib": 46}}, uma96_profile) == (False, "Needs 48 GiB memory (only 47.0 GiB free)"))
# GTT spillover on 64 GiB UMA (VRAM full, 29 GiB GTT used, 17 GiB MemAvailable) does not double-count gtt_used.
uma64_sysfs = Path(os.environ["HOME"]) / "amd-uma64-sysfs"
uma64_sysfs.mkdir()
(uma64_sysfs / "mem_info_vram_total").write_text(f"{64 * 2**30}\n")
(uma64_sysfs / "mem_info_vram_used").write_text(f"{64 * 2**30}\n")
(uma64_sysfs / "mem_info_gtt_used").write_text(f"{29 * 2**30}\n")
uma64_active = {"vendor": "amd", "family": "amd-strix-halo", "vram_gib": 64.0, "gtt_gib": 54.0, "memory_gib": 118.0, "unified": True, "sysfs": str(uma64_sysfs)}
with patch.object(a, "meminfo", return_value={"MemAvailable": 17 * 2**30}):
  check("free_memory does not double-count GTT usage when UMA VRAM is full",
        a.free_memory(uma64_active) == (17.0, 25.0), str(a.free_memory(uma64_active)))
# Discrete AMD GPU free_memory counts only VRAM used, ignoring GTT used, and never adds VRAM to available RAM.
dgpu_sysfs = Path(os.environ["HOME"]) / "amd-dgpu-sysfs"
dgpu_sysfs.mkdir()
(dgpu_sysfs / "mem_info_vram_total").write_text(f"{24 * 2**30}\n")
(dgpu_sysfs / "mem_info_vram_used").write_text(f"{4 * 2**30}\n")
(dgpu_sysfs / "mem_info_gtt_used").write_text(f"{10 * 2**30}\n")
with patch.object(a, "meminfo", return_value={"MemAvailable": 40 * 2**30}):
  check("free_memory on a discrete AMD GPU counts only mem_info_vram_used and ignores mem_info_gtt_used",
        a.free_memory(dict(dgpu_amd, sysfs=str(dgpu_sysfs))) == (40.0, 20.0),
        str(a.free_memory(dict(dgpu_amd, sysfs=str(dgpu_sysfs)))))
# raise_gpu_memory reports total GPU-addressable limit (UMA + TTM GTT) on large-UMA APUs.
with patch.object(a, "meminfo", return_value={"MemTotal": 62 * 2**30}), \
     patch.object(a, "_read", return_value=str(54 * 2**30 // page)):
  raises("raise_gpu_memory message on large-UMA APU reports total GPU-addressable limit (UMA + GTT)",
         lambda: a.raise_gpu_memory({"peak_gpu_gib": 100, "peak_ram_gib": 100}, dict(uma64_stock, max_memory_gib=118.0)),
         "map 118.0 GiB, but it addresses 95.0")

with patch.object(a, "pending_pages_limit", return_value=54 * 2**30 // page), patch.object(a, "_read", return_value=str(31 * 2**30 // page)), patch.object(a, "choose_gpu", return_value=halo):
  raises("a model past the current cap waits for the reboot that raises it", lambda: a.check_headroom(needs_more, halo), "until a reboot")
  check("the panel is told to reboot, not that memory is short", a.start_fit({"variant": needs_more}, profile) == (False, a.REBOOT_FOR_GPU_MEMORY))
  check("a pending ttm.pages_limit never applies to a discrete GPU", not a.gpu_memory_pending(needs_more, dgpu_amd))
with patch.object(a, "pending_pages_limit", return_value=0), patch.object(a, "_read", return_value=str(31 * 2**30 // page)), patch.object(a, "choose_gpu", return_value=halo):
  raises("with no raise waiting, use is named instead of a reboot", lambda: a.check_headroom(needs_more, halo), "use raises its memory limit")
  check("and the panel isn't told a reboot would help", a.start_fit({"variant": needs_more}, profile) == (False, a.GPU_TOO_SMALL))

# How long a clip a video model makes: MiniMax H3's own line, 38 GiB at 56 frames and 0.155 a frame more.
h3 = {"fps": 24, "max_seconds": 15, "reference_frames": 56, "gib_per_frame": 0.155}
check("a 64 GB Strix Halo's 54 GiB makes up to 6 s, not 10", a.clip_seconds(h3, 38, 54) == 6)
check("a GPU with room for all of it makes the model's longest", a.clip_seconds(h3, 38, 280) == 15)
check("a GPU without room for a second makes none", a.clip_seconds(h3, 38, 30) == 0)
check("a recipe's download size is checked", all(any(".download_gib" in e for e in a.validate_recipe("v", {"kind": "image", "runtime": "x", "download_gib": size}, {}))
                                                  for size in (0, float("nan"), float("inf"))))
check("a recipe's clip table is checked", any(".video.gib_per_frame" in e for e in a.validate_recipe("v", {"kind": "video", "runtime": "x", "video": dict(h3, gib_per_frame=0)}, {}))
      and any(".video:" in e for e in a.validate_recipe("t", {"runtime": "x", "video": h3}, {})))
catalog_h3 = SimpleNamespace(recipes={"h3": {"kind": "video", "video": h3}})
record = {"models": {"h3": {"kind": "video", "unit": "active"}, "klein": {"kind": "image", "unit": "active"}}}
manifests = {"h3": {"variant": {"peak_gpu_gib": 38, "peak_ram_gib": 38}}, "klein": {"variant": {"peak_gpu_gib": 12, "peak_ram_gib": 12}}}
with patch.object(a, "load_model", side_effect=manifests.get), patch.object(a, "choose_gpu", return_value=dict(gpu, memory_gib=54)):
  a.add_clip_lengths(record, catalog_h3, profile)
check("another running model's peak comes off the clip's room", record["models"]["h3"]["max_seconds"] == 3 and "max_seconds" not in record["models"]["klein"])
record = {"models": {"h3": {"kind": "video", "unit": "active"}, "klein": {"kind": "image", "unit": "deactivating"}}}
with patch.object(a, "load_model", side_effect=manifests.get), patch.object(a, "choose_gpu", return_value=dict(gpu, memory_gib=54)):
  a.add_clip_lengths(record, catalog_h3, profile)
check("a model still stopping keeps its memory", record["models"]["h3"]["max_seconds"] == 3)
record = {"models": {"h3": {"kind": "video", "unit": "active"}, "klein": {"kind": "image", "unit": "active"}}}
cards = {"amd-a": dict(gpu, family="amd-a", memory_gib=54), "amd-b": dict(gpu, family="amd-b", memory_gib=24)}
split = {"h3": {"gpu": "amd-a", "variant": {"peak_gpu_gib": 38, "peak_ram_gib": 38}}, "klein": {"gpu": "amd-b", "variant": {"peak_gpu_gib": 12, "peak_ram_gib": 12}}}
with patch.object(a, "load_model", side_effect=split.get), patch.object(a, "choose_gpu", side_effect=lambda profile, family=None: cards[family]):
  a.add_clip_lengths(record, catalog_h3, profile)
check("a model on another GPU leaves the clip's room alone", record["models"]["h3"]["max_seconds"] == 6)
record = {"models": {"h3": {"kind": "video", "unit": "active"}, "big": {"kind": "text", "unit": "active"}}}
spark = {"nvidia-gb10": dict(gpu, family="nvidia-gb10", memory_gib=120), "nvidia-gb10-pair": dict(gpu, family="nvidia-gb10-pair", nodes=2, memory_gib=120)}
paired = {"h3": {"gpu": "nvidia-gb10", "variant": {"peak_gpu_gib": 46, "peak_ram_gib": 46}}, "big": {"gpu": "nvidia-gb10-pair", "variant": {"peak_gpu_gib": 70, "peak_ram_gib": 70}}}
with patch.object(a, "load_model", side_effect=paired.get), patch.object(a, "choose_gpu", side_effect=lambda profile, family=None: spark[family]):
  a.add_clip_lengths(record, catalog_h3, profile)
check("a paired model on linked Sparks shares the clip's GPU", record["models"]["h3"]["max_seconds"] == 3)
record = {"models": {"h3": {"kind": "video", "unit": "active"}, "klein": {"kind": "image", "unit": "installing"}}}
with patch.object(a, "load_model", side_effect={"h3": manifests["h3"]}.get), patch.object(a, "choose_gpu", return_value=dict(gpu, memory_gib=54)):
  a.add_clip_lengths(record, catalog_h3, profile, pending={"klein": manifests["klein"]})
check("a model being set up holds its memory before its setup is saved", record["models"]["h3"]["max_seconds"] == 3)
record = {"models": {"h3": {"kind": "video", "unit": "active"}, "qwen": {"kind": "text", "unit": "active"}}}
unified = {"h3": {"variant": {"peak_gpu_gib": 46, "peak_ram_gib": 46}}, "qwen": {"variant": {"peak_gpu_gib": 30, "peak_ram_gib": 40}}}
with patch.object(a, "load_model", side_effect=unified.get), patch.object(a, "choose_gpu", return_value=dict(gpu, family="nvidia-gb10", unified=True, memory_gib=120)):
  a.add_clip_lengths(record, catalog_h3, dict(profile, ram_gib=120))
check("a GPU sharing RAM leaves room for the desktop and the other models' RAM", record["models"]["h3"]["max_seconds"] == 9)
record = {"models": {"h3": {"kind": "video", "unit": "active"}, "qwen": {"kind": "text", "unit": "active"}}}
gorgon_models = {"h3": {"variant": {"peak_gpu_gib": 38, "peak_ram_gib": 38}}, "qwen": {"variant": {"peak_gpu_gib": 100, "peak_ram_gib": 120}}}
with patch.object(a, "load_model", side_effect=gorgon_models.get), patch.object(a, "choose_gpu", return_value=dict(gpu, **gorgon_raised)):
  a.add_clip_lengths(record, catalog_h3, dict(profile, ram_gib=184.57))
check("unified Gorgon Halo (4 GiB UMA) applies unified RAM reserve for video max_seconds", record["models"]["h3"]["max_seconds"] == 8, str(record["models"]["h3"]))
record = {"models": {"h3": {"kind": "video", "unit": "active"}}}
with patch.object(a, "load_model", side_effect={"h3": manifests["h3"]}.get), patch.object(a, "choose_gpu", return_value=dict(gpu, vram_gib=64.0, gtt_gib=54.0, memory_gib=118.0, unified=True)):
  a.add_clip_lengths(record, catalog_h3, dict(profile, ram_gib=62.0))
check("high-UMA unified APU includes its BIOS UMA carve-out in video max_seconds room", record["models"]["h3"]["max_seconds"] == 15, str(record["models"]["h3"]))

# The root script against a limine-mkinitcpio that fails a kernel and still exits 0, as it does.
fake = Path(os.environ["HOME"]) / "fake-limine"
fake.mkdir()
(fake / "limine-mkinitcpio").write_text("#!/bin/bash\necho 'mkinitcpio failed for kernel linux'\n")
(fake / "limine-mkinitcpio").chmod(0o755)
drop_in = fake / "limine-entry-tool.d" / "amd-gpu-memory.conf"
run_script = lambda: subprocess.run(["bash", "-c", a.GPU_MEMORY_SCRIPT, "test", str(drop_in), "14185506"], capture_output=True, env=dict(os.environ, PATH=f"{fake}:{os.environ['PATH']}")).returncode
check("a failed rebuild fails and leaves no drop-in to skip the retry", run_script() == 1 and not drop_in.exists())
drop_in.write_text("# Omarchy's\n")
check("a failed rebuild puts the earlier drop-in back", run_script() == 1 and drop_in.read_text() == "# Omarchy's\n")
(fake / "limine-mkinitcpio").write_text("#!/bin/bash\necho rebuilt\n")
(fake / "not-a-dir").write_text("")
unwritable = subprocess.run(["bash", "-c", a.GPU_MEMORY_SCRIPT, "test", str(fake / "not-a-dir" / "amd-gpu-memory.conf"), "14185506"], capture_output=True, env=dict(os.environ, PATH=f"{fake}:{os.environ['PATH']}"))
check("a drop-in that can't be written fails before the rebuild", unwritable.returncode == 1 and b"rebuilt" not in unwritable.stdout + unwritable.stderr)
check("a rebuild that succeeds keeps the raised cap", run_script() == 0 and drop_in.read_text() == 'KERNEL_CMDLINE[default]+=" ttm.pages_limit=14185506"\n')

payload = b'{"ok":true}'
oid = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
tree = [{"type": "file", "path": "model.gguf", "size": 2, "lfs": {"oid": "c" * 64, "size": 3}},
        {"type": "file", "path": "tokenizer/x.json", "size": len(payload), "oid": oid}]
with patch.object(a, "hf_tree", return_value=tree):
  changed = copy.deepcopy(recipe)
  changed["artifacts"][0]["dest"] = "UD"
  files, roles = a.build_artifacts(changed)
  check("LFS expansion uses published SHA256 and LFS size", files[0].get("sha256") == "c" * 64 and files[0]["size"] == 3)
  check("small files retain git blob identity", files[1].get("git_oid") == oid)
  check("dest prefixes the full repository path", files[1]["dest"] == "UD/tokenizer/x.json" and roles["model"] == "UD/model.gguf")
  changed["artifacts"][0]["model"] = "."
  check("a '.' role names the directory its artifact lands in", a.build_artifacts(changed)[1]["model"] == "UD" and not a.validate_recipe("model", changed, {"server": runtime}))
  del changed["artifacts"][0]["dest"]
  check("a '.' role needs a dest", any("needs a dest" in e for e in a.validate_recipe("model", changed, {"server": runtime})))
  changed["artifacts"][0]["files"] = ["missing*"]
  raises("unmatched artifact pattern raises", lambda: a.build_artifacts(changed), "no file matching")
  changed = copy.deepcopy(recipe)
  changed["artifacts"].append(dict(artifact, repo="other/model"))
  raises("different artifacts cannot overwrite a destination", lambda: a.build_artifacts(changed), "Two artifacts land")
path = Path(os.environ["HOME"]) / "blob"
path.write_bytes(payload)
check("git blob hash verifies intact file", a.verify_file(path, files[1]))
path.write_bytes(payload[:-1] + b"!")
check("git blob hash rejects same-size one-byte corruption", not a.verify_file(path, files[1]))
record = {"recipe": "model", "method": 'say "hello"\nnext\\line', "ctx": 4096,
          "machine": {"platform": "x86", "flags": ["a", "b"]}, "memory": {"peak": 16.5},
          "artifacts": [{"path": "one", "sha256": "a" * 64}, {"path": "two", "git_oid": oid}],
          "short": {"ttft": 1.5, "ok": True}}
check("bench-shaped TOML round-trips tables, arrays and escaped strings", tomllib.loads(bench.toml_dumps(record)) == record)
check("bench names an x86 CPU from cpuinfo", bench.cpu_name("processor\t: 0\nmodel name\t: AMD RYZEN AI MAX+ PRO 395\n", "Model name: ignored") == "AMD RYZEN AI MAX+ PRO 395")
check("bench names an ARM CPU's core types from lscpu", bench.cpu_name("processor\t: 0\nBogoMIPS\t: 2000.00\n", "Vendor ID: ARM\nModel name: Cortex-X925\nModel name: Cortex-A725\nModel name: Cortex-X925\n") == "Cortex-X925 + Cortex-A725")
check("bench reads the NVIDIA driver version", bench.nvidia_driver("NVRM version: NVIDIA UNIX Open Kernel Module for aarch64  615.78.08  Release Build  (root@host)\n") == "615.78.08"
      and bench.nvidia_driver("NVRM version: NVIDIA UNIX x86_64 Kernel Module  580.95.05  Release Build\n") == "580.95.05" and bench.nvidia_driver("") == "")

# Models run side by side, each on its own port; an agent pointed at one must
# never land on another, so ports are distinct, stable, and freed on removal.
first, second = a.port_for("model-a"), a.port_for("model-b")
check("each model gets its own loopback port", first == a.BASE_PORT and second == a.BASE_PORT + 1)
check("a model keeps its port across lookups", a.port_for("model-a") == first)
ports = a.load_ports()
ports.pop("model-a")
a.write_atomic(a.ports_path(), json.dumps(ports))
check("a removed model's port is reused before a new one", a.port_for("model-c") == first and a.port_for("model-b") == second)

# Materialized file lists cannot escape the store and must carry real hashes.
good = {"dest": "w/model.gguf", "size": 3, "sha256": "a" * 64}
for name, record, roles in (
  ("an escaping destination", {**good, "dest": "../../.bashrc"}, {}),
  ("a malformed hash", {**good, "sha256": "../x"}, {}),
  ("a role naming no file", good, {"model": "other.gguf"}),
  ("a role naming a parent directory", good, {"model": ".."}),
):
  try:
    a.validate_files([record], roles)
  except a.LocalError:
    check(f"a manifest with {name} is refused", True)
  else:
    check(f"a manifest with {name} is refused", False)

a.validate_files([good], {"model": "w"})
check("a manifest role may name the directory holding its files", True)

# A new file set never touches the one a running or previous unit mounts.
def plant(record, body):
  path = a.blob_path(record)
  os.makedirs(os.path.dirname(path), exist_ok=True)
  Path(path).write_bytes(body)
old = {"dest": "w/model.gguf", "size": 3, "sha256": hashlib.sha256(b"old").hexdigest()}
new = {"dest": "w/model.gguf", "size": 3, "sha256": hashlib.sha256(b"new").hexdigest()}
plant(old, b"old")
plant(new, b"new")
first_set = a.materialize("swap", [old], {"model": "w/model.gguf"})
second_set = a.materialize("swap", [new], {"model": "w/model.gguf"})
check("each file set gets its own directory", first_set != second_set)
check("setting up a new file set leaves the previous one intact", Path(a.fileset_dir("swap", first_set), "w/model.gguf").read_bytes() == b"old")
a.prune_filesets("swap", second_set)
a.prune_blobs({a.blob_path(old), a.blob_path(new)})
check("pruning weights keeps the ones a file set links", [os.path.exists(a.blob_path(record)) for record in (old, new)] == [False, True])

# Exercise typed unit generation, then the real Quadlet parser without starting services.
hostile = '50% $HOME "quoted space" \\tail'
changed = copy.deepcopy(recipe)
changed["server"] = {"args": ["--extra", hostile]}
rt = copy.deepcopy(runtime)
rt["inputs"]["alias"] = {"env": "MODEL_ALIAS"}
rt["health"]["probe"] = ["probe", hostile]
roles = {"model": hostile}
text = a.render_container("model", changed, rt, variant, roles, gpu, "a" * 16)
check("unit stops with graphical-session without blocking compositor teardown", "PartOf=graphical-session.target\n" in text and "After=graphical-session.target\n" not in text)
check("server args escape systemd substitutions, quotes and backslashes", '"50%% $$HOME \\"quoted space\\" \\\\tail"' in text)
check("probe escapes substitutions while retaining JSON argv", "HealthCmd=" + json.dumps(["probe", hostile]).replace("%", "%%").replace("$", "$$") in text)
# Map model through env to pass the same hostile value through Environment=.
env_rt = copy.deepcopy(rt)
env_rt["inputs"]["model"] = {"env": "MODEL_PATH"}
env_text = a.render_container("model", changed, env_rt, variant, roles, gpu, "a" * 16)
check("environment values are quoted and escaped", 'Environment="MODEL_PATH=/models/50%% $$HOME \\"quoted space\\" \\\\tail"' in env_text)
positional_rt = copy.deepcopy(runtime)
positional_rt["command"] = ["server", "serve"]
positional_rt["inputs"]["model"] = {"positional": True}
_, argv, _, _ = a.server_invocation(positional_rt, recipe, variant, {"model": "w"}, "model")
check("a positional model follows the command", not a.validate_runtime("server", positional_rt) and argv[:3] == ["server", "serve", "/models/w"] and "--model" not in argv)
for location in ("name", "args", "env", "command"):
  r, t = copy.deepcopy(changed), copy.deepcopy(env_rt)
  role_values = dict(roles)
  if location == "name":
    r["name"] = "bad\nname"
  elif location == "args":
    r["server"]["args"] = ["bad\narg"]
  elif location == "env":
    role_values["model"] = "bad\npath"
  else:
    t["command"] = ["bad\ncommand"]
  raises(f"renderer rejects newline in {location}", lambda: a.render_container("model", r, t, variant, role_values, gpu, "a" * 16), "control characters")
bad_probe = copy.deepcopy(rt)
bad_probe["health"]["probe"] = ["bad\nprobe"]
try:
  a.render_container("model", changed, bad_probe, variant, roles, gpu, "a" * 16)
except a.LocalError:
  check("renderer rejects probe newline", True)
else:
  check("renderer rejects probe newline", False)
generator = next((p for p in ("/usr/lib/systemd/user-generators/podman-user-generator", "/usr/lib/systemd/system-generators/podman-system-generator") if Path(p).exists()), None)
if generator:
  quadlets = Path(a.quadlet_dir())
  quadlets.mkdir(parents=True)
  (quadlets / "omarchy-agent-local.container").write_text(text)
  (quadlets / "omarchy-agent-local.network").write_text(a.render_network())
  env = dict(os.environ, QUADLET_UNIT_DIRS=str(quadlets))
  result = subprocess.run([generator, "--user", "--dryrun"], env=env, capture_output=True, text=True)
  check("Quadlet accepts generated units", result.returncode == 0, result.stdout + result.stderr)
  exec_line = next((line.split("=", 1)[1] for line in result.stdout.splitlines() if line.startswith("ExecStart=") and " run " in line), "")
  # systemd doubles literal percent and dollars; shlex handles its emitted quoting here.
  argv = [re.sub(r"\\x([0-9a-fA-F]{2})", lambda m: chr(int(m[1], 16)), arg)
          for arg in shlex.split(exec_line.replace("%%", "%").replace("$$", "$"))]
  def option(flag, value):
    return f"{flag}={value}" in argv or any(argv[i:i+2] == [flag, value] for i in range(len(argv)))
  check("Quadlet keeps internal network and container restrictions", option("--network", "omarchy-agent-local") and "--read-only" in argv and option("--cap-drop", "all") and option("--security-opt", "no-new-privileges"), exec_line)
  check("Quadlet publishes only the loopback endpoint", option("--publish", f"127.0.0.1:{a.port_for('model')}:8080"), exec_line)
  check("hostile server argument survives Quadlet as one argument", hostile in argv, repr(argv))
  # What the unit's stop timeout has to hold: podman rm, at podman's own stop timeout, 10s by default.
  stop_execs = [line for line in result.stdout.splitlines() if line.startswith("ExecStop=")]
  check("Quadlet carries the stop timeout to the service, which stops through podman rm at podman's own stop timeout",
        f"TimeoutStopSec={a.STOP_TIMEOUT_SECONDS}s" in result.stdout.splitlines() and len(stop_execs) == 1 and " rm " in stop_execs[0]
        and not re.search(r"\s(-t|--time)\b", stop_execs[0]) and "--stop-timeout" not in exec_line, result.stdout)
else:
  skip("Quadlet parser unavailable: Podman generator is not installed")

# Paired machines: a runtime spanning two runs on the host network only with a [pair] table,
# binds its API to loopback through flags it reserves, and leaves NCCL settings to the engine.
pair_rt = copy.deepcopy(runtime)
pair_rt.update(command=["server", "serve"], listen={"host": "--host", "port": "--port"}, reserved=["--host", "--port", "API_KEY"],
               run={"devices": ["cdi-nvidia", "infiniband"], "network": "fabric", "memlock": "unlimited"}, gpus=["nvidia-gb10-pair"],
               health={"probe": ["curl", "http://127.0.0.1:@PORT@/health"]},
               pair={"nodes": 2, "master_port": 29620, "prepare": ["prep", "@RANK@", "@WORLD@"], "worker": ["lanes", "@RANK@", "@MASTER_ADDR@"],
                     "env": {"TF_GID": "@GID_INDEX@"}, "head_env": {"TF_MASTER": "@MASTER_ADDR@"}})
check("a paired runtime fixture is accepted", not a.validate_runtime("pair", pair_rt), "\n".join(a.validate_runtime("pair", pair_rt)))
for name, mutate, fragment in (
  ("host network without a pair", lambda r: r.pop("pair"), "only for runtimes with a [pair]"),
  ("a key file", lambda r: r["inputs"].update(key={"file_arg": "--api-key-file"}), "paired runtimes do not support file_arg"),
  ("a pair on the internal network", lambda r: r["run"].pop("network"), "needs run.network"),
  ("a pair without bind flags", lambda r: r.pop("listen"), ".listen"),
  ("bind flags in the command", lambda r: r.update(command=["server", "--port", "1"]), "sets --host, --port itself"),
  ("unreserved bind flags", lambda r: r.update(reserved=["API_KEY"]), "must reserve"),
  ("NCCL settings in the runtime", lambda r: r["pair"]["env"].update(NCCL_IB_HCA="mlx5_0"), "NCCL_"),
  ("three nodes", lambda r: r["pair"].update(nodes=3), "only 2"),
  ("a served folder outside /prepared", lambda r: r["pair"].update(model="/prepared/../etc"), "under /prepared"),
  ("a state path over the models", lambda r: r["pair"].update(state="/models"), "pair.state"),
  ("the link's NCCL interface", lambda r: r["pair"]["env"].update(NCCL_SOCKET_IFNAME="eth0"), "NCCL_SOCKET_IFNAME"),
):
  changed = copy.deepcopy(pair_rt)
  mutate(changed)
  check(f"paired runtime rejects {name}", any(fragment in e for e in a.validate_runtime("pair", changed)), "\n".join(a.validate_runtime("pair", changed)))

spark = {"vendor": "nvidia", "family": "nvidia-gb10", "memory_gib": 121.9, "unified": True, "sysfs": ""}
pair_gpu = dict(spark, family="nvidia-gb10-pair", nodes=2, memory_gib=121.7, peer="10.99.0.2")
pair_profile = {"platform": "aarch64-gb10", "ram_class": 128, "ram_gib": 121.9, "gpus": [spark, pair_gpu]}
check("a pair outranks its own node", a.choose_gpu(pair_profile)["family"] == "nvidia-gb10-pair")
single = dict(recipe, hardware=[{"gpu": "nvidia-gb10", "measured": "m.toml"}], runtime="server")
paired = dict(recipe, hardware=[{"gpu": "nvidia-gb10-pair", "measured": "m.toml"}], runtime="pair",
              variant=[{"ctx": 4096, "peak_ram_gib": 104, "peak_gpu_gib": 104}])
check("a pair machine runs single-node recipes on its own GPU", a.recipe_gpu(pair_profile, single)["family"] == "nvidia-gb10" and a.recipe_gpu(pair_profile, paired)["family"] == "nvidia-gb10-pair")
nv_rt = dict(runtime, run={"devices": ["cdi-nvidia"]}, gpus=["nvidia-gb10"])
pair_catalog = SimpleNamespace(recipes={"single": single, "paired": paired}, runtimes={"server": nv_rt, "pair": pair_rt},
                               best={"class": [{"gpu": "nvidia-gb10", "ram_class": 128, "recipes": ["single"]},
                                               {"gpu": "nvidia-gb10-pair", "ram_class": 128, "recipes": ["paired"]}]})
check("best on a pair is the pair's recipe", a.resolve_best(pair_catalog, pair_profile)[0] == "paired")
check("best without the pair is the node's own", a.resolve_best(pair_catalog, dict(pair_profile, gpus=[spark]))[0] == "single")
small = dict(pair_profile, gpus=[spark, dict(pair_gpu, memory_gib=100)])
check("best falls back to the node's class when the pair recipe doesn't fit", a.resolve_best(pair_catalog, small)[0] == "single")
check("a paired runtime never runs on one node, nor a single one on the pair", not a.runtime_supports(pair_rt, spark) and not a.runtime_supports(nv_rt, pair_gpu))
pair_text = a.render_container("paired", paired, pair_rt, paired["variant"][0], {"model": "model"}, pair_gpu, "b" * 16)
pair_port = a.port_for("paired")
check("the pair unit shares the host network and publishes nothing", "Network=host" in pair_text and "PublishPort" not in pair_text)
check("the pair unit binds its API to loopback on the model's port", f'"--host" "127.0.0.1" "--port" "{pair_port}"' in pair_text and f"127.0.0.1:{pair_port}/health" in pair_text)
startup_interval = int(re.search(r"HealthStartupInterval=(\d+)s", pair_text)[1])
startup_retries = int(re.search(r"HealthStartupRetries=(\d+)", pair_text)[1])
check("a pair's startup probes cover the entire 20-minute start limit", "TimeoutStartSec=20m" in pair_text and startup_interval * startup_retries >= 20 * 60)
check("the pair unit mounts rank 0's inputs and reads the link from its environment file", f"models/paired/{a.rank_folder('b' * 16, 0, pair_rt)}:/prepared:ro" in pair_text and "EnvironmentFile=%h/.local/state/omarchy/agent-local/pair/paired.env" in pair_text)
engine = a._quote(a.ENGINE)
check("the pair unit starts and stops rank 1 with itself, run by the engine's own path",
      f"ExecStartPre={engine} link-worker start paired" in pair_text and f"ExecStopPost=-{engine} link-worker stop paired" in pair_text
      and a.ENGINE.startswith("/") and os.path.basename(a.ENGINE) == "omarchy-local-ai", pair_text)
check("no unit hook goes through the PATH", "/usr/bin/env" not in pair_text and f"ExecStartPost=-{engine} status --write --started paired" in pair_text)

# A single-machine runtime may make files from its file set before its first start: read-only at
# /prepared, kept per image and command beside the file set, and dropped with it.
prep_rt = copy.deepcopy(nv_rt)
prep_rt["prepare"] = {"command": ["/opt/prepare", "pack"], "gib": 2}
check("a runtime with a prepare step is accepted", not a.validate_runtime("prep", prep_rt), "\n".join(a.validate_runtime("prep", prep_rt)))
for name, mutate, fragment in (
  ("without its size", lambda r: r["prepare"].pop("gib"), "prepare: must be"),
  ("with another field", lambda r: r["prepare"].update(network="host"), "prepare: must be"),
  ("that isn't a table", lambda r: r.update(prepare=["pack"]), "prepare: must be"),
  ("with an empty command", lambda r: r["prepare"].update(command=[]), "prepare.command"),
  ("with a control character", lambda r: r["prepare"].update(command=["a\nb"]), "prepare.command[0]"),
  ("with a size of true", lambda r: r["prepare"].update(gib=True), "prepare.gib"),
):
  changed = copy.deepcopy(prep_rt)
  mutate(changed)
  check(f"a prepare step {name} is rejected", any(fragment in e for e in a.validate_runtime("prep", changed)), "\n".join(a.validate_runtime("prep", changed)))
check("a paired runtime can't also have a single machine's prepare step",
      any("pair.prepare" in e for e in a.validate_runtime("pair", dict(pair_rt, prepare=prep_rt["prepare"]))))
prep_folder = a.rank_folder("b" * 16, 0, prep_rt)
prep_text = a.render_container("prep", single, prep_rt, single["variant"][0], {"model": "model"}, spark, "b" * 16)
check("prepared files are mounted read-only, on the internal network",
      f"models/prep/{prep_folder}:/prepared:ro" in prep_text and "Network=host" not in prep_text and "link-worker" not in prep_text, prep_text)
check("a runtime without a prepare step mounts none",
      "/prepared" not in a.render_container("prep", single, nv_rt, single["variant"][0], {"model": "model"}, spark, "b" * 16))
check("a new image or command prepares its own files",
      len({prep_folder, a.rank_folder("b" * 16, 0, dict(prep_rt, image=prep_rt["image"][:-1] + "x")),
           a.rank_folder("b" * 16, 0, dict(prep_rt, prepare={"command": ["/opt/prepare", "other"], "gib": 2}))}) == 3)
with patch.object(a, "need_disk") as disk, patch.object(a, "stream") as streamed, patch.object(a.subprocess, "run") as ran:
  a.prepare_setup("prep", "b" * 16, prep_rt, spark)
prep_argv = streamed.call_args.args[0]
prep_dir = a.rank_dir("prep", "b" * 16, 0, runtime=prep_rt)
check("prepare runs without network or capabilities, the file set read-only and its folder writable",
      prep_argv[prep_argv.index("--network") + 1] == "none" and "--read-only" in prep_argv and prep_argv[prep_argv.index("--cap-drop") + 1] == "all"
      and f"{a.fileset_dir('prep', 'b' * 16)}:/models:ro" in prep_argv and f"{prep_dir}:/prepared" in prep_argv
      and prep_argv[-3:] == [prep_rt["image"], "/opt/prepare", "pack"], repr(prep_argv))
check("prepare asks for the disk it fills, and stops one left running", disk.call_args.args[2] == 2 * 2**30 and ran.call_args.args[0] == ["podman", "rm", "-f", a.prepare_name("prep", 0)])
check("a prepare container never has a server's name", not a.ID_RE.match(a.prepare_name("prep", 0)[len(a.UNIT_PREFIX):])
      and a.ID_RE.match("prep-prepare0") and a.prepare_name("prep", 0) != a.unit_base("prep-prepare0"))
prep_record = {"repo": "o/r", "revision": "c" * 40, "path": "m.gguf", "dest": "m.gguf", "size": 2**30, "sha256": "d" * 64, "license": "mit"}
with patch.object(a, "download") as fetched, patch.object(a, "validate_files"), \
     patch.object(a.shutil, "disk_usage", return_value=SimpleNamespace(free=4 * 2**30)):
  raises("a download waits for room to prepare its files too",
         lambda: a.materialize("prep", [prep_record], {}, after=2 * 2**30), "2.0 GiB to prepare them")
  check("nothing is downloaded without that room", not fetched.called)
os.makedirs(a.fileset_dir("prep", "b" * 16), exist_ok=True)
os.makedirs(a.fileset_dir("prep", "b" * 16) + ".0123456789ab.rank0", exist_ok=True)
with patch.object(a, "load_model", return_value={"runtime": prep_rt}):
  a.prune_filesets("prep", "b" * 16)
check("pruning keeps the current prepared files and drops an older image's",
      sorted(os.listdir(os.path.dirname(prep_dir))) == sorted(["b" * 16, prep_folder]), repr(os.listdir(os.path.dirname(prep_dir))))
a.shutil.rmtree(os.path.dirname(prep_dir))

# Units an older engine wrote reach it through Omarchy's wrapper on the PATH, or by another engine's
# path, such as a checkout's; refresh and start point them at the engine running.
a.write_atomic(a.models_dir() + "/paired.json", "{}")
for old in ("/usr/bin/env omarchy-models", "/usr/bin/env omarchy-agent-local", '"/home/me/src/omarchy local ai/omarchy-local-ai"'):
  a.write_atomic(a.quadlet_path("paired"), pair_text.replace(f"{engine} ", f"{old} "))
  with patch.object(a, "systemctl") as reloaded:
    first = a.repair_unit_hooks()
    second = a.repair_unit_hooks()
  check(f"an older unit's hooks through {old} are pointed at this engine once, and the rest left as it was",
        first == ["paired"] and second == [] and a._read(a.quadlet_path("paired")) == pair_text.strip() and reloaded.call_count == 1, repr((first, second)))
# Older units also carried After=graphical-session.target; repair drops it once without altering anything else.
a.write_atomic(a.quadlet_path("paired"), pair_text.replace("PartOf=graphical-session.target\n", "PartOf=graphical-session.target\nAfter=graphical-session.target\n", 1))
with patch.object(a, "systemctl") as reloaded:
  first = a.repair_unit_hooks()
  second = a.repair_unit_hooks()
check("an older unit's After=graphical-session.target ordering is stripped once",
      first == ["paired"] and second == [] and a._read(a.quadlet_path("paired")) == pair_text.strip() and reloaded.call_count == 1, repr((first, second)))
# A unit without a stop timeout takes the user manager's, 2s on Omarchy: too short for a server to
# let go of its memory, so the stop ends as a timeout. Each unit sets its own, past the 10s podman
# gives the server before killing it. Units older engines wrote get it once; one that sets its own
# keeps it.
stop_line = f"TimeoutStopSec={a.STOP_TIMEOUT_SECONDS}s\n"
for unit_kind, rendered in (("paired", pair_text), ("single", a.render_container("demo", recipe, runtime, variant, {"model": "model"}, gpu, "b" * 16))):
  service_section = rendered.split("\n[Service]\n", 1)[1]
  check(f"a {unit_kind} model's unit sets a 30s stop timeout in its [Service] section, past podman's own 10s",
        stop_line == "TimeoutStopSec=30s\n" and stop_line in service_section and "\n[" not in service_section
        and rendered.count("TimeoutStopSec") == 1 and "StopTimeout" not in rendered, rendered)
a.write_atomic(a.quadlet_path("paired"), pair_text.replace(stop_line, "", 1))
with patch.object(a, "systemctl") as reloaded:
  first = a.repair_unit_hooks()
  second = a.repair_unit_hooks()
check("an older unit without a stop timeout is given one once, and the rest left as it was",
      first == ["paired"] and second == [] and a._read(a.quadlet_path("paired")) == pair_text.strip()
      and [call.args for call in reloaded.call_args_list] == [("daemon-reload",)], repr((first, second, reloaded.call_args_list)))
for own_timeout in ("TimeoutStopSec=45s\n", "TimeoutStopSec = 2min\n", "TimeoutStopSec=infinity\n"):
  customized = pair_text.replace(stop_line, own_timeout, 1)
  a.write_atomic(a.quadlet_path("paired"), customized)
  with patch.object(a, "systemctl") as reloaded:
    first = a.repair_unit_hooks()
  check(f"a unit's own {own_timeout.strip()} is kept, and nothing reloaded",
        first == [] and a._read(a.quadlet_path("paired")) == customized.strip() and not reloaded.called, repr(first))
# A unit whose [Service] no longer opens with the start timeout still gets its stop timeout.
bare = pair_text.replace(stop_line, "", 1).replace("TimeoutStartSec=20m\n", "", 1)
a.write_atomic(a.quadlet_path("paired"), bare)
with patch.object(a, "systemctl"):
  first = a.repair_unit_hooks()
  second = a.repair_unit_hooks()
check("a unit without a start timeout is given its stop timeout under [Service] once",
      first == ["paired"] and second == [] and bare != pair_text.replace(stop_line, "", 1)
      and a._read(a.quadlet_path("paired")) == bare.replace("\n[Service]\n", "\n[Service]\n" + stop_line, 1).strip(), repr((first, second)))
# Under the lock: refresh leaves the units alone while another command holds it, as an update may be
# replacing one, and repairs them once it's free.
a.write_atomic(a.quadlet_path("paired"), pair_text.replace(f"{engine} ", "/usr/bin/env omarchy-models "))
import fcntl
holder = open(os.path.join(a.state_dir(), "lock"), "w")
fcntl.flock(holder, fcntl.LOCK_EX)
try:
  a.repair_unit_hooks(wait=False)
  busy = False
except a.LockBusy:
  busy = True
check("the repair doesn't wait for a held lock when told not to", busy)
untouched = "omarchy-models" in a._read(a.quadlet_path("paired")) and a.Lock.held == 0
fcntl.flock(holder, fcntl.LOCK_UN)
holder.close()
with patch.object(a, "systemctl"):
  freed = a.repair_unit_hooks(wait=False)
check("while the lock is held it writes nothing; once free it repairs", untouched and freed == ["paired"] and a._read(a.quadlet_path("paired")) == pair_text.strip())
os.unlink(a.quadlet_path("paired"))
os.unlink(a.models_dir() + "/paired.json")
check("a paired runtime may serve its prepared folder", '"--model" "/prepared/model"' in a.render_container("paired", paired, dict(pair_rt, pair=dict(pair_rt["pair"], model="/prepared/model")), paired["variant"][0], {"model": "model"}, pair_gpu, "b" * 16))
same_rt = copy.deepcopy(pair_rt)
for key in ("worker", "prepare"):
  same_rt["pair"].pop(key)
same_rt["pair"].update(state="/state", env={"NCCL_COMM_ID": "@MASTER_ADDR@:@MASTER_PORT@", "TF_RANK": "@RANK@"})
check("a paired runtime may run the head's command on both ranks, with its own NCCL settings", not a.validate_runtime("same", same_rt), "\n".join(a.validate_runtime("same", same_rt)))
same_text = a.render_container("paired", paired, same_rt, paired["variant"][0], {"model": "model"}, pair_gpu, "b" * 16)
check("a state path mounts the rank folder writable", f"models/paired/{'b' * 16}.rank0:/state\n" in same_text)
with patch.object(a, "data_dir", return_value=str(Path(os.environ["HOME"]) / ".local/state/omarchy/agent-local/data")):
  fallback_text = a.render_container("paired", paired, same_rt, paired["variant"][0], {"model": "model"}, pair_gpu, "b" * 16)
check("the pair unit mounts rank 0 from the fallback data root", f"Volume=%h/.local/state/omarchy/agent-local/data/models/paired/{'b' * 16}.rank0:/state" in fallback_text)
_, same_argv, _, _ = a.head_argv(same_rt, paired, paired["variant"][0], {"model": "model"}, "paired")
check("rank 1's default command is the head's, bound to loopback", same_argv[-4:] == ["--host", "127.0.0.1", "--port", str(a.port_for("paired"))] and same_argv[:2] == ["server", "serve"])
# Each rank gets its own link settings, and rank 1 the head's command inside the same restrictions.
setup = {"schema": 1, "recipe_id": "paired", "runtime": same_rt, "recipe": paired, "variant": paired["variant"][0], "roles": {"model": "model"},
         "fileset": "e" * 16, "pair": {"peer": "bob@10.99.1.2", "host": "spark2", "home": "/home/bob", "image_id": "f" * 64}}
a.write_pair_setup(setup)
here = {"addr": "10.99.1.1", "dev": "enp1", "hcas": ["rocep1", "roceP2"], "gid": "5"}
there = {"addr": "10.99.1.2", "dev": "enp1", "hcas": ["rocep1", "roceP2"], "gid": "3"}
with patch.object(a, "pair_link", return_value=(here, there)), patch.object(a, "peer_headroom") as headroom, patch.object(a, "pair_ssh") as ssh, patch.object(a, "pair_limits") as limits, patch.object(a, "pair_python"), \
     patch.object(a, "peer_data_dir", return_value="/home/bob/.local/state/omarchy/agent-local/data"):
  a.pair_worker_start("paired")
head_env = dict(line.split("=", 1) for line in Path(a.pair_env_path("paired")).read_text().splitlines())
worker = shlex.split(ssh.call_args.args[1])
worker_env = dict(worker[i + 1].split("=", 1) for i, word in enumerate(worker) if word == "-e")
check("rank 0's environment is rank 0's side of the link", head_env == {"NCCL_COMM_ID": "10.99.1.1:29620", "TF_RANK": "0", "TF_MASTER": "10.99.1.1", "NCCL_SOCKET_IFNAME": "enp1", "NCCL_IB_HCA": "rocep1,roceP2", "NCCL_IB_GID_INDEX": "5"}, repr(head_env))
check("rank 1's environment is rank 1's side, same rendezvous", worker_env["TF_RANK"] == "1" and worker_env["NCCL_COMM_ID"] == "10.99.1.1:29620" and worker_env["NCCL_IB_GID_INDEX"] == "3" and "API_KEY" not in worker_env, repr(worker_env))
check("rank 1 starts on the peer as its user, with the head's command and the same restrictions",
      ssh.call_args.args[0] == "bob@10.99.1.2" and headroom.called
      and limits.called and all(flag in worker for flag in ("--read-only", "no-new-privileges", "/dev/infiniband", "f" * 64))
      and worker[worker.index("--cap-drop") + 1] == "all"
      and f"/home/bob/.local/state/omarchy/agent-local/data/models/paired/{'e' * 16}:/models:ro" in worker
      and f"/home/bob/.local/state/omarchy/agent-local/data/models/paired/{'e' * 16}.rank1:/state" in worker
      and worker[worker.index("f" * 64) + 1:][:2] == ["server", "serve"] and worker[-4:] == ["--host", "127.0.0.1", "--port", str(a.port_for("paired"))], repr(worker))
# A runtime whose ranks prove a key to each other gets a new one at every start, in both secret stores only.
keyed_rt = dict(same_rt, pair=dict(same_rt["pair"], secret="TF_RANK_SECRET_FILE"))
check("a paired runtime may name the variable of its ranks' key file", not a.validate_runtime("keyed", keyed_rt), "\n".join(a.validate_runtime("keyed", keyed_rt)))
for bad_secret in ("OMARCHY_LOCAL_KEY", "NCCL_SOCKET_IFNAME", "TF_RANK", "not a name", 5):
  check(f"but not {bad_secret!r}", any("pair.secret" in error for error in a.validate_runtime("keyed", dict(same_rt, pair=dict(same_rt["pair"], secret=bad_secret)))))
keyed_text = a.render_container("paired", paired, keyed_rt, paired["variant"][0], {"model": "model"}, pair_gpu, "b" * 16)
check("rank 0 mounts the pair's key, and an unkeyed pair none", "Secret=omarchy-agent-local-key-pair-paired,type=mount,target=/tmp/omarchy-pair-key,mode=0400\n" in keyed_text and "omarchy-pair-key" not in same_text)
a.write_pair_setup(dict(setup, runtime=keyed_rt))
pair_keys = []
for _ in range(2):
  with patch.object(a, "pair_link", return_value=(here, there)), patch.object(a, "peer_headroom"), patch.object(a, "pair_ssh") as ssh, patch.object(a, "pair_limits"), patch.object(a, "pair_python"), \
       patch.object(a, "peer_data_dir", return_value="/home/bob/data"), patch.object(a.subprocess, "run", return_value=SimpleNamespace(returncode=0, stderr="")) as stored:
    a.pair_worker_start("paired")
  pair_keys.append(stored.call_args.kwargs["input"])
  secret_call, start_call = ssh.call_args_list
  check("both machines store the same key, before rank 1 starts", secret_call.kwargs["input"] == pair_keys[-1] and len(pair_keys[-1]) == 64
        and stored.call_args.args[0] == ["podman", "secret", "create", "omarchy-agent-local-key-pair-paired", "-"]
        and secret_call.args[1].endswith("; podman secret create omarchy-agent-local-key-pair-paired -"))
  check("each drops the last start's key first, without needing one", stored.call_args_list[-2].args[0] == ["podman", "secret", "rm", "omarchy-agent-local-key-pair-paired"]
        and secret_call.args[1].startswith("podman secret rm omarchy-agent-local-key-pair-paired >/dev/null 2>&1; "))
  keyed_worker, keyed_head = shlex.split(start_call.args[1]), Path(a.pair_env_path("paired")).read_text()
  check("the key itself is in no command or environment file, only its path", pair_keys[-1] not in start_call.args[1] + keyed_head
        and "TF_RANK_SECRET_FILE=/tmp/omarchy-pair-key" in keyed_worker and "TF_RANK_SECRET_FILE=/tmp/omarchy-pair-key\n" in keyed_head
        and keyed_worker[keyed_worker.index("--secret") + 1] == "omarchy-agent-local-key-pair-paired,type=mount,target=/tmp/omarchy-pair-key,mode=0400"
        and keyed_worker.index("--secret") < keyed_worker.index("f" * 64))
check("every start has its own key", pair_keys[0] != pair_keys[1])
with patch.object(a, "pair_ssh") as ssh:
  a.pair_worker_stop("paired")
check("stopping rank 1 stays within the unit's own stop limit", 0 < int(re.search(r"podman stop -t (\d+) ", ssh.call_args.args[1])[1]) <= a.STOP_TIMEOUT_SECONDS // 2, repr(ssh.call_args))
# A pair installed while memory was busy can first write its weights much later.
deferred = dict(same_rt, pair=dict(same_rt["pair"], prepared_gib=196))
a.write_pair_setup(dict(setup, runtime=deferred))
with patch.object(a, "pair_link", return_value=(here, there)), patch.object(a, "peer_headroom"), patch.object(a, "pair_limits"), patch.object(a, "pair_python"), \
     patch.object(a, "peer_data_dir", return_value="/home/bob/data"), patch.object(a, "pair_ssh", return_value=SimpleNamespace(stdout="0 0")) as ssh, patch.object(a.shutil, "disk_usage") as disk:
  disk.return_value.free = 0
  raises("a delayed start checks local space before starting the peer", lambda: a.pair_worker_start("paired"), "this machine")
  disk.return_value.free = 200 * 2**30
  raises("a delayed start checks space on the peer too", lambda: a.pair_worker_start("paired"), "spark2")
  check("neither shortage launches rank 1", not any("podman run" in call.args[1] for call in ssh.call_args_list))
os.unlink(a.pair_setup_path("paired"))
# What the peer is sent runs there on its own, with nothing of this engine beside it.
def alone(peer, command, input=None, timeout=60, check=True):
  return a.subprocess.run(shlex.split(command), input=input, capture_output=True, text=True, timeout=timeout, env=dict(os.environ, PATH=f"{peer_bin}:{os.environ['PATH']}"))
peer_bin = Path(a.data_dir(), "peer-bin")
peer_bin.mkdir(parents=True)
(peer_bin / "nvidia-smi").write_text("#!/bin/sh\necho 'NVIDIA GB10'\n")
(peer_bin / "nvidia-smi").chmod(0o755)
with patch.object(a, "pair_ssh", side_effect=alone) as sent:
  try:
    peer_node = a.pair_python("bob@10.99.1.2", "node()")
  except ValueError:
    peer_node = {"error": alone("", *sent.call_args.args[1:], **sent.call_args.kwargs).stderr[-300:]}
check("the peer's node() runs with only what it's sent", peer_node.get("gpu") == "NVIDIA GB10" and peer_node.get("ram_total", 0) > 0 and peer_node.get("ram_free", 0) > 0, repr(peer_node))
# Setup copies the image (only when the peer lacks it) and the file set, and makes both ranks' state folders.
ran = []
def fake_run(argv, **kwargs):
  ran.append(argv)
  return SimpleNamespace(returncode=0, stdout="f" * 64 + "\n", stderr="")
manifest = {"fileset": "e" * 16}
local_data = str(Path(os.environ["HOME"]) / ".local/state/omarchy/agent-local/data")
peer_data = "/home/bob/.local/state/omarchy/agent-local/data"
with patch.object(a.subprocess, "run", side_effect=fake_run), patch.object(a.subprocess, "Popen") as save, \
     patch.object(a, "pair_ssh", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")) as ssh, patch.object(a, "load_installing", return_value=None), \
     patch.object(a, "data_dir", return_value=local_data), patch.object(a, "peer_data_dir", return_value=peer_data):
  a.pair_setup("paired", manifest, same_rt, {"peer": "bob@10.99.1.2", "host": "spark2", "home": "/home/bob"})
rsync = next(argv for argv in ran if argv[0] == "rsync")
check("setup records the peer and the image by ID", manifest["pair"] == {"peer": "bob@10.99.1.2", "host": "spark2", "home": "/home/bob", "image_id": "f" * 64})
check("setup copies the file set to the peer's data root, not an image it already has", not save.called and rsync[-1] == f"bob@10.99.1.2:{peer_data}/models/paired/{'e' * 16}/")
check("setup makes both ranks' state folders under the data roots", Path(local_data, "models", "paired", f"{'e' * 16}.rank0").is_dir()
      and any(f"{peer_data}/models/paired/{'e' * 16}.rank1" in call.args[1] for call in ssh.call_args_list))
# Prepared files are a generation per image and prepare command, so an update never rewrites the running setup's.
updated = dict(pair_rt, image=pair_rt["image"].replace("a" * 64, "b" * 64))
check("a runtime update prepares into its own generation", a.rank_folder("e" * 16, 0, pair_rt) != a.rank_folder("e" * 16, 0, updated) and a.rank_folder("e" * 16, 0, same_rt) == "e" * 16 + ".rank0")
base = Path(a.data_dir(), "models", "gen")
old_gen, new_gen = a.rank_folder("e" * 16, 0, pair_rt), a.rank_folder("e" * 16, 0, updated)
for name in ("e" * 16, old_gen, new_gen):
  (base / name).mkdir(parents=True, exist_ok=True)
with patch.object(a, "load_model", return_value={"runtime": updated}):
  a.prune_filesets("gen", "e" * 16)
check("pruning keeps only the committed setup's generation", sorted(p.name for p in base.iterdir()) == sorted(["e" * 16, new_gen]))
# Prepare runs once per rank, without network, and a failure stops the setup.
ran = []
def fake_prepare(argv, **kwargs):
  ran.append(argv)
  return SimpleNamespace(returncode=0, stdout="f" * 64 + "\n", stderr="")
with patch.object(a.subprocess, "run", side_effect=fake_prepare), patch.object(a.subprocess, "Popen"), \
     patch.object(a, "pair_ssh", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")), patch.object(a, "load_installing", return_value=None), \
     patch.object(a, "peer_data_dir", return_value=peer_data):
  a.pair_setup("paired", {"fileset": "e" * 16}, pair_rt, {"peer": "10.99.1.2", "host": "spark2", "home": "/home/bob"})
# Rank 0 prepares in the background, so the two come in either order.
prepares = sorted((argv for argv in ran if any(word == "prep" or " prep " in word for word in argv)), key=lambda argv: argv[0] != "podman")
check("prepare runs for rank 0 here and rank 1 on the peer, without network",
      len(prepares) == 2 and prepares[0][-3:] == ["prep", "0", "2"] and "none" in prepares[0]
      and "prep 1 2" in " ".join(prepares[1]) and "--network none" in " ".join(prepares[1]), repr(prepares))
with patch.object(a.subprocess, "run", side_effect=lambda argv, **k: SimpleNamespace(returncode=1 if "prep" in argv else 0, stdout="f" * 64, stderr="")), \
     patch.object(a, "pair_ssh", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")), patch.object(a, "load_installing", return_value=None), \
     patch.object(a, "peer_data_dir", return_value=peer_data):
  raises("a failed prepare stops the setup", lambda: a.pair_setup("paired", {"fileset": "e" * 16}, pair_rt, {"peer": "10.99.1.2", "host": "spark2", "home": "/home/bob"}), "Preparing rank 0")
# Both ranks prepare at once: rank 0's is still running when rank 1's starts, and rank 1 failing stops it.
def pair_run(fail=False):
  order, release = [], threading.Event()
  def run(argv, **kwargs):
    if argv[:3] == ["podman", "run", "--rm"]:
      release.wait(20)
      order.append("rank 0 ends")
    if argv[:3] == ["podman", "rm", "-f"]:
      order.append("rank 0 stopped")
      release.set()
    if " prep 1 2" in " ".join(argv):
      order.append("rank 1")
      if fail:
        return SimpleNamespace(returncode=1, stdout="", stderr="")
      release.set()
    return SimpleNamespace(returncode=0, stdout="f" * 64 + "\n", stderr="")
  with patch.object(a.subprocess, "run", side_effect=run), patch.object(a.subprocess, "Popen"), patch.object(a, "peer_data_dir", return_value=peer_data), \
       patch.object(a, "pair_ssh", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")), patch.object(a, "load_installing", return_value=None):
    try:
      a.pair_setup("paired", {"fileset": "e" * 16}, pair_rt, {"peer": "10.99.1.2", "host": "spark2", "home": "/home/bob"})
    except a.LocalError as raised:
      order.append(str(raised))
  return order
order = pair_run()
check("rank 1 prepares while rank 0 still does, and setup waits for both", order == ["rank 1", "rank 0 ends"], repr(order))
order = pair_run(fail=True)
check("rank 1 failing stops rank 0", order == ["rank 1", "rank 0 stopped", "rank 0 ends", "Preparing rank 1 on spark2 failed"], repr(order))
# The peer gets each large file in an rsync of its own, then one rsync for the rest, whose failure is the one that counts.
base = Path(a.data_dir(), "models", "copy it")
(base / "model").mkdir(parents=True)
for i in range(20):
  with open(base / "model" / f"m {i}", "wb") as handle:
    handle.truncate(2**28 + 1)
(base / "model" / "config.json").write_text("{}")
far = Path(tempfile.mkdtemp())
stand_in = far / "rsync"
stand_in.write_text("""#!/bin/bash
printf '%s\\n' "$@" > "$(mktemp "$0.XXXXXX")"
[[ ! -e $0-fail ]]
""")
stand_in.chmod(0o755)
copy_files = lambda: a.pair_copy(pair_rt, {"peer": "10.99.1.2", "host": "spark2"}, "id", str(base), "/there", "/rank1")
with patch.dict(os.environ, PATH=f"{far}:{os.environ['PATH']}"), patch.object(a, "pair_ssh", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")):
  copy_files()
  calls = [path.read_text().splitlines() for path in far.glob("rsync.*")]
  large = sorted(call[-2] for call in calls if "--relative" in call)
  check("each large file goes to the peer by itself", large == sorted(f"./model/m {i}" for i in range(20)) and all(call[-1] == "10.99.1.2:/there/" for call in calls), repr(large))
  check("and one more rsync settles the rest", [call[-2] for call in calls if "--delete" in call] == [f"{base}/"] and len(calls) == 21)
  (far / "rsync-fail").touch()
  raises("a copy that fails stops the setup", copy_files, "Copying the model files")
# An update starts from what the setup before it prepared at the runtime's keep paths, without touching that setup.
base = Path(a.data_dir(), "models", "carry")
def generation(name, **files):
  for path, data in files.items():
    path = base / name / path.replace("__", "/")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
large = b"w" * 2**20
generation(f"{'e' * 16}.old.rank0", engram__table=large, engram__ready=b"", weights__key__L0=large, weights__key__manifest=b"m", other__file=large)
generation(f"{'e' * 16}.old.rank1", engram__table=b"rank 1")
generation(f"{'d' * 16}.old.rank0", engram__table=b"other weights", extra__file=b"x")
new = base / f"{'e' * 16}.new.rank0"
(new / "weights").mkdir(parents=True)
(new / "weights" / "mine").write_text("kept")
scope = {}
exec(a.FABRIC_SIDE, scope)
carried = scope["carry_prepared"](str(base), "e" * 16, new.name, 0, ["engram", "weights", "extra"])
old = base / f"{'e' * 16}.old.rank0"
check("an update carries over the same file set's and rank's prepared files", carried == ["engram"] and sorted(p.name for p in new.iterdir()) == ["engram", "weights"] and (new / "engram" / "ready").exists(), repr(carried))
check("carried files take no disk", (new / "engram" / "table").samefile(old / "engram" / "table"))
check("what the new generation has already stays", [p.name for p in (new / "weights").iterdir()] == ["mine"])
shutil.rmtree(old)
check("removing the setup before leaves the carried files whole", (new / "engram" / "table").read_bytes() == large)
check("a first setup has nothing to carry over", a.carry_prepared(str(base / "none"), "e" * 16, "x", 0, ["engram"]) == [])
keeping = dict(pair_rt, pair=dict(pair_rt["pair"], keep=["engram", ".cache/digests"]))
check("a paired runtime may keep prepared paths across updates", not a.validate_runtime("pair", keeping), "\n".join(a.validate_runtime("pair", keeping)))
for name, value in (("outside the rank's folder", ["../other"]), ("that isn't a list", "engram"), ("that's empty", []), ("of numbers", [1])):
  check(f"a keep list {name} is rejected", any("pair.keep" in e for e in a.validate_runtime("pair", dict(keeping, pair=dict(keeping["pair"], keep=value)))))
check("a runtime with nothing prepared keeps nothing", any("pair.keep" in e for e in a.validate_runtime("pair", dict(keeping, pair={k: v for k, v in keeping["pair"].items() if k != "prepare"}))))
with patch.object(a, "carry_prepared", return_value=["engram"]) as mine, patch.object(a, "pair_python", return_value=[]) as theirs:
  a.carry_pair("paired", "e" * 16, keeping, "10.99.1.2", peer_data)
  a.carry_pair("paired", "e" * 16, pair_rt, "10.99.1.2", peer_data)
check("both ranks carry over their own, only when the runtime keeps something", mine.call_count == theirs.call_count == 1 and mine.call_args.args[3] == 0
      and f"{peer_data}/models/paired" in theirs.call_args.args[1] and a.rank_folder("e" * 16, 1, keeping) in theirs.call_args.args[1], repr(theirs.call_args))
# Disk for the prepared files is checked on both Sparks before anything is written, and
# prepare containers carry names remove can stop.
big = dict(pair_rt, pair=dict(pair_rt["pair"], prepared_gib=100))
# A served model folder links into /models, which only resolves inside the container.
served = Path(a.rank_dir("paired", "e" * 16, 0, runtime=big), "model")
served.mkdir(parents=True, exist_ok=True)
(served / "config.json").unlink(missing_ok=True)
(served / "config.json").symlink_to("/models/model/config.json")
ran.clear()
with patch.object(a.subprocess, "run", side_effect=fake_prepare), patch.object(a, "load_installing", return_value=None), \
     patch.object(a.shutil, "disk_usage", return_value=SimpleNamespace(free=500 * 2**30)), \
     patch.object(a, "peer_data_dir", return_value=peer_data), \
     patch.object(a, "pair_ssh", return_value=SimpleNamespace(returncode=0, stdout="%d\n0\n" % (50 * 2**30), stderr="")) as disk:
  raises("a peer without room for the files and prepared inputs stops setup first", lambda: a.pair_setup("paired", {"fileset": "e" * 16, "files": [{"size": 10 * 2**30}]}, big, {"peer": "10.99.1.2", "host": "spark2", "home": "/home/bob"}), "spark2 has 50 GiB free")
measured = disk.call_args_list[0].args[1].split("du -sbc ", 1)[1].split(" 2>")[0]
check("the peer credits only the file set and the current generation as already there",
      shlex.split(measured) == [f"{peer_data}/models/paired/{'e' * 16}", a.rank_dir("paired", "e" * 16, 1, peer_data, big)], measured)
check("nothing is prepared or copied when the disk check fails", not [argv for argv in ran if "prep" in argv or argv[:1] == ["rsync"]], repr(ran))
check("prepare containers are named for their recipe and rank", "--name" in prepares[0] and a.prepare_name("paired", 0) in prepares[0] and a.prepare_name("paired", 1) in " ".join(prepares[1]))
with patch.object(a.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")) as local, patch.object(a, "pair_ssh") as remote, patch.object(a, "known_models", return_value=[]), \
     patch.object(a, "peer_data_dir", return_value=peer_data):
  a.pair_remove({"recipe_id": "paired", "pair": {"peer": "10.99.1.2", "host": "spark2", "home": "/home/bob", "image_id": "c" * 64}})
check("remove stops a prepare a cancelled setup left running, here and on the peer",
      any(call.args[0] == ["podman", "rm", "-f", a.prepare_name("paired", 0)] for call in local.call_args_list) and a.prepare_name("paired", 1) in remote.call_args.args[1])
check("remove deletes the peer's containers one at a time, as Podman 4.9 removes none when one of them is gone",
      all(f"podman rm -f {name} >" in remote.call_args.args[1] for name in (a.worker_name("paired"), a.prepare_name("paired", 1))), remote.call_args.args[1])
check("the pair unit keeps the container restrictions", all(line in pair_text for line in ("ReadOnly=true", "DropCapability=all", "NoNewPrivileges=true", "AddDevice=/dev/infiniband")))
if generator:
  quadlets = Path(a.quadlet_dir())
  (quadlets / "omarchy-agent-local.container").write_text(pair_text)
  result = subprocess.run([generator, "--user", "--dryrun"], env=dict(os.environ, QUADLET_UNIT_DIRS=str(quadlets)), capture_output=True, text=True)
  check("Quadlet accepts the pair unit", result.returncode == 0 and "--network host" in result.stdout.replace("=", " "), result.stdout[-2000:] + result.stderr)
scope = {}
exec(a.FABRIC_SIDE, scope)
check("the fabric probe runs on its own and finds no RoCE device on loopback", (scope["fabric_side"]("127.0.0.1") or {}).get("hca") is None)
base = Path(a.data_dir(), "models", "keep")
for name in ("c" * 16, "c" * 16 + ".rank0", "d" * 16, "d" * 16 + ".rank0"):
  (base / name).mkdir(parents=True)
a.prune_filesets("keep", "c" * 16)
check("pruning keeps a file set's rank inputs and drops the others'", sorted(p.name for p in base.iterdir()) == ["c" * 16, "c" * 16 + ".rank0"])
old_setup = {"image": "old", "pair": {"peer": "10.99.0.2", "image_id": "old-id"}}
for others, dropped in (({}, True), ({"other": old_setup}, False)):
  setups = {"keep": {"image": "new", "pair": {"image_id": "new-id"}}, **others}
  with patch.object(a, "known_models", return_value=list(setups)), patch.object(a, "load_model", side_effect=setups.get), \
       patch.object(a, "pair_ssh") as peer, patch.object(a.subprocess, "run") as ran:
    a.prune_image(old_setup)
  check("an update drops the image it replaced on both machines" if dropped else "an update keeps an image another model uses",
        [c.args[0] for c in ran.call_args_list] == ([["podman", "rmi", "old"]] if dropped else [])
        and [c.args[1] for c in peer.call_args_list] == (["podman rmi old-id"] if dropped else []))
with patch.object(a, "platform_name", return_value="aarch64-gb10"), patch.object(a, "amd_gpus", side_effect=lambda: []), patch.object(a, "intel_gpus", return_value=[]), \
     patch.object(a, "apple_gpus", return_value=[]), patch.object(a, "_nvidia_smi", return_value=[]):
  check("no pair without a record of one", "pair" not in a.machine_profile())
  Path(a.pair_path()).parent.mkdir(parents=True, exist_ok=True)
  Path(a.pair_path()).write_text(json.dumps({"peer": "10.99.0.2", "host": "spark2", "home": "/home/u", "ram_gib": 121.9}))
  cached = a.machine_profile()
  check("a recorded pair adds the pair GPU without probing", [g["family"] for g in cached["gpus"]] == ["nvidia-gb10", "nvidia-gb10-pair"] and cached["gpus"][1]["peer"] == "10.99.0.2", json.dumps(cached))
  os.unlink(a.pair_path())
  # The record keeps the SSH user link setup was given, and routes by the address alone.
  routed = []
  with patch.object(a, "pair_python", return_value={"gpu": "NVIDIA GB10", "ram_total": 128 * 2**30, "home": "/home/bob", "host": "spark2"}), \
       patch.object(a, "_fabric", side_effect=lambda address: routed.append(address) or {"hca": "rocep1s0f0"}):
    a.record_pair(pair_profile, "bob@10.99.1.2")
  check("a recorded peer keeps the SSH user it was set up with", a.cached_pair(pair_profile)["peer"] == "bob@10.99.1.2" and routed == ["10.99.1.2"], repr(routed))
  with patch.object(a, "local_ports", return_value={"enp1": ["10.99.1.1/24"], "lan0": ["192.168.1.5/24"]}), \
       patch.object(a, "pair_python", return_value={"enp1": ["10.99.1.2/24"]}):
    check("link setup reaches the peer at its own cable address, as the same user", a.cable_peer("bob@spark-760a.local") == "bob@10.99.1.2")
  with patch.object(a, "pair_python", return_value={"gpu": "", "ram_total": 128 * 2**30, "home": "/", "host": "x"}):
    raises("only a GB10 is recorded as a peer", lambda: a.record_pair(pair_profile, "10.99.1.9"), "isn't a DGX Spark")
  os.unlink(a.pair_path())

for name, script in (("host", a.HOST_SETUP.replace("@CDI_COMPAT@", a.CDI_COMPAT)), ("link", a.LINK_SETUP), ("firewall", a.FIREWALL_SETUP)):
  result = subprocess.run(["bash", "-n", "-c", script], capture_output=True, text=True)
  check(f"link setup's {name} script parses", result.returncode == 0, result.stderr)
# Cable addressing finishes whatever an earlier setup left, and leaves ports that aren't shared alone.
fresh = a.plan_link({"enp1": [], "enP2": []}, {"enp1": [], "enP2": []})
check("a fresh cable gets a /24 per port, .1 here and .2 there", fresh == (["enP2=10.99.0.1/24", "enp1=10.99.1.1/24"], ["enP2=10.99.0.2/24", "enp1=10.99.1.2/24"]), repr(fresh))
half = a.plan_link({"enp1": ["10.99.1.1/24"], "lan0": ["192.168.1.5/24"]}, {"enp1": []})
check("an interrupted setup gives the peer the other end of this side's /24 and ignores unshared ports", half == ([], ["enp1=10.99.1.2/24"]), repr(half))
check("a cable addressed on both ends is left alone", a.plan_link({"enp1": ["10.99.1.1/24"]}, {"enp1": ["10.99.1.2/24"]}) == ([], []))
check("a new /24 avoids networks either end already uses", a.plan_link({"enp1": [], "enp2": ["10.99.0.1/24"]}, {"enp1": [], "enp2": ["10.99.0.2/24"]})[0] == ["enp1=10.99.1.1/24"])
rules = a.link_rules({"enp1": ["10.99.1.1/24"], "lan0": ["192.168.1.5/24"]}, {"enp1": ["10.99.1.2/24"], "lan0": ["192.168.1.9/24"], "ib9": ["10.0.0.2/8"]}, {"enp1"})
check("the firewall lets in only the other end's address, on the rails alone", rules == (["enp1=10.99.1.2"], ["enp1=10.99.1.1"]), repr(rules))
with patch.object(a, "pair_ssh", side_effect=a.LocalError("unreachable")), patch.object(a, "known_models", return_value=[]):
  raises("removing a paired model stops while its peer can't be reached", lambda: a.pair_remove({"recipe_id": "paired", "pair": {"peer": "10.99.1.2", "host": "spark2", "home": "/home/u", "image_id": "c" * 64}}), "--local-only")
  a.pair_remove({"recipe_id": "paired", "pair": {"peer": "10.99.1.2", "host": "spark2", "home": "/home/u", "image_id": "c" * 64}}, local_only=True)
  check("--local-only removes a paired model whose peer is gone", True)
compile(a.CDI_COMPAT, "nvidia-cdi-podman-compat", "exec")
check("the CDI compatibility script compiles", True)

# A Spark on the cable before setup is offered by the address mDNS names; a linked one by its host.
with patch.object(a, "cable_neighbors", return_value=["fe80::1%enp1", "fe80::2%enp1"]), patch.object(a, "mdns_names", return_value={"fe80::2": "spark-760a"}):
  offered = a.link_probe(pair_profile)
check("a Spark on the cable waiting for setup is offered by its mDNS name", offered == {"state": "available", "address": "fe80::2%enp1", "host": "spark-760a"} and a.link_state() == offered, repr(offered))
check("a linked Spark is shown as linked", a.link_probe(dict(pair_profile, pair={"host": "spark2"})) == {"state": "linked", "host": "spark2"})
with patch.object(a, "cable_neighbors", return_value=[]):
  check("an empty cable offers nothing", a.link_probe(pair_profile) == {"state": "none"})
check("machines that can't pair offer nothing", a.link_probe(dict(pair_profile, platform="x86")) == {"state": "none"})
with patch.object(a, "cable_neighbors", return_value=["fe80::2%enp1"]), patch.object(a, "mdns_names", return_value={}), \
     patch.object(a.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")) as sent:
  a.link_notify(pair_profile)
  a.link_notify(pair_profile)
notices = [call.args[0] for call in sent.call_args_list if call.args and call.args[0][:1] == ["omarchy-notification-send"]]
check("a newly cabled Spark is announced once, with link setup as its action", len(notices) == 1 and notices[0][-1] == "omarchy-models link setup", repr(notices))
os.unlink(os.path.join(a.state_dir(), "link-notified"))
# A refresh that found the Spark first doesn't stop the announcement.
with patch.object(a, "cable_neighbors", return_value=["fe80::3%enp1"]), patch.object(a, "mdns_names", return_value={}):
  a.link_probe(pair_profile)
  with patch.object(a.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")) as sent:
    a.link_notify(pair_profile)
check("a Spark a refresh found first is still announced", any(c.args and c.args[0][:1] == ["omarchy-notification-send"] for c in sent.call_args_list))
os.unlink(os.path.join(a.state_dir(), "link-notified"))
# A send that failed (no notification daemon yet, say) is tried again next time.
with patch.object(a, "cable_neighbors", return_value=["fe80::4%enp1"]), patch.object(a, "mdns_names", return_value={}):
  with patch.object(a.subprocess, "run", return_value=SimpleNamespace(returncode=1, stdout="", stderr="")):
    a.link_notify(pair_profile)
  with patch.object(a.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")) as sent:
    a.link_notify(pair_profile)
check("a failed announcement is tried again", any(c.args and c.args[0][:1] == ["omarchy-notification-send"] for c in sent.call_args_list))
os.unlink(os.path.join(a.state_dir(), "link-notified"))
os.unlink(a.link_path())
# The parsers read what the tools print.
ping = """PING ff02::1%enp1 (ff02::1%enp1) 56 data bytes
64 bytes from fe80::adfd:1ade:3de8:d49b%enp1: icmp_seq=1 ttl=64 time=0.067 ms
64 bytes from fe80::aba5:f382:c378:65aa%enp1: icmp_seq=1 ttl=64 time=0.133 ms
64 bytes from fe80::5a6b:10b2:a79:3111%enp1: icmp_seq=1 ttl=64 time=0.472 ms
64 bytes from fe80::5a6b:10b2:a79:3111%enp1: icmp_seq=2 ttl=64 time=0.401 ms (DUP!)
"""
own = a.own_link_local(json.dumps([{"ifname": "enp1", "addr_info": [{"family": "inet6", "local": "fe80::adfd:1ade:3de8:d49b", "scope": "link"}]},
                                   {"ifname": "enp2", "addr_info": [{"family": "inet6", "local": "fe80::aba5:f382:c378:65aa", "scope": "link"},
                                                                    {"family": "inet6", "local": "fd00::1", "scope": "global"}]}]))
check("own link-local addresses are read from ip -j", own == {"fe80::adfd:1ade:3de8:d49b", "fe80::aba5:f382:c378:65aa"}, repr(own))
check("a ping's answers drop this machine's own addresses and repeats", a.ping_answers(ping, own) == ["fe80::5a6b:10b2:a79:3111"])
check("a failed ping or ip read gives nothing", a.ping_answers("", own) == [] and a.own_link_local("not json") == set())
avahi = "+;enp1;IPv6;spark-760a;SSH Remote Terminal;local\n=;enp1;IPv6;spark-760a;SSH Remote Terminal;local;spark-760a.local;fe80::9514:4be5:80e5:7b8b;22;\n=;enP7s7;IPv4;spark-760a;SSH Remote Terminal;local;spark-760a.local;192.168.1.162;22;\n"
check("mDNS names come from avahi-browse's resolved IPv6 lines", a.mdns_ssh_hosts(avahi) == {"fe80::9514:4be5:80e5:7b8b": "spark-760a"})
# Once a pair is recorded, status says linked whatever the last probe saw.
a.write_atomic(a.link_path(), json.dumps({"state": "available", "address": "fe80::2%enp1", "host": "x"}))
with patch.object(a, "known_models", return_value=[]), patch.object(a, "installing_models", return_value=[]), patch.object(a, "resolve_best", side_effect=a.LocalError("none")):
  linked = a.status_record(SimpleNamespace(version="test", best={}, recipes={}), dict(pair_profile, pair={"host": "spark2"}))["link"]
check("status shows a recorded pair as linked, not a stale offer", linked == {"state": "linked", "host": "spark2"}, repr(linked))
os.unlink(a.link_path())
check("the cable hook parses", subprocess.run(["bash", "-n", os.path.join(os.environ["ENGINE_ROOT"], "system/90-omarchy-local-ai-link")]).returncode == 0)

# A model that stopped unexpectedly says why: this start's own recorded reason, else the
# server's last error line, else systemd's result.
journal = "info: weights read\nerror: ncclCommInitRank: unhandled system error (run with NCCL_DEBUG=INFO for details) (2)\nsome trailing line"
started = int(__import__("time").time() - 60)
with patch.object(a, "unit_props", return_value={"InactiveExitTimestamp": "@%d" % started}), patch.object(a, "journal_tail", return_value=journal) as tail:
  a.clear_error("crashy")
  check("a crash shows the server's own last error", a.failure_reason("crashy", "exit-code").startswith("ncclCommInitRank: unhandled system error"))
  check("only this start's log is searched, not an earlier run's", tail.call_args.args[2] == started * 1000, repr(tail.call_args))
  a.record_error("crashy", "Locked memory limited: run link setup")
  check("a reason the start already recorded isn't overwritten", a.failure_reason("crashy", "exit-code") == "Locked memory limited: run link setup")
with patch.object(a, "unit_props", return_value={"InactiveExitTimestamp": "@%d" % int(__import__("time").time() + 60)}), patch.object(a, "journal_tail", return_value="nothing useful"):
  check("an older reason gives way, and with no server error it stopped unexpectedly, without systemd's result code", a.failure_reason("crashy", "exit-code") == "Stopped unexpectedly")
a.clear_error("crashy")
# logs prints the last error, the model's journal and, for a pair, rank 1's log from the peer.
a.record_error("crashy", "Locked memory limited: run link setup")
a.write_atomic(a.model_manifest_path("crashy"), json.dumps({"recipe_id": "crashy", "pair": {"peer": "10.99.1.2", "host": "spark2", "home": "/home/u"}}))
printed = []
with patch.object(a, "say", side_effect=printed.append), \
     patch.object(a.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="Nov 10 rank0 line", stderr="")), \
     patch.object(a, "pair_ssh", return_value=SimpleNamespace(returncode=0, stdout="rank1 line", stderr="")) as peer_logs:
  a.cmd_logs(["crashy", "-n", "50"])
check("logs shows the last error, this machine's log and rank 1's from the peer",
      printed[0] == "Last error: Locked memory limited: run link setup" and "Nov 10 rank0 line" in printed and "rank1 line" in printed
      and "podman logs --tail 50" in peer_logs.call_args.args[1], repr(printed))
os.unlink(a.model_manifest_path("crashy"))
a.clear_error("crashy")
# A failed first setup's reason lives in its installing record.
a.write_atomic(a.installing_path("crashy"), json.dumps({"recipe_id": "crashy", "phase": "failed", "error": "Download failed",
                                                       "pair": {"peer": "10.99.1.2", "host": "spark2", "home": "/home/u"}}))
printed = []
with patch.object(a, "say", side_effect=printed.append), \
     patch.object(a.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")), \
     patch.object(a, "pair_ssh", return_value=SimpleNamespace(returncode=0, stdout="rank1 failed", stderr="")):
  a.cmd_logs(["crashy"])
check("logs shows a failed setup's saved reason", printed[:1] == ["Last error: Download failed"], repr(printed))
check("a failed first paired start still shows rank 1's log", "rank1 failed" in printed, repr(printed))
os.unlink(a.installing_path("crashy"))

# The default root must work without an Omarchy checkout or a catalog override.
installed = a.load_catalog()
check("installed catalog loads and validates from the engine directory", not installed.errors() and installed.root == os.environ["ENGINE_ROOT"])
amd8 = {"vendor": "amd", "family": "amd-gfx1012", "memory_gib": 7.98, "unified": False}
apu16 = {"vendor": "amd", "family": "amd-strix-point", "memory_gib": 7.5, "unified": True}
ace_fit = lambda rid, card: a.compatibility(installed, rid, {"platform": "x86", "ram_gib": 15.5, "gpus": [card]}, card)
check("ACE-Step fits 8 GB cards, which report a little less",
      ace_fit("ace-step-1.5-turbo-acestep-cuda-x86", dict(near_8gb_gpu, compute_cap="12.0"))[0] and ace_fit("ace-step-1.5-turbo-acestep", amd8)[0])
check("an integrated GPU's shortfall is that of the variant sized for it",
      ace_fit("ace-step-1.5-turbo-acestep", apu16)[1].startswith("needs 8 GiB GPU-addressable memory, this GPU has 7.5"))
root = Path(os.environ["HOME"])
repo = root / "catalog-fixture"
repo.mkdir()
def write_toml(path, value):
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(bench.toml_dumps(value))
write_toml(repo / "catalog.toml", {"schema": 1})
write_toml(repo / "best.toml", {"class": [entry]})
write_toml(repo / "runtimes/server.toml", runtime)
write_toml(repo / "recipes/model.toml", recipe)
write_toml(repo / "reviews/server.toml", {"image": runtime["image"], "publisher": "Fixture", "reviewer": "Tester", "date": "2026-01-01", "license_url": "https://example.test/license", "license_sha256": "a" * 64, "checked": ["key", "network"]})
write_toml(repo / "measurements/model.toml", {"ctx": 4096})
os.environ["OMARCHY_LOCAL_AI_CATALOG"] = str(repo)
check("catalog root can be overridden", a.load_catalog().root == str(repo))
write_toml(repo / "catalog.toml", {"schema": 999})
raises("invalid installed catalog is rejected", a.load_catalog, "failed validation")
write_toml(repo / "catalog.toml", {"schema": 1})
# The package command follows /usr/bin-style symlinks to find its engine.
link = root / "bin/omarchy-local-ai"
link.parent.mkdir()
link.symlink_to(Path(os.environ["ENGINE_ROOT"]) / "omarchy-local-ai")
result = subprocess.run([str(link), "validate", os.environ["ENGINE_ROOT"]], cwd=root, capture_output=True, text=True)
check("entry script imports its engine through a symlink", result.returncode == 0, result.stdout + result.stderr)
with patch.object(a, "machine_profile", return_value=profile), patch.object(a, "running_models", return_value=set()), patch.object(a, "known_models", return_value=[]):
  check("quiet refresh succeeds", a.cmd_refresh(["--quiet"]) == 0)
check("refresh writes both panel caches", Path(a.state_dir(), "list.json").is_file() and Path(a.state_dir(), "status.json").is_file())

# Removing a recipe drops the blobs only it used, even one still linked from
# the seed copy it was set up from, and keeps those another recipe links.
store = Path(a.data_dir())
for name in ("kept", "seeded"):
  (store / "blobs/sha256").mkdir(parents=True, exist_ok=True)
  (store / "blobs/sha256" / name).write_text(name)
for rid, name in (("gone", "kept"), ("gone", "seeded"), ("other", "kept")):
  (store / "models" / rid).mkdir(parents=True, exist_ok=True)
  os.link(store / "blobs/sha256" / name, store / "models" / rid / name)
seed = Path(os.environ["HOME"]) / "seed"
seed.mkdir()
os.link(store / "blobs/sha256/seeded", seed / "seeded")
with patch.object(a, "write_unit_files"):
  a._remove_files("gone")
check("removal drops a blob only a seed copy still links", not (store / "blobs/sha256/seeded").exists() and (seed / "seeded").read_text() == "seeded")
check("removal keeps a blob another recipe links", (store / "blobs/sha256/kept").exists())

# Switching languages frees only weights from the departing voice's manifest.
catalog = a.load_catalog_dir(os.environ["ENGINE_ROOT"])
de = "whisper-turbo-piper-de-cuda-voice"
ja = "whisper-turbo-kokoro-ja-cuda-voice"
lock = a.load_weight_lock(catalog.root)
de_files, _ = a.build_artifacts(catalog.recipes[de], lock=lock, allow_hf=False)
ja_files, _ = a.build_artifacts(catalog.recipes[ja], lock=lock, allow_hf=False)
de_paths = {Path(a.blob_path(record)) for record in de_files}
ja_paths = {Path(a.blob_path(record)) for record in ja_files}
manifest = {
  "recipe_id": de, "recipe": catalog.recipes[de], "files": de_files,
  "image": catalog.runtimes[catalog.recipes[de]["runtime"]]["image"],
}
Path(a.models_dir()).mkdir(parents=True, exist_ok=True)
Path(a.model_manifest_path(de)).write_text(json.dumps(manifest))
for record in de_files:
  blob = Path(a.blob_path(record))
  blob.parent.mkdir(parents=True, exist_ok=True)
  blob.write_bytes(b"weight")
  model_file = store / "models" / de / record["dest"]
  model_file.parent.mkdir(parents=True, exist_ok=True)
  os.link(blob, model_file)
unrelated = store / "blobs/sha256/unrelated"
unrelated.write_bytes(b"cached")
with patch.object(a, "load_catalog", return_value=catalog), patch.object(a, "machine_profile", return_value=profile), \
     patch.object(a, "resolve_best", return_value=(ja, None, [], None)), patch.object(a, "unit_active", return_value=False), \
     patch.object(a, "write_unit_files"), patch.object(a, "write_status"), patch.object(a, "refresh_list_cache"), \
     patch.object(a.subprocess, "run") as podman:
  with a.holding([de]):
    raises("a language switch refuses to remove a voice while it is held",
           lambda: a.cmd_remove(["--switch-voice-language", "de", "ja"]), "shared or in use")
  with patch.object(a, "unit_active", return_value=True):
    raises("a language switch refuses to remove a running voice even without a hold",
           lambda: a.cmd_remove(["--switch-voice-language", "de", "ja"]), "is running")
  fallback = dict(manifest, recipe=dict(manifest["recipe"], voice_languages=["en"]))
  Path(a.model_manifest_path(de)).write_text(json.dumps(fallback))
  check("an automatic desktop change keeps English available without an installed replacement",
        a.cmd_remove(["--switch-voice-language", "en", "ja"]) == 0 and Path(a.model_manifest_path(de)).exists())
  Path(a.model_manifest_path(de)).write_text(json.dumps(manifest))
  a.begin_installing(de, manifest["recipe"])
  check("a language switch removes the old manifest", a.cmd_remove(["--switch-voice-language", "de", "ja"]) == 0
        and not Path(a.model_manifest_path(de)).exists())
  check("a language switch clears an interrupted update's setup record", a.load_installing(de) is None)
  check("a language switch removes the unused German runtime",
        podman.call_args.args[0] == ["podman", "rmi", manifest["image"]])
check("a language switch removes the departing voice's unique weights", all(not blob.exists() for blob in de_paths - ja_paths))
check("a language switch caches the incoming voice's weights and leaves unrelated blobs alone",
      all(blob.exists() for blob in de_paths & ja_paths) and unrelated.exists())

# An interrupted removal leaves the model listed, so remove can finish it.
Path(a.model_manifest_path("halfway")).parent.mkdir(parents=True, exist_ok=True)
Path(a.model_manifest_path("halfway")).write_text(json.dumps({"files": []}))
with patch.object(a, "unit_active", return_value=False), patch.object(a, "write_status"), patch.object(a, "_remove_files", side_effect=KeyboardInterrupt):
  try:
    a.cmd_remove(["halfway"])
  except KeyboardInterrupt:
    pass
check("an interrupted removal keeps the model's manifest", Path(a.model_manifest_path("halfway")).exists() and not Path(a.removing_path("halfway")).exists())

# Validation accepts exactly the run-option shapes the generator implements.
for option, value in (("devices", "render"), ("devices", {"render": True}),
                      ("group_add", ["keep-groups"]), ("memlock", ["unlimited"])):
  changed = dict(runtime, run={option: value})
  check(f"run option {option} rejects {value!r}", bool(a.validate_runtime("server", changed)))
check("supported run-option shapes validate", not a.validate_runtime("server", dict(runtime, run={"devices": ["render", "kfd"], "group_add": "keep-groups", "memlock": "unlimited"})))
for fileset in (None, "", "../outside", "a" * 16 + "\n"):
  raises("renderer requires a safe file set", lambda: a.render_container("model", recipe, runtime, variant, {"model": "model.gguf"}, gpu, fileset), "file set")
check("unit mounts the exact immutable file set", "models/model/" + "a" * 16 + ":/models:ro" in text)
check("unit injects key through Podman secrets", f"Secret={a.SECRET},type=env,target={a.KEY_ENV}" in text and f"Secret={a.SECRET},type=env,target=API_KEY" in text)
for name, llama in a.load_catalog_dir(os.environ["ENGINE_ROOT"]).runtimes.items():
  if llama["command"][0] != "llama-server":
    continue
  unit = a.render_container("model", recipe, llama, variant, {"model": "model.gguf"}, gpu, "a" * 16)
  check(f"{name} mounts the key privately and passes only its path",
        [line for line in unit.splitlines() if line.startswith("Secret=")] ==
        [f"Secret={a.SECRET},type=mount,target=/tmp/omarchy-local-api-key,mode=0600"]
        and '"--api-key-file" "/tmp/omarchy-local-api-key"' in unit)

# A saved setup is installed even if it has never started. Replacing it only
# changes the current manifest, and removal considers surviving manifests.
manifest = {"schema": 1, "recipe_id": "current", "recipe": recipe, "runtime": runtime,
            "runtime_id": "server", "image": runtime["image"], "variant": variant,
            "files": [], "roles": {"model": "model.gguf"}, "fileset": "a" * 16,
            "gpu": gpu["family"], "profile": profile,
            "observed": {"load_seconds": 12, "ram_used_gib": 16, "gpu_used_gib": 16}}
path = a.save_model(manifest, started=False)
check("a current manifest alone means installed", a.recipe_installed("current"))
updated = dict(manifest, variant=dict(variant, ctx=8192))
check("saving replaces the same current manifest", a.save_model(updated, started=False) == path and a.load_model("current")["variant"]["ctx"] == 8192)
with patch.object(a, "known_models", return_value=["current"]), patch.object(a, "unit_props", return_value={}), patch.object(a, "free_memory", return_value=(64, 48)):
  pending = a.write_status(a.load_catalog(), profile, {"current": "activating"}, pending={"current": dict(updated, observed=None)})
check("pending activation uses the current manifest's observations", pending["models"]["current"]["observed"] == manifest["observed"] and pending["models"]["current"]["unit"] == "activating")
a.save_model(dict(manifest, recipe_id="survivor"), started=False)
# Reading a failed model's logs dismisses the failure: the recorded reason goes, and so does the
# unit's failed state, which reads as stopped unexpectedly for as long as it stays.
a.record_error("current", "Stopped unexpectedly")
with patch.object(a, "load_catalog"), patch.object(a, "machine_profile", return_value=profile), patch.object(a, "write_status") as wrote, \
     patch.object(a, "unit_active", return_value=False), patch.object(a, "systemctl") as ctl:
  a.cmd_dismiss(["current"])
check("dismissing a failure forgets its reason and resets the unit", not Path(a.error_path("current")).exists() and ctl.call_args.args == ("reset-failed", a.unit_name("current")) and wrote.called)

# An update is what setting a model up again from the catalog would change. A setup made from the
# catalog as it is has none, and neither has one whose image only moved to another name.
def update_for(recipe_now, runtime_now):
  now = SimpleNamespace(recipes={"current": recipe_now}, runtimes={recipe_now["runtime"]: runtime_now})
  with patch.object(a, "choose_gpu", return_value=gpu), patch.object(a, "compatibility", return_value=(manifest["variant"], "")):
    return a.pending_update(manifest, now, profile)
renamed = dict(runtime, image=runtime["image"].replace("/test/", "/moved/"))
check("a model set up from the catalog as it is has no update", update_for(recipe, runtime) is None and update_for(recipe, renamed) is None)
check("a new image digest is an update", update_for(recipe, dict(runtime, image=runtime["image"].replace("a" * 64, "b" * 64))) == {"image": True, "weights": False, "settings": False, "download_bytes": None})
repinned = dict(recipe, artifacts=[dict(recipe["artifacts"][0], revision="f" * 40)] + recipe["artifacts"][1:])
check("a new weights pin is an update", update_for(repinned, runtime) == {"image": False, "weights": True, "settings": False, "download_bytes": None})
retuned = dict(recipe, server={"args": recipe.get("server", {}).get("args", []) + ["--slots", "2"]})
check("new server arguments are an update", update_for(retuned, runtime) == {"image": False, "weights": False, "settings": True, "download_bytes": None})
keyfile = dict(runtime, inputs=dict(runtime["inputs"], key={"file_arg": "--api-key-file"}))
check("switching an installed model to a key file is a settings-only update",
      update_for(recipe, keyfile) == {"image": False, "weights": False, "settings": True, "download_bytes": None}
      and a.update_download_bytes(manifest, recipe, keyfile) == 0)
opted = dict(recipe, hardware=[dict(hw, opt_in_ctx=manifest["variant"]["ctx"]) for hw in recipe["hardware"]])
check("a context that becomes opt-in is no update for a model that has it", update_for(opted, runtime) is None)
bad_keyfile = dict(keyfile, inputs=dict(keyfile["inputs"], model={"file_arg": "--model"}))
check("only the key can map a file argument", any("only the key" in error for error in a.validate_runtime("server", bad_keyfile)))
override_keyfile = dict(recipe, server={"args": ["--api-key-file=/models/other"]})
check("recipe args cannot override the key file", any("is set by Omarchy" in error for error in a.validate_recipe("model", override_keyfile, {"server": keyfile})))
check("a new warm-up is an update", update_for(recipe, dict(runtime, warmup={"prompts": 1, "pieces": 20000})) == {"image": False, "weights": False, "settings": True, "download_bytes": None})
lighter = dict(manifest["variant"], peak_ram_gib=manifest["variant"]["peak_ram_gib"] - 1)
with patch.object(a, "choose_gpu", return_value=gpu), patch.object(a, "compatibility", return_value=(lighter, "")):
  check("a variant that now asks for less memory is an update",
        a.pending_update(manifest, SimpleNamespace(recipes={"current": recipe}, runtimes={recipe["runtime"]: runtime}), profile)["settings"])
check("a recipe the catalog dropped has no update", a.pending_update(manifest, SimpleNamespace(recipes={}, runtimes={}), profile) is None)
# A variant set up for the room a shared card had is kept: the larger one the catalog picks is no
# update, until the recipe stops listing the one that was set up.
larger = dict(manifest["variant"], args=["--slots", "4"])
def room_update(recipe_now, **flag):
  now = SimpleNamespace(recipes={"current": recipe_now}, runtimes={recipe_now["runtime"]: runtime})
  with patch.object(a, "choose_gpu", return_value=gpu), patch.object(a, "compatibility", return_value=(larger, "")):
    return a.pending_update(dict(manifest, **flag), now, profile)
two_sizes = dict(recipe, variant=[larger, manifest["variant"]])
check("a variant set up for a card's room is not updated to the larger one",
      room_update(two_sizes, variant_for_room=True) is None
      and room_update(two_sizes)["settings"]
      and room_update(dict(recipe, variant=[larger]), variant_for_room=True)["settings"])
# A pair's workers start from the manifest's own pair table, so a change there is an update too.
check("a paired runtime's new worker settings are an update", update_for(recipe, dict(runtime, pair={"nodes": 2, "env": {"RESERVE": "9"}}))["settings"])
# The download is sized by refresh, which asks the registry and Hugging Face, and shown once it has:
# the new image's layers the current one lacks, and the weights not in the store.
newer = dict(runtime, image=runtime["image"].replace("a" * 64, "b" * 64))
layers = {newer["image"]: {"sha256:base": 100, "sha256:server": 40}, runtime["image"]: {"sha256:base": 100, "sha256:old": 30}}
with patch.object(a, "known_models", return_value=["current"]), patch.object(a, "load_model", return_value=manifest), patch.object(a, "choose_gpu", return_value=gpu), \
     patch.object(a, "compatibility", return_value=(manifest["variant"], "")), patch.object(a, "image_layers", side_effect=lambda image: layers[image]), \
     patch.object(a.subprocess, "run", return_value=SimpleNamespace(returncode=1)):
  a.measure_updates(SimpleNamespace(recipes={"current": recipe}, runtimes={"server": newer}), profile)
check("an update's download is the image layers the current image lacks", update_for(recipe, newer)["download_bytes"] == 40, str(update_for(recipe, newer)))
# What an update fetches depends on what is stored now, so a refresh measures again rather than
# trusting the last answer; an unreachable registry keeps it.
def remeasure(**how):
  with patch.object(a, "known_models", return_value=["current"]), patch.object(a, "load_model", return_value=manifest), patch.object(a, "choose_gpu", return_value=gpu), \
       patch.object(a, "compatibility", return_value=(manifest["variant"], "")), patch.object(a, "update_download_bytes", **how):
    a.measure_updates(SimpleNamespace(recipes={"current": recipe}, runtimes={"server": newer}), profile)
  return update_for(recipe, newer)["download_bytes"]
check("a refresh sizes an update again", remeasure(return_value=140) == 140)
check("an unreachable registry keeps the last size", remeasure(side_effect=a.LocalError("offline")) == 140)
check("a size measured for another update isn't shown for this one", update_for(recipe, dict(runtime, image=runtime["image"].replace("a" * 64, "c" * 64)))["download_bytes"] is None)
index = {"manifests": [{"digest": "sha256:x86", "platform": {"architecture": "amd64"}}, {"digest": "sha256:arm", "platform": {"architecture": "arm64"}}]}
with patch.object(a, "registry_json", side_effect=lambda url, accept: index if url.endswith("a" * 64) else {"layers": [{"digest": "sha256:l", "size": 7}]}) as asked, \
     patch.object(a.os, "uname", return_value=SimpleNamespace(machine="aarch64")):
  check("a multi-arch image's layers are this machine's build's", a.image_layers(runtime["image"]) == {"sha256:l": 7} and asked.call_args.args[0].endswith("/manifests/sha256:arm"))
# Updating is use with the context and GPU the model was set up with. A model that was stopped
# stays stopped, the agents' default stays the model the user last started, and a model that is
# loading its update still says it is updating.
last = Path(a.state_dir()) / "last"
for was_running, stops in ((False, 1), (True, 0)):
  last.write_text("other\n")
  def set_up(argv):
    last.write_text("current\n")
    with patch.object(a, "unit_props", return_value={}), patch.object(a, "free_memory", return_value=(64, 48)), patch.object(a, "known_models", return_value=["current"]):
      set_up.loading = a.write_status(a.load_catalog(), profile, {"current": "activating"}, pending={"current": a.load_model("current")})["models"]["current"]
    return 0
  write_status = a.write_status
  with patch.object(a, "machine_profile", return_value=profile), patch.object(a, "write_status", side_effect=lambda *args, **kw: write_status(*args, **kw) if kw.get("pending") else None), \
       patch.object(a, "pending_update", return_value={"image": True, "weights": False, "settings": False}), \
       patch.object(a, "unit_active", side_effect=[was_running, True]), patch.object(a, "cmd_use", side_effect=set_up) as use, patch.object(a, "cmd_stop", return_value=0) as stop:
    a.cmd_update(["current"])
  check(f"update sets a {'running' if was_running else 'stopped'} model up again and leaves it that way",
        use.call_args.args[0] == ["current", "--gpu", gpu["family"], "--ctx", str(a.load_model("current")["variant"]["ctx"])] and stop.call_count == stops and not Path(a.updating_path("current")).exists(),
        f"{use.call_args} {stop.call_count}")
  check("an update leaves the agents' default model alone", last.read_text() == "other\n")
  check("a model loading its update says it is updating", set_up.loading["updating"] is True and set_up.loading["unit"] == "activating", str(set_up.loading))
last.unlink()
# One that can't be updated doesn't keep the next from its update.
def set_up_or_fail(argv):
  if argv[0] == "broken":
    raise a.LocalError("Not enough memory")
  return 0
with patch.object(a, "machine_profile", return_value=profile), patch.object(a, "write_status"), patch.object(a, "known_models", return_value=["broken", "current"]), \
     patch.object(a, "load_model", side_effect=lambda rid: dict(manifest, recipe_id=rid)), patch.object(a, "pending_update", return_value={"image": True}), patch.object(a, "unit_active", return_value=True), \
     patch.object(a, "cmd_use", side_effect=set_up_or_fail) as use:
  try:
    status = a.cmd_update([])
  except a.LocalError as error:
    status = str(error)
  check("updating every model goes on after one fails, and fails at the end", status == 1 and [c.args[0][0] for c in use.call_args_list] == ["broken", "current"], repr(status))
  check("a failed update stops showing as updating", not Path(a.updating_path("broken")).exists() and a.load_installing("broken") is None)
  raises("updating one model gives its own error", lambda: a.cmd_update(["broken"]), "Not enough memory")
with patch.object(a, "known_models", return_value=["current", "survivor"]), patch.object(a, "write_unit_files"), patch.object(a.subprocess, "run") as rmi:
  a._remove_files("current")
  check("removal retains an image used by a surviving current manifest", not rmi.called)
with patch.object(a, "known_models", return_value=["current"]), patch.object(a, "write_unit_files"), patch.object(a.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as rmi:
  a._remove_files("current")
  check("removal drops an image no surviving manifest uses", rmi.call_args.args[0] == ["podman", "rmi", runtime["image"]])

# A recipe that takes images says so to the agents, and only text and image are allowed.
image_recipe = {**copy.deepcopy(recipe), "input": ["text", "image"]}
check("a recipe can take images", not [e for e in a.validate_recipe("model", image_recipe, {"server": runtime}, root) if ".input" in e])
check("a recipe has to take text", any(".input" in e for e in a.validate_recipe("model", {**copy.deepcopy(recipe), "input": ["image"]}, {"server": runtime}, root)))
with patch.object(a, "resolve_model", return_value={"recipe_id": "model", "recipe": image_recipe, "variant": {"ctx": 4096}}):
  overlay = json.loads(open(a.opencode_overlay("model")[0]).read())["provider"][a.OVERLAY_PROVIDER]["models"]["model"]
  check("the OpenCode overlay declares image input", overlay["attachment"] and overlay["modalities"]["input"] == ["text", "image"])

# pi's own extension lists every model set up, each at its own port, and
# follows them: none without pi's folder, gone with the last model.
def pi_registered(path):
  text = open(path).read()
  name, _, rest = text.split("pi.registerProvider(", 1)[1].partition(", ")
  return json.loads(name), json.loads(rest.rsplit(");", 1)[0])
pi_set_up = {"alpha": {"recipe_id": "alpha", "recipe": image_recipe, "variant": {"ctx": 4096}},
             "beta": {"recipe_id": "beta", "recipe": {**copy.deepcopy(recipe), "name": "Beta"}, "variant": {"ctx": 8192}}}
pi_ext = Path(a.pi_extension_path())
with patch.object(a, "known_models", return_value=["alpha", "beta"]), patch.object(a, "load_model", side_effect=pi_set_up.get):
  a.sync_pi_extension()
  check("no pi folder, no pi extension", not pi_ext.exists() and not pi_ext.parent.parent.exists())
  pi_ext.parent.parent.mkdir(parents=True)
  a.sync_pi_extension()
  name, provider = pi_registered(pi_ext)
  urls = {m["id"]: m["baseUrl"] for m in provider["models"]}
  check("pi's extension registers the omarchy-local provider", name == "omarchy-local" == a.OVERLAY_PROVIDER)
  check("pi's extension lists every model set up at its own port", urls == {"alpha": a.endpoint("alpha"), "beta": a.endpoint("beta")} and urls["alpha"] != urls["beta"], repr(urls))
  check("pi's extension reads the key from its file", provider["apiKey"] == "!cat -- " + shlex.quote(a.key_path()))
  check("pi's extension carries each model's context and input", [(m["contextWindow"], m["input"]) for m in provider["models"]] == [(4096, ["text", "image"]), (8192, ["text"])])
  check("pi's overlay maps its thinking levels only for a model that lists the efforts its template takes", all("thinkingLevelMap" not in m for m in provider["models"])
        and a.pi_model({"model": "m", "name": "M", "base_url": "u", "input": ["text"], "ctx": 1, "max_tokens": 1, "reasoning_efforts": ["low", "high", "xhigh"]})["thinkingLevelMap"]
            == {"minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh"}
        and a.pi_thinking_levels(["medium"]) == {"minimal": "medium", "low": "medium", "medium": "medium", "high": "medium"})
  # A paired host's model refuses the same efforts there, so its listing carries them to this pi; an
  # unknown or repeated effort from the wire is dropped, and a listing without any leaves pi's defaults.
  heard = a.clean_listing({"schema": a.NETWORK_SCHEMA, "models": [
    {"recipe": "qwen", "name": "Q", "input": ["text"], "ctx": 8, "reasoning_efforts": ["low", "high", "bogus", "high", "xhigh"]},
    {"recipe": "plain", "name": "P", "input": ["text"], "ctx": 8, "reasoning_efforts": "high"}]}, "peer.tail.ts.net")["models"]
  over_wire = {m["recipe"]: a.remote_target(dict(m, host="peer", endpoint="https://peer/v1")) for m in heard}
  check("a paired model's listed efforts reach pi's thinking levels, cleaned",
        [m.get("reasoning_efforts") for m in heard] == [["low", "high", "xhigh"], None]
        and a.pi_model(over_wire["qwen"])["thinkingLevelMap"]["medium"] == "high"
        and "thinkingLevelMap" not in a.pi_model(over_wire["plain"]), repr(heard))
  with patch.object(a, "resolve_model", return_value=pi_set_up["beta"]):
    path, overlay_name, overlay_model = a.pi_overlay("beta")
  name, provider = pi_registered(path)
  check("a local launch overlay is the same provider, the launched model first and the rest after", (name, overlay_name, overlay_model) == ("omarchy-local", "omarchy-local", "beta") and [m["id"] for m in provider["models"]] == ["beta", "alpha"])
  mtime = pi_ext.stat().st_mtime_ns
  a.sync_pi_extension()
  check("an unchanged list leaves pi's extension alone", pi_ext.stat().st_mtime_ns == mtime)
with patch.object(a, "known_models", return_value=[]):
  a.sync_pi_extension()
  check("pi's extension goes with the last model", not pi_ext.exists())
import fcntl
def sync_while_locked():
  # Another writer can't take the status lock while pi's extension is written.
  with open(os.path.join(a.state_dir(), "status.lock"), "w") as probe:
    try:
      fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
      raise AssertionError("pi's extension was written outside the status lock")
    except BlockingIOError:
      pass
  raise OSError("read-only")
with patch.object(a, "status_record", return_value={"models": {}, "share_error": ""}), patch.object(a, "publish_shares"), patch.object(a, "sync_pi_extension", side_effect=sync_while_locked) as sync:
  check("a status write syncs pi's extension under its lock and survives it failing", "models" in a.write_status(a.load_catalog(), profile) and sync.called)
check("agents default to a 64k reply cap, room for a thinking model at high effort", a.max_output_tokens({"recipe": recipe, "variant": {"ctx": 131072}}) == 65536)
check("the default reply cap never exceeds the context", a.max_output_tokens({"recipe": recipe, "variant": {"ctx": 32768}}) == 32768)
capped = {**copy.deepcopy(recipe), "server": {"args": ["--max-tokens", "32768", "--vision"]}}
check("agents get the server's reply cap", a.max_output_tokens({"recipe": capped, "variant": {"ctx": 131072}}) == 32768)
check("a variant's reply cap counts too", a.max_output_tokens({"recipe": recipe, "variant": {"ctx": 131072, "args": ["--max-tokens=65536"]}}) == 65536)
shipped = tomllib.load(open(os.path.join(os.environ["ENGINE_ROOT"], "recipes", "qwen3.8-27b-tensorfold.toml"), "rb"))
check("shipped recipes give agents a 64k reply cap", all(a.max_output_tokens({"recipe": shipped, "variant": v}) == 65536 for v in shipped["variant"]))
# Agents re-send every screenshot they have read, and tensorfold takes only 4 images per request by default.
recipe_dir = os.path.join(os.environ["ENGINE_ROOT"], "recipes")
seeing = [tomllib.load(open(os.path.join(recipe_dir, name), "rb"))["server"]["args"] for name in sorted(os.listdir(recipe_dir)) if "tensorfold" in name]
seeing = [args for args in seeing if "--vision" in args]
check("tensorfold recipes that take images allow 50 per request", seeing and all("--vision-max-images" in args and args[args.index("--vision-max-images") + 1] == "50" for args in seeing))
check("the reply cap never exceeds the context", a.max_output_tokens({"recipe": capped, "variant": {"ctx": 8192}}) == 8192)
with patch.object(a, "resolve_model", return_value={"recipe_id": "model", "recipe": capped, "variant": {"ctx": 131072}}):
  check("the pi overlay carries the server's reply cap", '"maxTokens": 32768' in open(a.pi_overlay("model")[0]).read())
  check("the OpenCode overlay carries the server's reply cap", json.loads(open(a.opencode_overlay("model")[0]).read())["provider"][a.OVERLAY_PROVIDER]["models"]["model"]["limit"]["output"] == 32768)

# Setups saved while memory is busy still owe authentication/model-ID checks.
cat = a.load_catalog()
rid = next(iter(cat.recipes))
rec = cat.recipes[rid]
rt = cat.runtimes[rec["runtime"]]
with patch.object(a, "load_catalog", return_value=cat), patch.object(a, "machine_profile", return_value=profile), patch.object(a, "compatibility", return_value=(variant, "")), patch.object(a, "preflight"), patch.object(a, "build_artifacts", return_value=([], {"model": "model.gguf"})), patch.object(a, "materialize", return_value="a" * 16), patch.object(a, "ensure_image"), patch.object(a, "ensure_key", return_value="test-key"), patch.object(a, "unit_active", return_value=False), patch.object(a, "check_headroom", side_effect=a.LocalError(a.NOT_ENOUGH_MEMORY)), patch.object(a, "write_unit_files"), patch.object(a, "refresh_list_cache"), patch.object(a, "write_status"), patch.object(a, "prune_filesets"):
  check("memory-busy first setup succeeds without activation", a.cmd_use([rid]) == 0 and a.load_model(rid)["unchecked"])
for response, succeeds in (([(200, b"")], False),
                           ([(401, b""), (200, b'{"data":[{"id":"other"}]}')], False),
                           ([(401, b""), (200, json.dumps({"data": [{"id": rid}]}).encode())], True)):
  with patch.object(a, "unit_active", return_value=False), patch.object(a, "write_status"), patch.object(a, "evict_idle_weights"), patch.object(a, "check_headroom", return_value=(100.0, 90.0)), patch.object(a, "free_memory", return_value=(52.0, 64.0)), patch.object(a, "ensure_image"), patch.object(a, "ensure_key", return_value="test-key"), patch.object(a, "http_status", side_effect=response) as http, patch.object(a, "systemctl", return_value=SimpleNamespace(returncode=0, stdout="")) as systemctl:
    if succeeds:
      a._start(SimpleNamespace(recipe=rid), cat, profile)
      check("first checked start clears the unchecked flag", not a.load_model(rid).get("unchecked") and http.call_count == 2)
      check("a start records the memory the model took", a.load_model(rid)["observed"]["ram_used_gib"] == 48.0)
    else:
      raises("first start refuses failed authentication or wrong model ID", lambda: a._start(SimpleNamespace(recipe=rid), cat, profile))
      check("failed first check stops the model and retains its check obligation", ("stop", a.unit_name(rid)) in [call.args for call in systemctl.call_args_list] and a.load_model(rid)["unchecked"])
# A later start on Apple re-raises the runtime GPU limit the kernel reset on reboot.
apple_start_gpu = {"vendor": "apple", "family": "apple-m1-pro", "memory_gib": 15.6, "max_memory_gib": 23.3,
                   "apple_limit_sysfs": "/sys/class/drm/renderD128/device/gpu_mem_limit_pct", "render_node": "/dev/dri/renderD128"}
with patch.object(a, "resolve_model", return_value={"recipe_id": "m", "gpu": "apple-m1-pro", "fileset": "abc",
                                                     "variant": {"peak_gpu_gib": 21, "peak_ram_gib": 21}, "runtime": {"api": "sdcpp"}}), \
     patch.object(a, "choose_gpu", return_value=apple_start_gpu), patch.object(a, "repair_unit_hooks"), \
     patch.object(a, "refresh_host_mounts"), patch.object(a, "clear_error"), patch.object(a, "write_status"), \
     patch.object(a, "evict_idle_weights"), patch.object(a, "check_headroom", return_value=(100.0, 90.0)), \
     patch.object(a, "free_memory", return_value=(52.0, 64.0)), patch.object(a, "ensure_image"), \
     patch.object(a, "ensure_key", return_value="test-key"), patch.object(a, "warm_up"), \
     patch.object(a, "systemctl", return_value=SimpleNamespace(returncode=0, stdout="")), \
     patch.object(a, "raise_gpu_memory") as raise_mock:
  with contextlib.suppress(a.LocalError):
    a._start(SimpleNamespace(recipe="m"), cat, profile)
  check("a start on Apple re-raises the runtime GPU memory limit before admission",
        raise_mock.called and raise_mock.call_args.kwargs["detach"] is (not sys.stdin.isatty()))

check("a pair's memory is both ranks'", a.ram_used_gib({"pair": {"peer": "10.99.1.2"}}, 100.0, 10.0, 120.0, 29.0) == 181.0 and a.ram_used_gib({"pair": {"peer": "10.99.1.2"}}, 100.0, 10.0, None, 29.0) == 180.0 and a.ram_used_gib({}, 100.0, 10.0, None, None) == 90.0)
check("a pair's memory is shown against both machines", a.nodes_ram_gib({"pair": {"peer": "10.99.1.2"}}, {"ram_gib": 121.9, "pair": {"peer": "10.99.1.2", "ram_gib": 121.7}}) == 243.6 and a.nodes_ram_gib({}, {"ram_gib": 121.9, "pair": {"peer": "10.99.1.2", "ram_gib": 121.7}}) == 121.9)
check("a pair's memory total is its own peer's, not a later link's", a.nodes_ram_gib({"pair": {"peer": "10.99.1.2"}, "profile": {"pair": {"peer": "10.99.1.2", "ram_gib": 121.7}}}, {"ram_gib": 121.9, "pair": {"peer": "10.99.1.3", "ram_gib": 60.0}}) == 243.6)

# A first setup is listed while it fetches: bytes so far, total and speed, in
# the panel's status, until its manifest exists or remove dismisses it.
a.clear_installing("fresh")
a.begin_installing("fresh", {"name": "Fresh model", "vendor": "qwen"})
status = json.loads(Path(a.state_dir(), "status.json").read_text())
check("a setup shows as installing before it fetches anything", status["models"]["fresh"]["unit"] == "installing" and status["models"]["fresh"]["install"]["phase"] == "waiting" and status["models"]["fresh"]["name"] == "Fresh model")
progress = a.Progress(rid="fresh")
progress.samples = [(progress.started - 1, 0)]
progress.grow(4 * 2**20)
progress.published = 0
progress.add(3 * 2**20)
progress.published = 0
progress.pulled(2**20, 2 * 2**20)
row = json.loads(Path(a.state_dir(), "status.json").read_text())["models"]["fresh"]
check("progress counts weights and image layers toward one bar", row["install"]["phase"] == "downloading" and row["install"]["done_bytes"] == 4 * 2**20 and row["install"]["total_bytes"] == 6 * 2**20, json.dumps(row["install"]))
check("progress reports a download speed", row["install"]["rate_bytes_s"] > 0)
with patch.object(a, "known_models", return_value=[]), patch.object(a, "unit_props", return_value={}):
  listed = a.status_record(a.load_catalog(), profile)
check("a full status rewrite keeps the setup's row", listed["models"]["fresh"]["unit"] == "installing")
# Set up before their recipes named a maker, both models' manifests carry none.
marked = SimpleNamespace(version="test", best={"class": []}, recipes={"flux": {"vendor": "bfl"}, "plain": {}})
with patch.object(a, "known_models", return_value=["flux", "plain"]), patch.object(a, "installing_models", return_value=[]), \
     patch.object(a, "load_model", return_value={}), patch.object(a, "model_record", side_effect=lambda rid, manifest, profile: {"vendor": ""}):
  vendors = {rid: row["vendor"] for rid, row in a.status_record(marked, profile)["models"].items()}
check("a model set up before its recipe named a maker shows the catalog's mark", vendors == {"flux": "bfl", "plain": ""}, json.dumps(vendors))
with patch.object(a, "known_models", return_value=["current"]), patch.object(a, "unit_props", return_value={}), patch.object(a, "free_memory", return_value=(64, 48)):
  a.write_status(a.load_catalog(), profile)
a.publish_installing("current", {"name": "Current", "phase": "downloading", "done_bytes": 5, "total_bytes": 10})
current = json.loads(Path(a.state_dir(), "status.json").read_text())["models"]["current"]
check("setting up an installed model again leaves its row as it is", current["unit"] != "installing")
check("an update's download rides on the model's own row", current["update_progress"] == {"phase": "downloading", "done_bytes": 5, "total_bytes": 10, "rate_bytes_s": 0}, json.dumps(current.get("update_progress")))

# What a running model holds now: its anonymous memory and its GTT, once per GPU client, not
# the file cache it reads weights through, across its unit and the container's own cgroup.
with tempfile.TemporaryDirectory() as fake:
  unit = Path(fake, "cg", "app.slice", "m.service")
  (unit / "libpod-payload-1").mkdir(parents=True)
  (unit / "memory.stat").write_text("anon 1073741824\nfile 8589934592\n")
  (unit / "cgroup.procs").write_text("10\n")
  (unit / "libpod-payload-1" / "cgroup.procs").write_text("11\n")
  # Process 10 forked from 11 after it opened the GPU, so both show client 7.
  for pid, fds in {"10": {"3": "drm-client-id:\t7\ndrm-memory-gtt:\t2097152 KiB\n"}, "11": {"3": "drm-client-id:\t7\ndrm-memory-gtt:\t2097152 KiB\n", "4": "drm-client-id:\t7\ndrm-memory-gtt:\t2097152 KiB\n", "5": "pos: 0\n"}}.items():
    Path(fake, "proc", pid, "fdinfo").mkdir(parents=True)
    for fd, text in fds.items():
      Path(fake, "proc", pid, "fdinfo", fd).write_text(text)
  held = a.held_bytes("/app.slice/m.service", str(Path(fake, "cg")), str(Path(fake, "proc")))
  # FastRPC buffers can be shared across processes and duplicated within one.
  for pid, fd, ino, size, exporter in (("10", "6", 81, 2**30, "system"), ("11", "6", 81, 2**30, "system"),
                                       ("11", "7", 81, 2**30, "system"), ("11", "8", 82, 2**29, "system"),
                                       ("11", "9", 83, 2**30, "amdgpu"), ("11", "10", 84, "bad", "system")):
    Path(fake, "proc", pid, "fdinfo", fd).write_text(f"ino:\t{ino}\nsize:\t{size}\nexp_name:\t{exporter}\n")
  with_dma = a.held_bytes("/app.slice/m.service", str(Path(fake, "cg")), str(Path(fake, "proc")))
check("only system DMA heap buffers count, once per inode across all processes", with_dma == held + 2**30 + 2**29, with_dma)
check("a model holds its anonymous memory and its GTT once per GPU client, across its processes, not its file cache", held == 3 * 2**30, str(held))

a.clear_installing("timed")
a.begin_installing("timed", {"name": "Timed"}, 48.0)
check("a setup's row carries the catalog's load time for the panel's bar", json.loads(Path(a.state_dir(), "status.json").read_text())["models"]["timed"]["expected_load_seconds"] == 48.0)
a.clear_installing("timed")
check("a first start runs against the catalog's load time", a.expected_load_seconds("never-started", {"measured_load_seconds": 48.0}) == 48.0)

# A discrete card holds the weights in its VRAM, so it asks little of a machine's RAM (#155).
r9700 = {"vendor": "amd", "family": "amd-gfx1201", "memory_gib": 31.86, "unified": False}
for shared_rid, ctx in (("inkling-2-mini-llamacpp", 262144), ("muse-glimmer-1.5-30b-llamacpp", 262144), ("qwen4-35b-a3b-llamacpp", 262144), ("minimax-h3-sdcpp", None)):
  fit = a.compatibility(a.load_catalog_dir(os.environ["ENGINE_ROOT"]), shared_rid, {"platform": "x86", "ram_gib": 30.75, "gpus": [r9700]}, r9700)[0]
  check(f"{shared_rid} fits a 32 GB card beside 32 GB of RAM", fit and fit.get("ctx") == ctx and a.discrete_variant(fit), repr(fit))

# A failed first setup keeps its row with the reason, and remove dismisses it.
a.clear_installing(rid)
with patch.object(a, "load_catalog", return_value=cat), patch.object(a, "machine_profile", return_value=profile), patch.object(a, "compatibility", return_value=(variant, "")), patch.object(a, "load_model", return_value=None), patch.object(a, "preflight"), patch.object(a, "build_artifacts", return_value=([], {"model": "model.gguf"})), patch.object(a, "materialize", side_effect=a.LocalError("Need 90 GiB free for downloads")), patch.object(a, "write_status"):
  raises("a failed setup reports its reason", lambda: a.cmd_use([rid]), "Need 90 GiB")
failed = a.load_installing(rid)
check("a failed setup stays listed with its reason", failed is not None and failed["phase"] == "failed" and failed["error"].startswith("Need 90 GiB"), json.dumps(failed))
check("a setup records its process for cancelling", failed["pid"] == os.getpid())
a.clear_installing(rid)
Path(a.model_manifest_path("dismissed")).unlink(missing_ok=True)
a.begin_installing("dismissed", {"name": "Dismissed"})
a.fail_installing("dismissed", "Download failed")
with patch.object(a, "systemctl", return_value=SimpleNamespace(returncode=0, stdout="")) as stop, patch.object(a, "known_models", return_value=[]), patch.object(a, "write_unit_files"), patch.object(a, "refresh_list_cache"), patch.object(a, "write_status"):
  check("remove dismisses a failed setup", a.cmd_remove(["dismissed"]) == 0 and a.load_installing("dismissed") is None)
  check("remove stops the setup's unit first", ("stop", a.install_unit("dismissed")) in [call.args for call in stop.call_args_list])

# Stopped mid-load, systemd skips ExecStop and conmon ignores SIGTERM: the container goes first.
# One holding a Qualcomm NPU gets time to let go of it.
for state, removed, devices, grace in (("activating", True, ["render"], "0"), ("activating", True, ["fastrpc"], "10"), ("active", False, ["fastrpc"], "")):
  calls = []
  with patch.object(a, "unit_props", return_value={"ActiveState": state}), \
       patch.object(a, "load_model", return_value={"runtime": {"run": {"devices": devices}}}), \
       patch.object(a, "systemctl", side_effect=lambda *args, **_: calls.append(args)), \
       patch.object(a.subprocess, "run", side_effect=lambda argv, **_: calls.append(tuple(argv))):
    a.stop_unit("loading")
  unit, container = a.unit_name("loading"), a.unit_base("loading")
  expected = [("stop", "--no-block", unit), ("podman", "rm", "-v", "-f", "-i", "-t", grace, container), ("stop", unit), ("reset-failed", unit)] if removed else [("stop", unit), ("reset-failed", unit)]
  check(f"stopping a model on {devices[0]} that is {state} {'removes its container' if removed else 'leaves it to ExecStop'} and clears a failed state", calls == expected, repr(calls))
a.clear_error("loading")
with patch.dict(os.environ, {"SERVICE_RESULT": "exit-code"}), patch.object(a, "unit_props", return_value={"InactiveExitTimestamp": "@1"}), patch.object(a, "write_status") as written:
  a.cmd_status(["--write", "--stopped", "loading"])
check("a model stopped mid-load ends stopped, not failed", written.call_args.args[2] == {"loading": "inactive"} and not os.path.exists(a.error_path("loading")), repr(written.call_args))

# A setup waiting for another's lock is already cancellable, and stops if its
# record was removed while it waited.
class Waiting:
  def __init__(self, during=None):
    self.during = during
  def __enter__(self):
    self.seen = (a.load_installing(rid) or {}).get("pid")
    if self.during:
      self.during()
    return self
  def __exit__(self, *exc):
    return False
a.clear_installing(rid)
waiting = Waiting()
with patch.object(a, "load_catalog", return_value=cat), patch.object(a, "machine_profile", return_value=profile), patch.object(a, "compatibility", return_value=(variant, "")), patch.object(a, "load_model", return_value=None), patch.object(a, "Lock", return_value=waiting), patch.object(a, "_use_setup", return_value=0), patch.object(a, "write_status"):
  a.cmd_use([rid])
check("a setup records its process before it waits for the lock", waiting.seen == os.getpid())
another_setup = patch.object(a, "setup_process", return_value=True)
another_setup.start()
a.update_installing(rid, pid=os.getppid())
second = Waiting()
with patch.object(a, "load_catalog", return_value=cat), patch.object(a, "machine_profile", return_value=profile), patch.object(a, "compatibility", return_value=(variant, "")), patch.object(a, "load_model", return_value=None), patch.object(a, "Lock", return_value=second), patch.object(a, "_use_setup", return_value=0), patch.object(a, "write_status"):
  a.cmd_use([rid])
check("a second use of the same recipe leaves the live owner's process in place while it waits", second.seen == os.getppid())
check("a queued use takes the setup over once it holds the lock", a.load_installing(rid)["pid"] == os.getpid())
a.update_installing(rid, pid=os.getppid())
class Interrupted(Waiting):
  def __enter__(self):
    raise KeyboardInterrupt
with patch.object(a, "load_catalog", return_value=cat), patch.object(a, "machine_profile", return_value=profile), patch.object(a, "compatibility", return_value=(variant, "")), patch.object(a, "load_model", return_value=None), patch.object(a, "Lock", return_value=Interrupted()), patch.object(a, "_use_setup", return_value=0), patch.object(a, "write_status"):
  try:
    a.cmd_use([rid])
  except KeyboardInterrupt:
    pass
check("interrupting a use still waiting leaves the active setup's record", (a.load_installing(rid) or {}).get("pid") == os.getppid())
another_setup.stop()
a.update_installing(rid, image=runtime["image"])
with patch.object(a, "load_catalog", return_value=cat), patch.object(a, "machine_profile", return_value=profile), patch.object(a, "Lock", return_value=Waiting()), patch.object(a, "load_model", return_value=None), patch.object(a, "systemctl", return_value=SimpleNamespace(returncode=0, stdout="")), patch.object(a, "stop_setup_process"), patch.object(a, "write_status"), patch.object(a, "refresh_list_cache"), patch.object(a, "_remove_files", return_value=(0, [])) as removed:
  a.cmd_remove([rid])
check("cancelling a setup removes the image it pulled", removed.call_args.args == (rid, runtime["image"]))
with patch.object(a, "known_models", return_value=[]), patch.object(a, "write_unit_files"), patch.object(a.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as rmi:
  a._remove_files(rid, runtime["image"])
check("removal drops a cancelled setup's image no installed model uses", rmi.call_args.args[0] == ["podman", "rmi", runtime["image"]])
with patch.object(a, "load_catalog", return_value=cat), patch.object(a, "machine_profile", return_value=profile), patch.object(a, "compatibility", return_value=(variant, "")), patch.object(a, "load_model", return_value=None), patch.object(a, "Lock", return_value=Waiting(lambda: a.clear_installing(rid))), patch.object(a, "_use_setup", return_value=0) as setup, patch.object(a, "write_status"):
  raises("a setup removed while it waited stops", lambda: a.cmd_use([rid]), "cancelled")
  check("a cancelled setup fetches nothing", not setup.called and a.load_installing(rid) is None)

# Bytes an interrupted download left on disk count as done, but not as speed.
resumed = a.Progress()
resumed.grow(10 * 2**20)
resumed.resumed(4 * 2**20)
done_now, total_now, rate_now = resumed.snapshot()
check("a resumed download's saved bytes count toward the bar", done_now == 4 * 2**20 and total_now == 10 * 2**20)
check("a resumed download's saved bytes don't count as speed", rate_now == 0)

# A connection that closes before the file is whole is resumed from the bytes that arrived. When
# every attempt ends short the download fails, and the next one starts from what it saved.
step = 16 * 2**10
whole = os.urandom(8 * step)
cut_record = {"repo": "o/m", "revision": "0" * 40, "path": "m.gguf", "dest": "m.gguf", "size": len(whole), "sha256": hashlib.sha256(whole).hexdigest()}
cut_part = Path(a.data_dir(), "staging", os.path.basename(a.blob_path(cut_record)) + ".part")
class Body(io.BytesIO):
  status = 200
  headers = {}
asked = []
def cut_after(limit):
  def opener(request, timeout=None):
    asked.append(request.get_header("Range"))
    start = int(asked[-1].removeprefix("bytes=").rstrip("-")) if asked[-1] else 0
    body = Body(whole[start:start + limit])
    body.status = 206 if asked[-1] else 200
    body.headers = {"Content-Range": f"bytes {start}-{len(whole) - 1}/{len(whole)}"} if asked[-1] else {}
    return body
  return opener
quiet = SimpleNamespace(add=lambda amount: None, resumed=lambda amount: None)
with patch.object(a.time, "sleep"), patch.object(a, "hf_token", return_value=""):
  with patch.object(a._SAFE_OPENER, "open", cut_after(step)):
    raises("a download cut short on every attempt fails as a download", lambda: a.download(cut_record, quiet), "Short read")
  check("a download that failed short keeps the bytes it has", asked == [None, *(f"bytes={i * step}-" for i in range(1, 5))] and cut_part.read_bytes() == whole[:5 * step], repr(asked))
  asked.clear()
  free = 2 * 2**30 + 3 * step
  with patch.object(a.shutil, "disk_usage", return_value=SimpleNamespace(free=free - 1)):
    raises("resuming still requires the remaining bytes and the reserve",
           lambda: a.materialize("resume", [cut_record], {}), "for downloads")
  with patch.object(a.shutil, "disk_usage", return_value=SimpleNamespace(free=free)), patch.object(a._SAFE_OPENER, "open", return_value=Body(whole)):
    raises("a full response cannot discard the partial counted at admission",
           lambda: a.materialize("resume", [cut_record], {}), "Free space for a full download")
    check("the partial remains available for retry", cut_part.read_bytes() == whole[:5 * step])
  def resume_from_origin(request, timeout=None):
    if request.host == "mirror.example":
      return Body(whole)
    return cut_after(2 * step)(request, timeout)
  sources = ["https://mirror.example/m.gguf", "https://huggingface.co/o/m/resolve/main/m.gguf"]
  with patch.object(a.shutil, "disk_usage", return_value=SimpleNamespace(free=free)), \
       patch.object(a, "weight_urls", return_value=sources), patch.object(a._SAFE_OPENER, "open", resume_from_origin):
    resumed_set = a.materialize("resume", [cut_record], {})
check("a download resumes from the origin when a mirror ignores the Range header",
      asked == [f"bytes={5 * step}-", f"bytes={7 * step}-"] and Path(a.fileset_dir("resume", resumed_set), "m.gguf").read_bytes() == whole, repr(asked))

# Destinations sharing a digest use one download and one staging file.
shared_bytes = b"shared-staging-fixture-" * 1024
shared_sha = hashlib.sha256(shared_bytes).hexdigest()
dup_a = {"repo": "o/a", "revision": "1" * 40, "path": "a.bin", "dest": "a/shared.bin", "size": len(shared_bytes), "sha256": shared_sha, "license": "apache-2.0"}
dup_b = {"repo": "o/b", "revision": "2" * 40, "path": "b.bin", "dest": "b/shared.bin", "size": len(shared_bytes), "sha256": shared_sha, "license": "apache-2.0"}
shared_hits = []
def serve_shared(request, timeout=None):
  shared_hits.append((request.full_url, request.get_header("Range")))
  return Body(shared_bytes)
a.begin_installing("shared-single", {"name": "Shared Single"})
single_prog = a.Progress(rid="shared-single")
shared_runtime = {"image": "ghcr.io/example/img"}
shared_manifest = {"image": shared_runtime["image"], "recipe": {}}
shared_recipe = {"artifacts": [{"repo": dup_a["repo"]}, {"repo": dup_b["repo"]}]}
with patch.object(a.time, "sleep"), patch.object(a, "hf_token", return_value=""), \
     patch.object(a, "build_artifacts", return_value=([dup_a, dup_b], {})), \
     patch.object(a._SAFE_OPENER, "open", side_effect=serve_shared), \
     patch.object(a.shutil, "disk_usage", return_value=SimpleNamespace(free=2 * 2**30 + len(shared_bytes))):
  check("update estimate counts a missing shared blob once",
        a.update_download_bytes(shared_manifest, shared_recipe, shared_runtime) == len(shared_bytes))
  single_fs = a.materialize("shared-single", [dup_a, dup_b], {}, progress=single_prog)
  check("update estimate omits a shared blob already in the store",
        a.update_download_bytes(shared_manifest, shared_recipe, shared_runtime) == 0)
single_inst = a.load_installing("shared-single")
a.clear_installing("shared-single")
out_a = Path(a.fileset_dir("shared-single", single_fs), "a/shared.bin")
out_b = Path(a.fileset_dir("shared-single", single_fs), "b/shared.bin")
check("materialize deduplicates destinations sharing a digest into one download and one space/progress share",
      len(shared_hits) == 1
      and single_prog.total == len(shared_bytes)
      and single_prog.done == len(shared_bytes)
      and single_inst["partials"] == [shared_sha + ".part"]
      and out_a.read_bytes() == shared_bytes and out_b.read_bytes() == shared_bytes
      and out_a.stat().st_ino == out_b.stat().st_ino
      and not Path(a.partial_path(dup_a)).exists(),
      f"hits={len(shared_hits)} total={single_prog.total} done={single_prog.done} partials={single_inst.get('partials')}")

# A seed may contain either destination, or both as hardlinks from an earlier fileset.
for both in (False, True):
  os.unlink(a.blob_path(dup_a))
  with tempfile.TemporaryDirectory() as seed_dir:
    seed_b = Path(seed_dir, dup_b["dest"])
    seed_b.parent.mkdir(parents=True)
    seed_b.write_bytes(shared_bytes)
    if both:
      seed_a = Path(seed_dir, dup_a["dest"])
      seed_a.parent.mkdir(parents=True)
      os.link(seed_b, seed_a)
    seed_rid = "shared-seed-both" if both else "shared-seed-second"
    with patch.object(a._SAFE_OPENER, "open", side_effect=AssertionError("seed should prevent network fetch")):
      seeded_fs = a.materialize(seed_rid, [dup_a, dup_b], {}, seed_dir=seed_dir)
    seed_output = Path(a.fileset_dir(seed_rid, seeded_fs))
    check(f"materialize adopts a shared seed with {'both destinations' if both else 'only the second destination'}",
          (seed_output / dup_a["dest"]).read_bytes() == shared_bytes
          and (seed_output / dup_a["dest"]).stat().st_ino == (seed_output / dup_b["dest"]).stat().st_ino)

# Pre-sizing the runtime image reserves its download and unpack share upfront, skipped
# layers don't spike download speed, and unpacking advances the bar without faking speed.
planned = a.Progress()
planned.samples = [(planned.started - 1, 0)]
planned.expect_image(10 * 2**20)
planned.grow(20 * 2**20)
planned.add(20 * 2**20)
done_w, total_w, rate_w = planned.snapshot()
extract_share = int(10 * 2**20 * a.IMAGE_EXTRACT_WEIGHT)
check("pre-sizing reserves image download and unpack on the bar before the pull starts", done_w == 20 * 2**20 and total_w == 30 * 2**20 + extract_share and done_w < total_w, f"{done_w}/{total_w}")
skipped_prog = a.Progress()
skipped_prog.samples = [(skipped_prog.started - 1, 0)]
skipped_prog.pulled(4 * 2**20, 10 * 2**20, skipped=4 * 2**20, extract_done=0, extract_total=extract_share)
done_s, total_s, rate_s = skipped_prog.snapshot()
check("skipped image layers advance the bar without counting as network speed", done_s == 4 * 2**20 and total_s == 10 * 2**20 + extract_share and rate_s == 0, f"{done_s}/{total_s}@{rate_s}")
skipped_prog.samples = [(a.time.time() - 1, 4 * 2**20)]
skipped_prog.pulled(4 * 2**20, 10 * 2**20, skipped=4 * 2**20, extract_done=extract_share // 2, extract_total=extract_share)
done_e, total_e, rate_e = skipped_prog.snapshot()
check("image unpacking advances the bar without reporting a fake network rate", done_e == 4 * 2**20 + extract_share // 2 and rate_e == 0, f"{done_e}/{total_e}@{rate_e}")

# Extraction fraction moves smoothly across layer commits and disk writes, capping below 1 while running.
f0 = a._extract_fraction(0, 10, 0, 1000)
f1 = a._extract_fraction(0, 10, 500, 1000)
f2 = a._extract_fraction(5, 10, 1250, 1000)
f3 = a._extract_fraction(10, 10, 10000, 1000)
check("extraction fraction rises smoothly with writes and layer commits", 0 == f0 < f1 < f2 < f3 <= 0.98, f"{f0}, {f1}, {f2}, {f3}")

# Temporary pull byte tracking stays monotonic even if Podman deletes finished blob files.
with tempfile.TemporaryDirectory() as td:
  seen = {}
  p1 = Path(td, "1")
  p1.write_bytes(b"a" * 100)
  b1 = a._track_dir_bytes(td, seen)
  p1.unlink()
  Path(td, "2").write_bytes(b"b" * 50)
  b2 = a._track_dir_bytes(td, seen)
check("pull temp byte tracking never drops when blobs are removed", b1 == 100 and b2 == 150, f"{b1} -> {b2}")

# ensure_image reads exact blob bytes from its private TMPDIR, tracks overlay commits, and cleans up.
with tempfile.TemporaryDirectory() as fake_overlay:
  a.clear_installing("puller")
  a.begin_installing("puller", {"name": "Puller"})
  pull_prog = a.Progress(rid="puller")
  pull_prog.expect_image(1024)
  seen_snapshots = []
  orig_pulled = pull_prog.pulled
  def record_pulled(got, total, skipped=0, extract_done=None, extract_total=None):
    seen_snapshots.append((got, total, skipped, extract_done, extract_total))
    orig_pulled(got, total, skipped=skipped, extract_done=extract_done, extract_total=extract_total)
  pull_prog.pulled = record_pulled
  fake_pull = (
    "import os, sys, time; "
    "tmp = os.environ['TMPDIR']; "
    "print('Copying blob aaaaaaaaaaaa [----] 0.0b / 512b', flush=True); "
    "open(os.path.join(tmp, '1'), 'wb').write(b'x' * 512); "
    "time.sleep(0.35); "
    "print('Copying blob bbbbbbbbbbbb skipped: already exists', flush=True); "
    "print('Copying blob aaaaaaaaaaaa done   | ', flush=True); "
    "os.mkdir(os.path.join(os.environ['FAKE_OVERLAY'], 'c' * 64)); "
    "time.sleep(0.35)"
  )
  real_popen = a.subprocess.Popen
  def fake_popen(argv, **kwargs):
    env = dict(kwargs.get("env") or {}, FAKE_OVERLAY=fake_overlay)
    kwargs["env"] = env
    return real_popen([sys.executable, "-c", fake_pull], **kwargs)
  with patch.object(a.subprocess, "run", return_value=SimpleNamespace(returncode=1)), \
       patch.object(a, "_podman_overlay_dir", return_value=fake_overlay), \
       patch.object(a.subprocess, "Popen", side_effect=fake_popen):
    a.ensure_image("ghcr.io/example/img@sha256:" + "d" * 64, pull_prog, expected_layers={"aaaaaaaaaaaa": 512, "bbbbbbbbbbbb": 512}, rid="puller")
  check("ensure_image reaches 100% of download and unpack on completion", seen_snapshots and seen_snapshots[-1][:3] == (1024.0, 1024.0, 512.0) and seen_snapshots[-1][3] == seen_snapshots[-1][4] and seen_snapshots[-1][4] > 0, repr(seen_snapshots[-3:]))
  check("ensure_image saw intermediate TMPDIR byte progress before PTY done", any(512 <= s[0] < 1024 for s in seen_snapshots) or any(s[3] and s[3] < s[4] for s in seen_snapshots), repr(seen_snapshots))
  check("ensure_image clears its temp dir after pulling", not list(Path(a.data_dir(), "staging").glob("podman-pull-*")))
  a.clear_installing("puller")

# ensure_image terminates podman and cleans its temp dir when cancelled mid-pull.
with tempfile.TemporaryDirectory() as fake_overlay:
  a.begin_installing("puller-cancel", {"name": "Puller Cancel"})
  cancel_ev = threading.Event()
  spawned_procs = []
  def slow_popen(argv, **kwargs):
    p = real_popen([sys.executable, "-c", "import time; time.sleep(30)"], **kwargs)
    spawned_procs.append(p)
    return p
  cancel_timer = threading.Timer(0.15, cancel_ev.set)
  cancel_timer.start()
  cancelled_ok = False
  t0 = time.monotonic()
  with patch.object(a.subprocess, "run", return_value=SimpleNamespace(returncode=1)), \
       patch.object(a, "_podman_overlay_dir", return_value=fake_overlay), \
       patch.object(a.subprocess, "Popen", side_effect=slow_popen):
    try:
      a.ensure_image("ghcr.io/example/img@sha256:" + "e" * 64, a.Progress(rid="puller-cancel"), expected_layers={"aaaaaaaaaaaa": 512}, rid="puller-cancel", cancel=cancel_ev)
    except a._Cancelled:
      cancelled_ok = True
    finally:
      cancel_timer.cancel()
  elapsed = time.monotonic() - t0
  child_terminated = len(spawned_procs) == 1 and spawned_procs[0].returncode is not None and spawned_procs[0].returncode < 0
  check("ensure_image stops promptly on cancel and cleans its temp dir", cancelled_ok and elapsed < 5.0 and child_terminated and not list(Path(a.data_dir(), "staging").glob("podman-pull-*")) and a.load_installing("puller-cancel").get("pull_tmp") == "", f"cancelled={cancelled_ok} elapsed={elapsed:.2f}s rc={spawned_procs[0].returncode if spawned_procs else None}")
  a.clear_installing("puller-cancel")

# A first setup on a card that other apps leave too little of stops before it downloads (#200).
for free_vram, held, present, sets_up in ((13.6, 0, None, False), (15.2, 0, None, True), (4.0, 11.5, None, True), (13.6, 0, {}, True)):
  with patch.object(a, "load_catalog", return_value=cat), patch.object(a, "machine_profile", return_value=card_profile), patch.object(a, "recipe_gpu", return_value=card_16), patch.object(a, "compatibility", return_value=(full_variant, "")), patch.object(a, "free_memory", return_value=(40.0, free_vram)), patch.object(a, "local_held_vram_gib", return_value=held), patch.object(a, "load_model", return_value=present), patch.object(a, "raise_gpu_memory"), patch.object(a, "Lock"), patch.object(a, "_use_setup", return_value=0) as setup, patch.object(a, "write_status"):
    if sets_up:
      a.cmd_use([rid])
    else:
      raises("a card without room for a new model is refused with what it has", lambda: a.cmd_use([rid]), "needs 15 GiB of GPU memory, and other apps leave 13.6 GiB")
    check(f"{free_vram} GiB free and {held} held {'sets up' if sets_up else 'stops before the download'}{'' if present is None else ' again'}", setup.called == sets_up)
  a.clear_installing(rid)

# _use_setup pulls the runtime image in parallel with missing weight downloads, and cancels the sibling on failure.
missing_file = [{"repo": "org/m", "revision": "a" * 40, "path": "model.gguf", "dest": "model.gguf", "size": 1024, "sha256": "c" * 64, "license": "mit"}]
barrier = threading.Barrier(2, timeout=3)
def par_materialize(rid_, files_, roles_, seed_, prog_, cancel=None, after=0):
  barrier.wait()
  return "a" * 16
def par_ensure_image(img_, prog_, expected_layers=None, rid=None, cancel=None):
  barrier.wait()
a.clear_installing(rid)
with patch.object(a, "load_catalog", return_value=cat), patch.object(a, "machine_profile", return_value=profile), patch.object(a, "compatibility", return_value=(variant, "")), patch.object(a, "load_model", return_value=None), patch.object(a, "preflight"), patch.object(a, "build_artifacts", return_value=(missing_file, {"model": "model.gguf"})), patch.object(a, "expected_image_layers", return_value={"aaaaaaaaaaaa": 512}), patch.object(a, "materialize", side_effect=par_materialize), patch.object(a, "ensure_image", side_effect=par_ensure_image), patch.object(a, "ensure_key", return_value="test-key"), patch.object(a, "unit_active", return_value=False), patch.object(a, "check_headroom", side_effect=a.LocalError(a.NOT_ENOUGH_MEMORY)), patch.object(a, "write_unit_files"), patch.object(a, "refresh_list_cache"), patch.object(a, "write_status"), patch.object(a, "prune_filesets"):
  check("_use_setup runs weight downloads and runtime image pull concurrently", a.cmd_use([rid]) == 0)
a.clear_installing(rid)

# An update drops the weights it replaced once the new setup runs, and keeps them when it doesn't start.
replaced = {"dest": "w/model.gguf", "size": 3, "sha256": hashlib.sha256(b"replaced").hexdigest()}
for fails in (True, False):
  plant(replaced, b"old")
  with patch.object(a, "load_catalog", return_value=cat), patch.object(a, "machine_profile", return_value=profile), patch.object(a, "compatibility", return_value=(variant, "")), patch.object(a, "load_model", return_value={"files": [replaced]}), patch.object(a, "known_models", return_value=[]), patch.object(a, "preflight"), patch.object(a, "build_artifacts", return_value=(missing_file, {"model": "w/model.gguf"})), patch.object(a, "materialize", return_value="a" * 16), patch.object(a, "ensure_image"), patch.object(a, "ensure_key", return_value="test-key"), patch.object(a, "activate", side_effect=a.LocalError("no start") if fails else lambda manifest, *_, **__: manifest.update(observed={"load_seconds": 1})), patch.object(a, "memory_used_gib", return_value=1), patch.object(a, "save_model"), patch.object(a, "prune_filesets"), patch.object(a, "prune_image"), patch.object(a, "refresh_list_cache"), patch.object(a, "write_status"):
    if fails:
      raises("an update that doesn't start fails", lambda: a.cmd_use([rid]), "no start")
    else:
      a.cmd_use([rid])
  check(f"an update {'that fails keeps' if fails else 'drops'} the weights it replaces", os.path.exists(a.blob_path(replaced)) == fails)

# Setting up a model whose runtime prepares files asks for their room before the download, less what an earlier try wrote.
prep_rt_id = cat.recipes[rid]["runtime"]
prep_recipe_rt = dict(cat.runtimes[prep_rt_id], prepare={"command": ["/opt/prepare"], "gib": 3})
for layers, how in (({"aaaaaaaaaaaa": 512}, "beside the image pull"), (None, "before the image pull")):
  for wrote in (0, 1024):
    prep_part = Path(a.rank_dir(rid, a.fileset_id(missing_file), 0, runtime=prep_recipe_rt))
    if wrote:
      prep_part.mkdir(parents=True, exist_ok=True)
      (prep_part / "table").write_bytes(b"x" * wrote)
    with patch.dict(cat.runtimes, {prep_rt_id: prep_recipe_rt}), patch.object(a, "load_catalog", return_value=cat), patch.object(a, "machine_profile", return_value=profile), patch.object(a, "compatibility", return_value=(variant, "")), patch.object(a, "load_model", return_value=None), patch.object(a, "preflight"), patch.object(a, "build_artifacts", return_value=(missing_file, {"model": "model.gguf"})), patch.object(a, "expected_image_layers", return_value=layers), patch.object(a, "ensure_image"), patch.object(a, "write_status"), patch.object(a, "materialize", side_effect=a.LocalError("stop here")) as asked:
      raises(f"setup reaches the download {how}, {wrote} bytes prepared", lambda: a.cmd_use([rid]), "stop here")
    check(f"the download {how} leaves room to prepare, {wrote} bytes prepared", asked.call_args.kwargs.get("after") == 3 * 2**30 - wrote, repr(asked.call_args))
    a.clear_installing(rid)
  shutil.rmtree(prep_part)

# If weights fail during a parallel setup, the runtime image pull is cancelled and the weights error surfaces.
img_saw_cancel = threading.Event()
def fail_weights(rid_, files_, roles_, seed_, prog_, cancel=None, after=0):
  raise a.LocalError("HF exploded")
def wait_cancel_img(img_, prog_, expected_layers=None, rid=None, cancel=None):
  if cancel and cancel.wait(3):
    img_saw_cancel.set()
    raise a._Cancelled()
with patch.object(a, "load_catalog", return_value=cat), patch.object(a, "machine_profile", return_value=profile), patch.object(a, "compatibility", return_value=(variant, "")), patch.object(a, "load_model", return_value=None), patch.object(a, "preflight"), patch.object(a, "build_artifacts", return_value=(missing_file, {"model": "model.gguf"})), patch.object(a, "expected_image_layers", return_value={"aaaaaaaaaaaa": 512}), patch.object(a, "materialize", side_effect=fail_weights), patch.object(a, "ensure_image", side_effect=wait_cancel_img), patch.object(a, "write_status"):
  raises("parallel setup surfaces weights error when weights fail", lambda: a.cmd_use([rid]), "HF exploded")
check("parallel setup cancels image pull when weights fail", img_saw_cancel.is_set())
a.clear_installing(rid)

# If the image pull fails during a parallel setup, weights are cancelled and the pull error surfaces.
weights_saw_cancel = threading.Event()
def wait_cancel_weights(rid_, files_, roles_, seed_, prog_, cancel=None, after=0):
  if cancel and cancel.wait(3):
    weights_saw_cancel.set()
    raise a._Cancelled()
  return "a" * 16
def fail_img(img_, prog_, expected_layers=None, rid=None, cancel=None):
  raise a.LocalError("GHCR exploded")
with patch.object(a, "load_catalog", return_value=cat), patch.object(a, "machine_profile", return_value=profile), patch.object(a, "compatibility", return_value=(variant, "")), patch.object(a, "load_model", return_value=None), patch.object(a, "preflight"), patch.object(a, "build_artifacts", return_value=(missing_file, {"model": "model.gguf"})), patch.object(a, "expected_image_layers", return_value={"aaaaaaaaaaaa": 512}), patch.object(a, "materialize", side_effect=wait_cancel_weights), patch.object(a, "ensure_image", side_effect=fail_img), patch.object(a, "write_status"):
  raises("parallel setup surfaces image pull error when pull fails", lambda: a.cmd_use([rid]), "GHCR exploded")
check("parallel setup cancels weight downloads when image pull fails", weights_saw_cancel.is_set())
a.clear_installing(rid)

# Concurrent update_installing calls preserve distinct fields.
a.begin_installing("racy", {"name": "Racy"})
t1 = threading.Thread(target=lambda: [a.update_installing("racy", partials=["a.part"]) for _ in range(25)])
t2 = threading.Thread(target=lambda: [a.update_installing("racy", pull_tmp="podman-pull-x") for _ in range(25)])
t1.start(); t2.start(); t1.join(); t2.join()
racy = a.load_installing("racy")
check("concurrent update_installing preserves distinct fields", racy.get("partials") == ["a.part"] and racy.get("pull_tmp") == "podman-pull-x", repr(racy))
a.clear_installing("racy")

# A new attempt replaces a failed setup's record rather than inheriting it.
a.begin_installing("retried", {"name": "Retried"})
a.fail_installing("retried", "Download failed")
check("a failed setup can be set up again", a.installing_idle("retried"))
a.begin_installing("retried", {"name": "Retried"})
fresh_record = a.load_installing("retried")
check("a retry starts without the old failure", fresh_record["phase"] == "waiting" and fresh_record["error"] == "")
check("a setup under way isn't replaced", not a.installing_idle("retried"))
a.clear_installing("retried")

# Cancelling stops a model its setup already started and drops only its own partial downloads.
staging = Path(a.data_dir(), "staging")
staging.mkdir(parents=True, exist_ok=True)

# A setup that a crash or reboot ended reads as failed, even once another program has its pid (#198, #219).
orphan_pull = staging / "podman-pull-orphan"
orphan_pull.mkdir()
unit_state = lambda code: patch.object(a, "systemctl", return_value=SimpleNamespace(returncode=code, stdout=""))
a.begin_installing("cut-off", {"name": "Cut Off"})
a.update_installing("cut-off", phase="downloading", done_bytes=5, rate_bytes_s=4, partials=["a.part"], pull_tmp=orphan_pull.name)
with unit_state(3):
  check("a setup under way in this process is not interrupted", a.load_installing("cut-off")["phase"] == "downloading")
cut_off = json.loads(Path(a.installing_path("cut-off")).read_text())
a.write_atomic(a.installing_path("cut-off"), json.dumps(dict(cut_off, pid=os.getppid())))
with unit_state(0):
  check("a detached setup is under way while its unit runs", a.load_installing("cut-off")["phase"] == "downloading")
with unit_state(3):
  interrupted = a.load_installing("cut-off")
  check("a setup whose process and unit are gone reads as interrupted, at its progress",
        (interrupted["phase"], interrupted["error"], interrupted["done_bytes"], interrupted["rate_bytes_s"]) == ("failed", "Download interrupted", 5, 0), repr(interrupted))
  with patch.object(a, "load_catalog", return_value=cat), patch.object(a, "machine_profile", return_value=profile), patch.object(a, "known_models", return_value=[]), \
       patch.object(a, "say") as said:
    a.cmd_status([])
  check("status says a setup was interrupted", any("Cut Off): setup failed: Download interrupted" in call.args[0] for call in said.call_args_list), repr(said.call_args_list))
  a.write_atomic(a.updating_path("cut-off"), f"{os.getppid()}\n")
  check("an update whose process and unit are gone is over", not a.updating("cut-off"))
  os.unlink(a.updating_path("cut-off"))
  a.begin_installing("cut-off", {"name": "Cut Off"})
retried = a.load_installing("cut-off")
check("a retry starts over, keeping only what remove needs to clean up",
      retried["phase"] == "waiting" and retried["done_bytes"] == 0 and retried["partials"] == ["a.part"] and not orphan_pull.exists(), repr(retried))
a.clear_installing("cut-off")

mine, other = "a" * 64 + ".part", "b" * 64 + ".part"
(staging / mine).write_bytes(b"x" * 10)
(staging / other).write_bytes(b"y" * 10)
pull_dir = staging / "podman-pull-cancelled"
pull_dir.mkdir(exist_ok=True)
(pull_dir / "1").write_bytes(b"z" * 12)
a.begin_installing("cancelled", {"name": "Cancelled"})
a.update_installing("cancelled", partials=[mine, "../escape.part"], pull_tmp=pull_dir.name)
with patch.object(a, "systemctl", return_value=SimpleNamespace(returncode=0, stdout="")) as stop, patch.object(a, "known_models", return_value=[]), patch.object(a, "write_unit_files"), patch.object(a, "refresh_list_cache"), patch.object(a, "write_status"):
  a.cmd_remove(["cancelled"])
check("cancelling a setup stops its model service", ("stop", a.unit_name("cancelled")) in [call.args for call in stop.call_args_list])
check("cancelling a setup drops only its own partial downloads and pull temp dir", not (staging / mine).exists() and (staging / other).exists() and not pull_dir.exists())

# Cancelling a background update on an installed model also cleans up its pull temp dir.
upd_pull = staging / "podman-pull-update"
upd_pull.mkdir(exist_ok=True)
(upd_pull / "1").write_bytes(b"u" * 16)
a.save_model({"schema": 1, "recipe_id": "updating-model", "files": [], "recipe": {}, "runtime": {}, "variant": {}, "image": ""}, started=False)
a.begin_installing("updating-model", {"name": "Updating"})
a.update_installing("updating-model", pull_tmp=upd_pull.name)
with patch.object(a, "systemctl", return_value=SimpleNamespace(returncode=0, stdout="")), patch.object(a, "unit_active", return_value=False), patch.object(a, "known_models", return_value=[]), patch.object(a, "write_unit_files"), patch.object(a, "refresh_list_cache"), patch.object(a, "write_status"), patch.object(a, "_remove_files", return_value=(0, [])):
  a.cmd_remove(["updating-model"])
check("removing a model with a cancelled background update drops its pull temp dir", not upd_pull.exists() and a.load_installing("updating-model") is None)

# --detach hands the setup to a transient user unit and returns.
a.clear_installing(rid)
with patch.object(a, "systemctl", return_value=SimpleNamespace(returncode=3)), patch.object(a, "load_model", return_value=None), patch.object(a.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")) as run:
  check("a detached setup returns at once", a.detach_use(rid, SimpleNamespace(ctx=8192, gpu=None, seed=None), cat.recipes[rid]) == 0)
  argv = run.call_args.args[0]
check("a detached setup runs use in its own user unit", argv[:3] == ["systemd-run", "--user", "--collect"] and f"--unit={a.install_unit(rid)}" in argv and argv[-4:-2] == ["use", rid] and argv[-2:] == ["--ctx", "8192"], " ".join(argv))
check("a detached setup is listed before its unit starts", a.load_installing(rid)["phase"] == "waiting")
a.clear_installing(rid)
with patch.dict(os.environ, {"HF_TOKEN": "hf_secret_value", "OMARCHY_LOCAL_AI_CATALOG": "relative/catalog"}), patch.object(a, "systemctl", return_value=SimpleNamespace(returncode=3)), patch.object(a, "load_model", return_value=None), patch.object(a.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")) as run:
  a.detach_use(rid, SimpleNamespace(ctx=None, gpu=None, seed=None), cat.recipes[rid])
  argv, env = run.call_args.args[0], run.call_args.kwargs["env"]
check("a detached setup never puts the token on a command line", not any("hf_secret_value" in arg for arg in argv) and "--setenv=HF_TOKEN" in argv and env["HF_TOKEN"] == "hf_secret_value")
check("a detached setup gets the catalog as an absolute path", env["OMARCHY_LOCAL_AI_CATALOG"] == os.path.abspath("relative/catalog"))
a.clear_installing(rid)
detach_cat = SimpleNamespace(
  recipes={"big-vid": dict(kind="video", runtime="amd-rt", hardware=[{"gpu": "amd-gfx1103", "ram_class": 64, "measured": "m.toml"}], variant=[{"ctx": 4096, "peak_ram_gib": 38, "peak_gpu_gib": 38}])},
  runtimes={"amd-rt": {"gpus": ["amd"]}},
  best={"class": [{"gpu": "amd-gfx1103", "ram_class": 64, "recipes": ["big-vid"], "videos": ["big-vid"]}]},
)
detach_prof = {"platform": "x86", "ram_gib": 64, "ram_class": 64, "gpus": [
  {"vendor": "amd", "family": "amd-gfx1103", "render_node": "/dev/dri/renderD128", "unified": True, "memory_gib": 54.4},
  {"vendor": "amd", "family": "amd-gfx1100", "render_node": "/dev/dri/renderD129", "unified": False, "memory_gib": 24.0},
]}
with patch.object(a, "load_catalog", return_value=detach_cat), patch.object(a, "machine_profile", return_value=detach_prof), \
     patch.object(a, "load_measurement", return_value={}), patch.object(a, "raise_gpu_memory"), \
     patch.object(a, "systemctl", return_value=SimpleNamespace(returncode=3)), patch.object(a, "load_model", return_value=None), \
     patch.object(a.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")) as run:
  a.cmd_use(["best", "video", "--detach"])
  argv = run.call_args.args[0]
check("use best --detach preserves the resolved GPU and variant context",
      ["use", "big-vid", "--ctx", "4096", "--gpu", "amd-gfx1103"] == argv[-6:], " ".join(argv))
a.clear_installing("big-vid")

# Refresh shares one catalog/profile across both caches.
with patch.object(a, "load_catalog", return_value=cat) as load, patch.object(a, "machine_profile", return_value=profile) as machine, patch.object(a, "known_models", return_value=[]), patch.object(a, "running_models", return_value=set()):
  a.cmd_refresh(["--quiet"])
  check("refresh loads catalog and machine profile once", load.call_count == machine.call_count == 1)

# ---- tailnet sharing

ts_status = {
  "BackendState": "Running",
  "Self": {"DNSName": "me.tail.ts.net.", "OS": "linux", "Online": True},
  "Peer": {
    "a": {"DNSName": "box.tail.ts.net.", "OS": "linux", "Online": True},
    "b": {"DNSName": "away.tail.ts.net.", "OS": "linux", "Online": False},
    "c": {"DNSName": "phone.tail.ts.net.", "OS": "android", "Online": True},
    "d": {"DNSName": "plain.tail.ts.net.", "OS": "linux", "Online": True},
    "e": {"DNSName": "flaky.tail.ts.net.", "OS": "linux", "Online": True},
  },
}
listing = {"schema": 1, "host": "box", "dns": "box.tail.ts.net", "ram_total_gib": 121.9, "models": [
  {"recipe": "big-model", "name": "Big\x1b[31m Model", "vendor": "qwen", "architecture": "moe", "ctx": 262144, "max_tokens": 10 ** 9, "input": ["text", "image", "audio"], "unit": "active",
   "observed": {"ram_used_gib": 80, "evil": "x"}, "since_ms": None, "decode_tok_s": 40},
  {"recipe": "../escape", "name": "bad"},
  {"recipe": "odd-state", "unit": "rebooting", "architecture": "<b>moe</b>"},
]}
clean = a.clean_listing(listing, "box.tail.ts.net")
check("a peer's listing keeps only recipe ids it can put in a path", [m["recipe"] for m in clean["models"]] == ["big-model", "odd-state"])
check("a peer's listing loses control characters and unknown inputs", clean["models"][0]["name"] == "Big[31m Model" and clean["models"][0]["input"] == ["text", "image"])
check("a peer's listing keeps only known states and measurements", clean["models"][1]["unit"] == "inactive" and "evil" not in clean["models"][0]["observed"])
check("a peer's listing keeps a known architecture and drops any other", clean["models"][0]["architecture"] == "moe" and clean["models"][1]["architecture"] == "")
check("a peer's reply cap is kept within its context, and a missing one is the default",
      clean["models"][0]["max_tokens"] == 262144 and clean["models"][1]["max_tokens"] == a.DEFAULT_MAX_OUTPUT_TOKENS)
raises("a listing of another schema is refused", lambda: a.clean_listing({"schema": 2, "models": []}, "box"), "Not an Omarchy")
check("a number too big for a float is no number", a._number(10 ** 400) is None)
class Huge:
  status = 200
  def __enter__(self): return self
  def __exit__(self, *args): return False
  def read(self, size=-1):
    return (b'{"schema": 1, "models": [' + b" " * (2 * a.HTTP_MAX_BYTES))[:size if size >= 0 else None]
with patch.object(a.urllib.request, "urlopen", return_value=Huge()):
  state, huge, _ = a.fetch_listing("big.tail.ts.net")
check("a peer's oversized listing is read only up to the cap and left unreachable", state == "unreachable" and huge is None)
with patch.object(a, "http_status", return_value=(200, b"[" * 100000 + b"]" * 100000)):
  state, deep, _ = a.fetch_listing("deep.tail.ts.net")
check("a peer's deeply nested listing leaves only that peer unreachable", state == "unreachable" and deep is None)
with patch.object(a.urllib.request, "urlopen", side_effect=__import__("http.client").client.BadStatusLine("garbage")):
  state, bad, _ = a.fetch_listing("bad.tail.ts.net")
check("a peer's malformed HTTP answer leaves only that peer unreachable", state == "unreachable" and bad is None)

answers = {
  "box.tail.ts.net": ("online", clean, ""),
  "plain.tail.ts.net": ("not_sharing", None, ""),
  "flaky.tail.ts.net": ("unreachable", None, "HTTP 502"),
}
previous = {"hosts": {
  "away": {"host": "away", "dns": "away.tail.ts.net", "last_seen_ms": 1_000_000, "ram_total_gib": 64},
  "flaky": {"host": "flaky", "dns": "flaky.tail.ts.net", "last_seen_ms": 900_000},
  "gone": {"host": "gone", "dns": "gone.tail.ts.net", "last_seen_ms": 2_000_000 - a.FORGET_UNPAIRED_MS},
}, "models": {
  "away/small-model": {"id": "away/small-model", "host": "away", "recipe": "small-model", "name": "Small", "unit": "active", "since_ms": 5},
  "flaky/mid-model": {"id": "flaky/mid-model", "host": "flaky", "recipe": "mid-model", "name": "Mid", "unit": "active"},
  "gone/old-model": {"id": "gone/old-model", "host": "gone", "recipe": "old-model", "unit": "active"},
}}
now = 2_000_000
with patch.object(a, "tailscale_status", return_value=ts_status), patch.object(a, "fetch_listing", side_effect=lambda dns, key=None, gateway=False: answers[dns]):
  net = a.survey_network(previous, now=now)
check("the survey lists a sharing peer's models by host/recipe", net["models"]["box/big-model"]["endpoint"] == "https://box.tail.ts.net/local-ai/big-model/v1" and net["models"]["box/big-model"]["offline"] == "")
check("a model its host has stopped is left off the list", "box/odd-state" not in net["models"])
check("the survey skips this machine, phones and peers sharing nothing", set(net["hosts"]) == {"box", "away", "flaky"})
check("sharing needs HTTPS certificates on the tailnet", net["can_share"] is False)
with patch.object(a, "tailscale_status", return_value={**ts_status, "CertDomains": ["me.tail.ts.net"]}), patch.object(a, "fetch_listing", side_effect=lambda dns, key=None, gateway=False: answers[dns]):
  check("a tailnet with MagicDNS and HTTPS can share", a.survey_network(previous, now=now)["can_share"] is True)
check("a host that went offline keeps its models, marked offline", net["models"]["away/small-model"]["offline"] == "offline" and net["models"]["away/small-model"]["unit"] == "inactive" and net["hosts"]["away"]["state"] == "offline")
check("an online host that stopped answering is marked unreachable", net["models"]["flaky/mid-model"]["offline"] == "unreachable" and net["hosts"]["flaky"]["error"] == "HTTP 502")
check("offline hosts keep their last-seen time", net["hosts"]["away"]["last_seen_ms"] == 1_000_000 and net["hosts"]["box"]["last_seen_ms"] == now)
check("an unpaired host unseen for a week is dropped", "gone/old-model" not in net["models"])
with patch.object(a, "tailscale_status", return_value=ts_status), patch.object(a, "fetch_listing", side_effect=lambda dns, key=None, gateway=False: answers[dns]):
  later = a.survey_network(net, now=now + a.FORGET_UNPAIRED_MS)
check("an unpaired offline host is forgotten after a week", "away/small-model" not in later["models"] and "box/big-model" in later["models"])

# Pairing records survive; a paired host stays listed however long it's away.
a.ensure_dir(a.remotes_dir(), 0o700)
a.write_atomic(a.remote_key_path("away"), "k" * 32, mode=0o600)
a.write_atomic(os.path.join(a.remotes_dir(), "away.json"), json.dumps({"host": "away", "dns": "away.tail.ts.net", "ssh": "away"}))
with patch.object(a, "tailscale_status", return_value=ts_status), patch.object(a, "fetch_listing", side_effect=lambda dns, key=None, gateway=False: answers[dns]):
  later = a.survey_network(net, now=now + 10 * a.FORGET_UNPAIRED_MS)
check("a paired offline host keeps its models however long it's away", later["models"]["away/small-model"]["paired"] and later["models"]["away/small-model"]["offline"] == "offline")
with patch.object(a, "tailscale_status", return_value=None), patch.object(a, "fetch_listing") as fetch:
  alone = a.survey_network(net, now=now)
check("without tailscaled, paired hosts show offline and nothing is fetched", not fetch.called and alone["models"]["away/small-model"]["offline"] == "offline" and not alone["tailnet"])
with patch.object(a, "tailscale_status", return_value=None), patch.object(a, "fetch_listing") as fetch:
  blind = a.survey_network(previous, now=now)
check("without tailscaled, an unpaired host seen this week stays, offline", blind["models"].get("flaky/mid-model", {}).get("offline") == "offline" and "gone/old-model" not in blind["models"], repr(sorted(blind["models"])))
a.write_atomic(a.network_path(), json.dumps(later))
with patch.object(a, "tailscale_status", return_value=ts_status), patch.object(a, "fetch_listing", side_effect=lambda dns, key=None, gateway=False: answers[dns]):
  a.cmd_forget(["away"])
forgotten = a.load_network()
check("forgetting a host drops its key and its models at once", not os.path.exists(a.remote_key_path("away")) and "away/small-model" not in forgotten["models"] and "box/big-model" in forgotten["models"])

# Pairing is per model: a host's key connects only the models it names.
def pair_away(**record):
  a.write_atomic(a.remote_key_path("away"), "k" * 32, mode=0o600)
  a.write_atomic(os.path.join(a.remotes_dir(), "away.json"), json.dumps({"host": "away", "dns": "away.tail.ts.net", "ssh": "away", **record}))
def away_paired():
  with patch.object(a, "tailscale_status", return_value=ts_status), patch.object(a, "fetch_listing", side_effect=lambda dns, key=None, gateway=False: answers[dns]):
    return {mid: m["paired"] for mid, m in a.survey_network(later, now=now)["models"].items() if m["host"] == "away"}
pair_away()
check("a host paired whole connects every model it shares", away_paired() == {"away/small-model": True})
pair_away(models=["other-model"])
check("a host paired for one model leaves its others unpaired", away_paired() == {"away/small-model": False})
raises("a model that isn't connected can't be used", lambda: a.resolve_remote("away/small-model"), "isn't paired")
a.write_atomic(a.network_path(), json.dumps(later))
with patch.object(a.subprocess, "run", side_effect=AssertionError("no SSH")), patch.object(a, "tailscale_status", return_value=ts_status), patch.object(a, "fetch_listing", side_effect=lambda dns, key=None, gateway=False: answers[dns]):
  a.cmd_pair(["away.tail.ts.net", "small-model"])
check("pairing another model of a paired host needs no SSH", a.load_remotes()["away"]["models"] == ["other-model", "small-model"] and away_paired() == {"away/small-model": True})
with patch.object(a, "tailscale_status", return_value=ts_status), patch.object(a, "fetch_listing", side_effect=lambda dns, key=None, gateway=False: answers[dns]):
  a.cmd_forget(["away/small-model"])
check("disconnecting a model keeps the host's others and its key", a.load_remotes()["away"]["models"] == ["other-model"] and os.path.exists(a.remote_key_path("away")) and a.load_network()["models"]["away/small-model"]["paired"] is False)
with patch.object(a, "tailscale_status", return_value=ts_status), patch.object(a, "fetch_listing", side_effect=lambda dns, key=None, gateway=False: answers[dns]):
  a.cmd_forget(["away/small-model"])
check("disconnecting a model that isn't connected leaves the host paired", a.load_remotes()["away"]["models"] == ["other-model"])
# A host paired whole: disconnecting one model needs no list of the others,
# so a model it shares later, or an empty survey, can't disconnect more.
pair_away()
a.write_atomic(a.network_path(), json.dumps({"hosts": {}, "models": {}}))
with patch.object(a, "tailscale_status", return_value=None), patch.object(a, "fetch_listing"):
  a.cmd_forget(["away/small-model"])
whole = a.load_remotes()["away"]
check("disconnecting a model of a host paired whole keeps the key and every other model, even with no survey",
      os.path.exists(a.remote_key_path("away")) and not a.connected(whole, "small-model") and a.connected(whole, "new-model"))
a.write_atomic(a.network_path(), json.dumps(later))
with patch.object(a.subprocess, "run", side_effect=AssertionError("no SSH")), patch.object(a, "tailscale_status", return_value=ts_status), patch.object(a, "fetch_listing", side_effect=lambda dns, key=None, gateway=False: answers[dns]):
  a.cmd_pair(["away", "small-model"])
check("pairing it again reconnects it", a.connected(a.load_remotes()["away"], "small-model"))
pair_away(models=["small-model"])
with patch.object(a, "tailscale_status", return_value=ts_status), patch.object(a, "fetch_listing", side_effect=lambda dns, key=None, gateway=False: answers[dns]):
  a.cmd_forget(["away/small-model"])
check("disconnecting the only model of a one-at-a-time pairing unpairs the host", "away" not in a.load_remotes() and not os.path.exists(a.remote_key_path("away")))

# The same host reached by another SSH name keeps what it connects.
pair_away(models=["other-model"])
export = json.dumps({"host": "away", "dns": "away.tail.ts.net", "key": "n" * 32})
with patch.object(a.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, export + "\n", "")), patch.object(a, "tailscale_status", return_value=ts_status), patch.object(a, "fetch_listing", side_effect=lambda dns, key=None, gateway=False: answers[dns]):
  a.cmd_pair(["alice@away", "small-model"])
again = a.load_remotes()["away"]
check("pairing a host again under another name adds to its models", again["models"] == ["other-model", "small-model"] and again["ssh"] == "alice@away")
# sshd answering but refusing every key isn't sshd being off: an agent left
# unstarted offers no key at all.
with patch.object(a.subprocess, "run", return_value=subprocess.CompletedProcess([], 255, "", "alice@new: Permission denied (publickey).\n")):
  raises("pairing with a host that refuses this machine's keys points at the SSH agent", lambda: a.cmd_pair(["alice@new"]), "SSH agent")
  # The panel shows the first line alone, so it names the machine short.
  raises("a pairing error's first line names the machine without user or domain", lambda: a.cmd_pair(["alice@new.tail1234.ts.net"]), "new refused this machine's SSH keys\n")
check("an address stays whole as a machine's name", a.short_host("dhh@100.90.162.80") == "100.90.162.80")
# The local models panel pairs with no terminal (stdin here is the test script), so
# ssh must ask nothing: a prompt would wait forever. A new host's key is taken.
with patch.object(a.subprocess, "run", return_value=subprocess.CompletedProcess([], 255, "", "Host key verification failed.\n")) as run:
  raises("pairing with a host whose key changed says how to forget the old one, by host alone", lambda: a.cmd_pair(["alice@new.tail1234.ts.net"]), "ssh-keygen -R new.tail1234.ts.net")
check("pairing without a terminal asks ssh for no prompts and takes a new host's key", {"BatchMode=yes", "StrictHostKeyChecking=accept-new"} <= set(run.call_args[0][0]), repr(run.call_args[0][0]))
a.write_atomic(a.remote_key_path("away"), "k" * 32, mode=0o600)
a.write_atomic(os.path.join(a.remotes_dir(), "away.json"), json.dumps({"host": "away", "dns": "away.tail.ts.net", "ssh": "away"}))
raises("a network model is named host/recipe", lambda: a.split_remote_id("box/../x"), "host/recipe")
raises("an SSH target can't smuggle options", lambda: a.ssh_command({"ssh": "-oProxyCommand=x", "dns": ""}, "share", "--export"), "Not an SSH target")
check("remote commands run the engine by its own command, quoted", a.ssh_command({"ssh": "box", "dns": "box.tail.ts.net"}, "share", "--export")[-2:] == ["box", "omarchy-local-ai share --export"])

# A key goes to the address it's asked for and never on to wherever a
# redirect points: a real server on loopback says which paths saw it.
import http.server
import threading
seen_auth = {}
class Redirecting(http.server.BaseHTTPRequestHandler):
  def log_message(self, *args): pass
  def do_GET(self):
    seen_auth[self.path] = self.headers.get("Authorization")
    if self.path == "/a":
      self.send_response(302)
      self.send_header("Location", "/b")
      self.send_header("Content-Length", "0")
      self.end_headers()
    else:
      self.send_response(200)
      self.send_header("Content-Length", "2")
      self.end_headers()
      self.wfile.write(b"{}")
server = http.server.HTTPServer(("127.0.0.1", 0), Redirecting)
threading.Thread(target=server.serve_forever, daemon=True).start()
a.http_status(f"http://127.0.0.1:{server.server_port}/a", key="g" * 32)
server.shutdown()
check("a key is sent to the address asked and never on to a redirect", seen_auth == {"/a": "Bearer " + "g" * 32, "/b": None}, repr(seen_auth))

# A gateway: a server that isn't an Omarchy machine but serves the listing and
# the models at its own https address, behind keys it issues. Pairing asks for
# the key on standard input (a terminal hides it), checks it against the
# listing and needs no SSH.
gateway_key = "g" * 32
def gateway_fetch(dns, key=None, gateway=False):
  if dns != "models.example.com":
    return answers.get(dns, ("unreachable", None, "no such host"))
  return ("online", clean, "") if key == gateway_key else ("unreachable", None, "HTTP 401")
def pair_gateway(argv, key=gateway_key, status=ts_status, fetch=gateway_fetch, tty=False):
  stdin = io.StringIO(key + "\n" if key is not None else "")
  stdin.isatty = lambda: tty
  with patch.object(a.sys, "stdin", stdin), patch.object(a.subprocess, "run", side_effect=AssertionError("no SSH")), \
       patch("getpass.getpass", return_value=key) as asked, \
       patch.object(a, "tailscale_status", return_value=status), patch.object(a, "fetch_listing", side_effect=fetch) as fetched:
    a.cmd_pair(argv)
  return fetched, asked
for name, url in (("a path", "https://models.example.com/v1"), ("a port", "https://models.example.com:8443"), ("a bad port", "https://models.example.com:xyz"),
                  ("a user", "https://me@models.example.com"), ("a password", "https://:pw@models.example.com"), ("an address", "https://192.168.1.10"),
                  ("no domain", "https://models"), ("a query", "https://models.example.com/?x=1")):
  raises(f"a gateway is paired by its name alone, not {name}", lambda: pair_gateway([url]), "its name alone")
raises("a gateway can't take a tailnet machine's name", lambda: pair_gateway(["https://box.example.com"]), "already a machine's name")
raises("a gateway can't take this machine's name", lambda: pair_gateway(["https://me.example.com"]), "already a machine's name")
a.write_atomic(a.remote_key_path("ssh-paired"), "s" * 32, mode=0o600)
a.write_atomic(os.path.join(a.remotes_dir(), "ssh-paired.json"), json.dumps({"host": "ssh-paired", "dns": "ssh-paired.tail.ts.net", "ssh": "ssh-paired"}))
raises("a gateway can't take an SSH pairing's name, even without tailscaled", lambda: pair_gateway(["https://ssh-paired.example.com"], status=None), "already a machine's name")
check("a gateway refused over an SSH pairing's name leaves its key", a._read(a.remote_key_path("ssh-paired")) == "s" * 32)
with patch.object(a, "tailscale_status", return_value=None), patch.object(a, "fetch_listing"):
  a.cmd_forget(["ssh-paired"])
fetch = MagicMock(side_effect=gateway_fetch)
for name, key in (("a key that isn't one", "short"), ("a key with a space inside", "k" * 20 + " " + "k" * 20), ("a key with a control character", "k" * 20 + "\x1b" + "k" * 20),
                  ("a key too long for a header", "k" * 4097)):
  raises(f"{name} is refused before the gateway is asked", lambda: pair_gateway(["https://models.example.com"], key=key, fetch=fetch), "Not a key")
check("nothing reaches the gateway before the key is one", not fetch.called)
jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJvbWFyY2h5In0.c2lnbmF0dXJlK2J5dGVzL2hlcmU="
fetched, _ = pair_gateway(["https://models.example.com"], key=jwt, fetch=lambda dns, key=None, gateway=False: ("online", clean, "") if key == jwt else ("unreachable", None, "HTTP 401"))
check("a gateway's key may be any bearer token, a JWT with dots, + and / and = included", a._read(a.remote_key_path("models")) == jwt and fetched.call_args_list[0].args == ("models.example.com", jwt))
with patch.object(a, "tailscale_status", return_value=None), patch.object(a, "fetch_listing"):
  a.cmd_forget(["models"])
# A gateway that checks no key pairs without one: its listing is asked for
# without a key, and agents get a placeholder, as OpenAI clients want one.
open_fetch = lambda dns, key=None, gateway=False: ("online", clean, "") if key is None else ("unreachable", None, "unexpected key")
raises("a gateway that needs a key says so when none is given, and how to pair it again", lambda: pair_gateway(["https://models.example.com"], key=""), "models needs a key\nAsk for one from whoever runs models.example.com, then: omarchy models pair https://models.example.com")
for name, key in (("Enter", ""), ("no line at all", None)):
  fetched, _ = pair_gateway(["https://models.example.com"], key=key, fetch=open_fetch, tty=key is not None)
  keyless = a.load_remotes()["models"]
  check(f"a gateway that needs no key pairs with {name}", keyless["keyless"] is True and a._read(a.remote_key_path("models")) == a.KEYLESS
        and fetched.call_args_list[0].args == ("models.example.com", None))
with patch.object(a, "tailscale_status", return_value=None), patch.object(a, "fetch_listing", side_effect=open_fetch) as fetch:
  a.survey_network({"hosts": {}, "models": {}}, now=now)
check("a keyless gateway's listing is asked for without a key", [call.args for call in fetch.call_args_list] == [("models.example.com", None)])
with patch.object(a, "tailscale_status", return_value=None), patch.object(a, "http_status", return_value=(0, b"<urlopen error [Errno 111] Connection refused>")):
  down = a.survey_network({"hosts": {}, "models": {"models/big-model": a.remote_record("models", "models.example.com", clean["models"][0], True, None, now)}}, now=now + 2)
check("a keyless gateway that's down keeps its models' lines too", down["models"].get("models/big-model", {}).get("offline") == "unreachable" and down["hosts"].get("models", {}).get("state") == "unreachable", repr(down["hosts"]))
pair_gateway(["https://models.example.com"])
check("pairing it again with a key makes it keyed", "keyless" not in a.load_remotes()["models"] and a._read(a.remote_key_path("models")) == gateway_key)
with patch.object(a, "tailscale_status", return_value=None), patch.object(a, "fetch_listing"):
  a.cmd_forget(["models"])
raises("a key the gateway refuses is said so, with what to do", lambda: pair_gateway(["https://models.example.com"], key="w" * 32), "models refused the key\nAsk for another key")
raises("a key the gateway forbids is said so too", lambda: pair_gateway(["https://models.example.com"], fetch=lambda dns, key=None, gateway=False: ("unreachable", None, "HTTP 403")), "models refused the key")
raises("a gateway that's down is said so", lambda: pair_gateway(["https://models.example.com"], fetch=lambda dns, key=None, gateway=False: ("unreachable", None, "Connection refused")), "Can't reach models: Connection refused")
check("a refused key leaves nothing stored", "models" not in a.load_remotes() and not os.path.exists(a.remote_key_path("models")))
fetched, asked = pair_gateway(["https://models.example.com"], tty=True)
gateway = a.load_remotes()["models"]
check("on a terminal the key is asked for without echo", asked.call_args.args == ("Key for models.example.com (Enter if it needs none): ",))
check("pairing a gateway stores its address and key, marked a gateway, without SSH",
      gateway["dns"] == "models.example.com" and gateway["gateway"] is True and "ssh" not in gateway and a.connected(gateway, "big-model")
      and a._read(a.remote_key_path("models")) == gateway_key and oct(os.stat(a.remote_key_path("models")).st_mode & 0o777) == "0o600")
check("pairing a gateway checks the key against its listing", fetched.call_args_list[0].args == ("models.example.com", gateway_key))
check("a gateway's key never lands in network.json", gateway_key not in open(a.network_path()).read())
with patch.object(a, "tailscale_status", return_value=None), patch.object(a, "fetch_listing", side_effect=gateway_fetch) as fetch:
  offline = a.survey_network({"hosts": {}, "models": {}}, now=now)
check("a gateway is asked at its address with its key, as a gateway, even without tailscaled, and an SSH-paired host isn't",
      [call.args for call in fetch.call_args_list] == [("models.example.com", gateway_key)] and [call.kwargs for call in fetch.call_args_list] == [{"gateway": True}]
      and offline["models"]["models/big-model"]["paired"] and offline["models"]["models/big-model"]["endpoint"] == "https://models.example.com/local-ai/big-model/v1"
      and offline["hosts"]["models"]["state"] == "online", repr(fetch.call_args_list))
with patch.object(a, "tailscale_status", return_value=ts_status), patch.object(a, "fetch_listing", side_effect=gateway_fetch) as fetch:
  a.survey_network({"hosts": {}, "models": {}}, now=now)
check("an Omarchy machine's listing is asked for without a key", all(call.args[1] is None for call in fetch.call_args_list if call.args[0] != "models.example.com"), repr(fetch.call_args_list))
for name, reply in (("refusing connections", (0, b"<urlopen error [Errno 111] Connection refused>")), ("answering 404", (404, b""))):
  with patch.object(a, "http_status", return_value=reply):
    state, _, _ = a.fetch_listing("models.example.com", gateway_key, gateway=True)
    keyless, _, _ = a.fetch_listing("models.example.com", gateway=True)
    plain, _, _ = a.fetch_listing("box.tail.ts.net")
  check(f"a gateway {name} is down, with a key or without, not sharing nothing like a tailnet machine", state == keyless == "unreachable" and plain == "not_sharing")
with patch.object(a, "tailscale_status", return_value=None), patch.object(a, "fetch_listing", return_value=("unreachable", None, "Connection refused")):
  down = a.survey_network(offline, now=now + 1)
check("a gateway that's down keeps its models' lines, marked unreachable", down["models"]["models/big-model"]["offline"] == "unreachable" and down["hosts"]["models"]["state"] == "unreachable")
with patch.object(a, "fetch_listing", side_effect=gateway_fetch):
  path, provider, model = a.pi_overlay("models/big-model")
  check("a gateway's model launches against its own endpoint and key file", provider == "omarchy-local-models"
        and "https://models.example.com/local-ai/big-model/v1" in open(path).read() and a.remote_key_path("models") in open(path).read() and gateway_key not in open(path).read())
raises("another gateway can't take a paired gateway's name", lambda: pair_gateway(["https://models.other.org"], key="h" * 32), "already the name of the gateway at models.example.com\nForget it first")
check("a gateway refused over another's name leaves its key and address", a._read(a.remote_key_path("models")) == gateway_key and a.load_remotes()["models"]["dns"] == "models.example.com")
a.write_atomic(a.network_path(), json.dumps({"hosts": {}, "models": {"models/big-model": {**offline["models"]["models/big-model"], "dns": "models.old.org", "endpoint": "https://models.old.org/local-ai/big-model/v1"}}}))
check("a line seen at another address than the pairing's never gets its key", not [t for t in a.remote_targets() if t["provider"] == "omarchy-local-models"])
export = json.dumps({"host": "models", "dns": "models.tail.ts.net", "key": "n" * 32})
with patch.object(a.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, export + "\n", "")), patch.object(a, "tailscale_status", return_value=ts_status):
  raises("an SSH pairing can't take a gateway's name", lambda: a.cmd_pair(["alice@elsewhere"]), "already a gateway's name")
check("an SSH pairing refused over a gateway's name leaves its key", a._read(a.remote_key_path("models")) == gateway_key)
export = json.dumps({"host": "newline", "dns": "newline.tail.ts.net", "key": "n" * 32 + "\n"})
with patch.object(a.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, export + "\n", "")), patch.object(a, "tailscale_status", return_value=ts_status):
  raises("a key sent over SSH with a line break is no key", lambda: a.cmd_pair(["newline"]), "invalid host name or key")
raises("pairing a gateway again by its name asks for its key again, not SSH", lambda: pair_gateway(["models"], key="r" * 32), "models refused the key")
check("a new key the gateway refuses leaves the one it had", a._read(a.remote_key_path("models")) == gateway_key)
with patch.object(a, "tailscale_status", return_value=None), patch.object(a, "fetch_listing"):
  a.cmd_forget(["models"])
check("forgetting a gateway drops its key", "models" not in a.load_remotes() and not os.path.exists(a.remote_key_path("models")))
pair_gateway(["https://models.example.com", "big-model"])
check("a gateway can be paired for one model", a.load_remotes()["models"]["models"] == ["big-model"])
with patch.object(a, "tailscale_status", return_value=None), patch.object(a, "fetch_listing", side_effect=gateway_fetch):
  a.cmd_forget(["models/big-model"])
check("disconnecting a gateway's only model unpairs it and drops its lines, which SSH couldn't pair again",
      "models" not in a.load_remotes() and "models" not in a.load_network()["hosts"] and not any(m["host"] == "models" for m in a.load_network()["models"].values()))

# A paired, running remote model becomes an overlay with its own provider.
a.write_atomic(a.remote_key_path("box"), "b" * 32, mode=0o600)
a.write_atomic(os.path.join(a.remotes_dir(), "box.json"), json.dumps({"host": "box", "dns": "box.tail.ts.net", "ssh": "box"}))
with patch.object(a, "fetch_listing", return_value=("online", clean, "")):
  path, provider, model = a.pi_overlay("box/big-model")
  source = open(path).read()
  check("a remote pi overlay points at the host's tailnet endpoint and key", provider == "omarchy-local-box" and model == "big-model" and "https://box.tail.ts.net/local-ai/big-model/v1" in source and a.remote_key_path("box") in source and "b" * 32 not in source)
  oc = json.loads(open(a.opencode_overlay("box/big-model")[0]).read())["provider"]["omarchy-local-box"]
  check("a remote OpenCode overlay keeps the model's context and inputs", oc["models"]["big-model"]["limit"]["context"] == 262144 and oc["models"]["big-model"]["attachment"])
  raises("a remote model that isn't running can't be launched", lambda: a.pi_overlay("box/odd-state"), "isn't running")
raises("an unpaired host's model can't be launched", lambda: a.pi_overlay("plain/x"), "isn't paired")

# Paired hosts' models join pi's extension, one provider per host with its
# key, whether or not the host answers right now; unpaired ones don't.
seen = {"box/big-model": a.remote_record("box", "box.tail.ts.net", clean["models"][0], True, 128, 1),
        "box/odd-state": {**a.remote_record("box", "box.tail.ts.net", clean["models"][1], True, 128, 1), "offline": "offline"},
        "plain/x": a.remote_record("plain", "plain.tail.ts.net", {**clean["models"][0], "recipe": "x"}, False, 64, 1)}
a.write_atomic(a.network_path(), json.dumps({"hosts": {}, "models": seen}))
Path(a.pi_extension_path()).parent.parent.mkdir(parents=True, exist_ok=True)
with patch.object(a, "known_models", return_value=[]):
  a.sync_pi_extension()
  registered = open(a.pi_extension_path()).read()
  check("pi's extension lists a paired host's models under its own provider and key, offline ones too",
        registered.count("pi.registerProvider(") == 1 and '"omarchy-local-box"' in registered and '"big-model"' in registered and '"odd-state"' in registered
        and "https://box.tail.ts.net/local-ai/big-model/v1" in registered and a.remote_key_path("box") in registered and "b" * 32 not in registered)
  check("pi's extension leaves out an unpaired host's models", "plain" not in registered)
  with patch.object(a, "fetch_listing", return_value=("online", clean, "")):
    source = open(a.pi_overlay("box/big-model")[0]).read()
  check("a remote pi overlay keeps the rest of its host's models, the launched one first",
        source.index('"big-model"') < source.index('"odd-state"') and "omarchy-local\"," not in source)
  # Qwen Code is launched with the endpoint and model, and reads the key itself.
  with patch.object(a, "fetch_listing", return_value=("online", clean, "")):
    path, provider, model = a.qwen_overlay("box/big-model")
  qwen = json.loads(open(path).read())
  check("a Qwen Code overlay carries the endpoint, model, limits and key file, never the key",
        (provider, model) == ("omarchy-local-box", "big-model") and qwen["baseUrl"] == "https://box.tail.ts.net/local-ai/big-model/v1"
        and qwen["model"] == "big-model" and qwen["maxTokens"] == 262144
        and qwen["keyFile"] == a.remote_key_path("box") and qwen["contextWindow"] == 262144 and "b" * 32 not in open(path).read())
  with patch.object(a, "survey_network", return_value={"hosts": {}, "models": {}}):
    a.write_network()
  check("a network write syncs pi's extension, dropping models it no longer sees", not os.path.exists(a.pi_extension_path()))
check("the overlay command offers Qwen Code", "qwen" in a.OVERLAYS)

# Sharing: routes follow shares.json, the listing never carries the key.
handlers = {}
def fake_tailscale(*args, timeout=10):
  if args[:2] == ("serve", "status"):
    return SimpleNamespace(returncode=0, stdout=json.dumps({"Web": {"me.tail.ts.net:443": {"Handlers": dict(handlers)}}}), stderr="")
  path, target = args[-2], args[-1]
  if target == "off":
    handlers.pop(path, None)
  else:
    handlers[path] = {"Text": target[5:]} if target.startswith("text:") else {"Proxy": target}
  return SimpleNamespace(returncode=0, stdout="", stderr="")
share_model = dict(manifest, recipe_id="current")
a.save_model(share_model, started=False)
with patch.object(a, "known_models", return_value=["current"]), patch.object(a, "unit_props", return_value={"ActiveState": "active"}), patch.object(a, "free_memory", return_value=(64, 48)), \
     patch.object(a, "tailscale", side_effect=fake_tailscale), patch.object(a, "tailscale_status", return_value=ts_status), \
     patch.object(a, "systemctl", return_value=SimpleNamespace(returncode=0, stderr="")) as proxy_systemctl:
  record = a.write_status(cat, profile)
  check("nothing touches Tailscale Serve until a model is shared", handlers == {} and not record["models"]["current"]["shared"])
  a.save_shares(["current"])
  record = a.write_status(cat, profile)
  served = json.loads(handlers["/local-ai/models.json"]["Text"])
  check("a shared model is served through the share proxy", handlers["/local-ai/current"] == {"Proxy": f"http://127.0.0.1:{a.SHARE_PROXY_PORT}/current"} and record["models"]["current"]["shared"])
  check("sharing starts the share proxy", ("start", a.SHARE_PROXY_UNIT) in [call.args for call in proxy_systemctl.call_args_list])
  check("the listing names the model and its state, never the key", served["models"][0]["recipe"] == "current" and served["models"][0]["unit"] == "active" and "key" not in served and "key" not in served["models"][0])
  handlers["/other"] = {"Proxy": "http://127.0.0.1:9"}
  a.save_shares([])
  a.write_status(cat, profile)
  check("unsharing removes only our routes", handlers == {"/other": {"Proxy": "http://127.0.0.1:9"}} and not os.path.exists(a.published_path()))
  check("unsharing the last model stops the share proxy", proxy_systemctl.call_args_list[-1].args == ("stop", a.SHARE_PROXY_UNIT))
def refuse(*args, timeout=10):
  if args[:2] == ("serve", "status"):
    return SimpleNamespace(returncode=0, stdout="{}", stderr="")
  return SimpleNamespace(returncode=1, stdout="", stderr="sending serve config: 401 Unauthorized: must be root, or be an operator")
with patch.object(a, "known_models", return_value=["current"]), patch.object(a, "unit_props", return_value={"ActiveState": "active"}), patch.object(a, "free_memory", return_value=(64, 48)), \
     patch.object(a, "tailscale", side_effect=refuse), patch.object(a, "tailscale_status", return_value=ts_status), \
     patch.object(a, "systemctl", return_value=SimpleNamespace(returncode=0, stderr="")):
  a.save_shares(["current"])
  record = a.write_status(cat, profile)
  check("a refused share is reported with the fix", record["share_error"] == a.OPERATOR_HINT)
  os.unlink(a.share_error_path())
  with patch.object(a, "tailscale_status", return_value=None):
    record = a.write_status(cat, profile)
  check("a refresh before tailscaled is up reports nothing to fix", record["share_error"] == "", repr(record["share_error"]))
a.save_shares([])

# The share proxy: a request the model accepts counts its machine for the
# window, a refused one doesn't, and a streamed answer arrives as it's sent.
import http.client
import http.server
import threading

release = threading.Event()

class FakeModel(http.server.BaseHTTPRequestHandler):
  protocol_version = "HTTP/1.1"
  def log_message(self, *args):
    pass
  def do_POST(self):
    if self.headers.get("Transfer-Encoding") == "chunked":
      body = b""
      while size := int(self.rfile.readline().strip(), 16):
        body += self.rfile.read(size)
        self.rfile.readline()
      self.rfile.readline()
    else:
      body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
    if self.headers.get("Authorization") != "Bearer k":
      self.send_response(401)
      self.send_header("Content-Length", "0")
      self.end_headers()
      return
    self.send_response(200)
    self.send_header("Content-Type", "text/event-stream")
    self.send_header("Transfer-Encoding", "chunked")
    self.end_headers()
    for index, part in enumerate((b"data: " + body + b"\n\n", b"data: [DONE]\n\n")):
      # The second part waits until the first has reached the client, so a
      # proxy that held the answer back until it ended would never finish.
      if index:
        release.wait(10)
      self.wfile.write(b"%x\r\n%s\r\n" % (len(part), part))
      self.wfile.flush()
    self.wfile.write(b"0\r\n\r\n")

def serve(handler):
  server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
  server.daemon_threads = True
  threading.Thread(target=server.serve_forever, daemon=True).start()
  return server

now = [1_000_000]
tracker = a.ClientTracker(a.clients_path(), window_ms=1000, clock=lambda: now[0])
model = serve(FakeModel)
proxy = serve(a.make_share_proxy(tracker, ports=lambda: {"shared": model.server_address[1], "private": model.server_address[1]}, shares=lambda: ["shared"], key=lambda: "k"))

def ask(path, key="k", client="100.64.0.2"):
  connection = http.client.HTTPConnection("127.0.0.1", proxy.server_address[1], timeout=10)
  connection.request("POST", path, body=b"hello", headers={"Authorization": f"Bearer {key}", "X-Forwarded-For": client, "Content-Type": "application/json"})
  answer = connection.getresponse()
  body = answer.read()
  connection.close()
  return answer.status, body

def counts():
  return json.loads(open(a.clients_path()).read())["models"]

connection = http.client.HTTPConnection("127.0.0.1", proxy.server_address[1], timeout=10)
connection.request("POST", "/shared/v1/chat/completions", body=iter([b"hel", b"lo"]), encode_chunked=True, headers={"Authorization": "Bearer k", "X-Forwarded-For": "100.64.0.2"})
answer = connection.getresponse()
first = answer.read1(65536)
def locked(rid):
  with open(a.hold_path(rid), "a") as probe:
    try:
      a.fcntl.flock(probe, a.fcntl.LOCK_EX | a.fcntl.LOCK_NB)
      return False
    except BlockingIOError:
      return True
working = locked("shared")
release.set()
rest = answer.read()
connection.close()
check("the proxy streams each part of the answer as the model sends it", answer.status == 200 and first == b"data: hello\n\n" and rest == b"data: [DONE]\n\n", f"{answer.status} {first!r} {rest!r}")
for _ in range(100):
  if not locked("shared"):
    break
  a.time.sleep(0.02)
check("the proxy holds the model until the answer is through", working and not locked("shared"))
import socket
stalled = socket.create_connection(("127.0.0.1", proxy.server_address[1]))
stalled.sendall(b"POST /shared/v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 100\r\n\r\nhel")
a.time.sleep(0.2)
check("an upload without the key that never finishes holds nothing", not locked("shared"))
stalled.close()
# With the key, the hold is taken before the request reaches the model.
stalled = socket.create_connection(("127.0.0.1", proxy.server_address[1]))
stalled.sendall(b"POST /shared/v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer k\r\nContent-Length: 100\r\n\r\nhel")
for _ in range(100):
  if locked("shared"):
    break
  a.time.sleep(0.02)
check("a request with the key holds the model before it reaches it", locked("shared"))
stalled.close()
release.clear()
release.set()
status, body = ask("/shared/v1/chat/completions")
check("a request with a length passes its body through", status == 200 and body == b"data: hello\n\ndata: [DONE]\n\n", f"{status} {body!r}")
check("an accepted request counts its machine", counts() == {"shared": 1})
ask("/shared/v1/chat/completions")
check("the same machine counts once", counts() == {"shared": 1})
status, _ = ask("/shared/v1/chat/completions", key="wrong", client="100.64.0.3")
check("a request the model refuses doesn't count", status == 401 and counts() == {"shared": 1})
ask("/shared/v1/chat/completions", client="100.64.0.3")
check("a second machine counts as a second user", counts() == {"shared": 2})
status, _ = ask("/private/v1/chat/completions", client="100.64.0.4")
check("a model that isn't shared isn't reachable through the proxy", status == 404 and counts() == {"shared": 2})
now[0] += 600
ask("/shared/v1/chat/completions", client="100.64.0.3")
now[0] += 500
check("a machine idle past the window stops counting", tracker.expire() is not None and counts() == {"shared": 1})
now[0] += 600
check("once everyone is idle nothing counts and nothing is pending", tracker.expire() is None and counts() == {})
proxy.shutdown()
model.shutdown()


# ---- image models

# An image runtime: sd-server names no model, so it maps no alias, and takes a text encoder and a VAE.
sd_rt = {"image": "registry.example/test/sd@sha256:" + "d" * 64, "tier": "omarchy", "api": "sdcpp", "port": 1234,
         "health": {"probe": ["curl", "http://127.0.0.1:1234/sdcpp/v1/models/status"]}, "command": ["sd-server"],
         "reserved": ["--listen-port", "SD_API_KEY"], "run": {"devices": ["render"], "tmpfs": "/tmp"}, "gpus": ["amd"],
         "inputs": {"model": {"arg": "--diffusion-model"}, "text_encoder": {"arg": "--llm"}, "vae": {"arg": "--vae"}, "key": {"env": "SD_API_KEY"}}}
picture_variant = {"peak_ram_gib": 14, "peak_gpu_gib": 14}
picture = {"name": "Picture", "kind": "image", "runtime": "sd", "hardware": recipe["hardware"],
           "artifacts": [dict(artifact, files=["model.gguf"]),
                         {"repo": "test/encoder", "revision": "c" * 40, "license": "mit", "files": ["te.gguf"], "text_encoder": "te.gguf"},
                         {"repo": "test/vae", "revision": "e" * 40, "license": "mit", "files": ["vae/ae.safetensors"], "vae": "vae/ae.safetensors"}],
           "variant": [picture_variant], "server": {"args": ["--steps", "8"]}}
both = {"server": runtime, "sd": sd_rt}
check("an image runtime without an alias and an image recipe without a context validate", not a.validate_runtime("sd", sd_rt) and not a.validate_recipe("picture", picture, both),
      "\n".join(a.validate_runtime("sd", sd_rt) + a.validate_recipe("picture", picture, both)))
check("a text recipe still needs a context", any(".ctx" in e for e in a.validate_recipe("model", dict(recipe, variant=[picture_variant]), both)))
check("an OpenAI runtime still needs an alias", any("'alias'" in e for e in a.validate_runtime("server", dict(runtime, inputs={k: v for k, v in runtime["inputs"].items() if k != "alias"}))))
check("a recipe's kind is text, image, video or music", any(".kind" in e for e in a.validate_recipe("model", dict(recipe, kind="audio"), both)))
check("a runtime's api is a known one", any(".api" in e for e in a.validate_runtime("sd", dict(sd_rt, api="grpc"))))
check("a text encoder or VAE needs a runtime input for it", {"no text_encoder input", "no vae input"} <= {e.split(" but runtime ")[1].split("' has ")[1] for e in a.validate_recipe("picture", dict(picture, runtime="server"), both) if " but runtime " in e})
trees = {"test/model": [{"type": "file", "path": "model.gguf", "size": 1, "lfs": {"oid": "1" * 64, "size": 1}}],
         "test/encoder": [{"type": "file", "path": "te.gguf", "size": 1, "lfs": {"oid": "2" * 64, "size": 1}}],
         "test/vae": [{"type": "file", "path": "vae/ae.safetensors", "size": 1, "lfs": {"oid": "3" * 64, "size": 1}}]}
with patch.object(a, "hf_tree", side_effect=lambda repo, revision, cache: trees[repo]):
  picture_files, picture_roles = a.build_artifacts(picture)
a.validate_files(picture_files, picture_roles)
_, picture_argv, picture_env, _ = a.server_invocation(sd_rt, picture, picture_variant, picture_roles, "picture")
check("the diffusion model, text encoder and VAE reach the server, and no context",
      picture_argv == ["sd-server", "--diffusion-model", "/models/model.gguf", "--llm", "/models/te.gguf", "--vae", "/models/vae/ae.safetensors", "--steps", "8"] and picture_env == {}, repr(picture_argv))
picture_unit = a.render_container("picture", picture, sd_rt, picture_variant, picture_roles, dict(gpu, render_node="/dev/dri/renderD128"), "f" * 16)
check("a runtime asking for a /tmp tmpfs gets one, others don't", "Tmpfs=/tmp" in picture_unit and "Tmpfs=" not in text and not a.validate_runtime("sd", sd_rt))
check("an image model's variant is chosen without a context", a.pick_variant(picture, profile, gpu) == (picture_variant, ""))

# A video model is an image model's kin: no context, and its sound decoder and its LoRA reach
# the server, the LoRA as the folder sd-server finds it in.
video_rt = dict(sd_rt, inputs=dict(sd_rt["inputs"], audio_vae={"arg": "--audio-vae"}, lora={"arg": "--lora-model-dir"}))
clip = dict(picture, name="Clip", kind="video",
            artifacts=picture["artifacts"] + [{"repo": "test/av", "revision": "b" * 40, "license": "mit", "files": ["vae/audio.safetensors", "loras/turbo.safetensors"],
                                               "audio_vae": "vae/audio.safetensors", "lora": "loras/turbo.safetensors"}])
check("a video recipe validates without a context", not a.validate_recipe("clip", clip, {"sd": video_rt}), "\n".join(a.validate_recipe("clip", clip, {"sd": video_rt})))
clip_trees = dict(trees, **{"test/av": [{"type": "file", "path": "vae/audio.safetensors", "size": 1, "lfs": {"oid": "5" * 64, "size": 1}},
                                        {"type": "file", "path": "loras/turbo.safetensors", "size": 1, "lfs": {"oid": "6" * 64, "size": 1}}]})
with patch.object(a, "hf_tree", side_effect=lambda repo, revision, cache: clip_trees[repo]):
  clip_files, clip_roles = a.build_artifacts(clip)
_, clip_argv, _, _ = a.server_invocation(video_rt, clip, picture_variant, clip_roles, "clip")
check("a video model's sound decoder and LoRA folder reach the server",
      clip_argv[clip_argv.index("--audio-vae") + 1] == "/models/vae/audio.safetensors" and clip_argv[clip_argv.index("--lora-model-dir") + 1] == "/models/loras", repr(clip_argv))
raises("asking an image model for a context names none", lambda: a.pick_variant(picture, profile, gpu, ctx=4096), "have: none")

# Image models are recommended beside text ones, never instead of them.
images_best = {"class": [dict(entry, images=["picture"])]}
check("best.toml lists image models apart from text ones", not a.validate_best(images_best, {"model": recipe, "picture": picture}))
check("an image model can't compete for the agents' default", any(".recipes: 'picture' is of kind image, not text" in e for e in a.validate_best({"class": [dict(entry, recipes=["picture", "model"])]}, {"model": recipe, "picture": picture})))
check("nor can a text model be offered as an image one", any(".images: 'model' is of kind text, not image" in e for e in a.validate_best({"class": [dict(entry, images=["model"])]}, {"model": recipe, "picture": picture})))
img_catalog = SimpleNamespace(root=str(repo), recipes={"model": recipe, "picture": picture}, runtimes=both, best=images_best)
check("best stays the text recommendation, and image models resolve on their own", a.resolve_best(img_catalog, profile, gpu)[0] == "model" and a.resolve_best(img_catalog, profile, gpu, field="images")[0] == "picture")
rows = {row["id"]: row for row in a.recipe_listing(img_catalog, profile)}
check("list rows carry their kind and the best of each kind", (rows["picture"]["kind"], rows["model"]["kind"]) == ("image", "text") and rows["picture"]["best"] and rows["model"]["best"]
      and rows["picture"]["available"] and rows["picture"]["context"] is None and rows["picture"]["reason"] == "", repr(rows["picture"]))
# Only one build of each (kind, name) is offered on a machine: the build aimed at a bigger or
# more specific GPU hides smaller/generic fallbacks when it fits, and the fallback surfaces when
# it does not.
small_rt = dict(copy.deepcopy(runtime), gpus=["amd"])
big_rt = dict(copy.deepcopy(runtime), gpus=["amd-strix-halo"])
small_rec = dict(copy.deepcopy(recipe), runtime="small", variant=[{"ctx": 131072, "peak_ram_gib": 22, "peak_gpu_gib": 21}])
big_rec = dict(copy.deepcopy(recipe), runtime="big", variant=[{"ctx": 262144, "peak_ram_gib": 40, "peak_gpu_gib": 38}])
dedup_catalog = SimpleNamespace(
  root=str(repo),
  recipes={"model-small": small_rec, "model-big": big_rec},
  runtimes={"small": small_rt, "big": big_rt},
  best={"class": [dict(entry, recipes=["model-big"])]},
)
big_prof = {"platform": "x86", "ram_gib": 62.0, "ram_class": 64, "gpus": [dict(gpu, memory_gib=54.0, max_memory_gib=54.0)]}
small_prof = {"platform": "x86", "ram_gib": 30.5, "ram_class": 32, "gpus": [dict(gpu, memory_gib=22.9, max_memory_gib=22.9)]}
with patch.object(a, "recipe_installed", return_value=False):
  on_big = {row["id"]: row for row in a.recipe_listing(dedup_catalog, big_prof)}
  on_small = {row["id"]: row for row in a.recipe_listing(dedup_catalog, small_prof)}
check("a bigger machine offers only the stronger build of the same model",
      on_big["model-big"]["available"] and not on_big["model-small"]["available"]
      and "model-big" in on_big["model-small"]["reason"], repr(on_big))
check("a smaller machine falls back to the smaller build alone",
      on_small["model-small"]["available"] and not on_small["model-big"]["available"], repr(on_small))
with patch.object(a, "recipe_installed", side_effect=lambda rid: rid == "model-small"):
  on_big_installed = {row["id"]: row for row in a.recipe_listing(dedup_catalog, big_prof)}
check("an already-installed fallback stays listed alongside the stronger build",
      on_big_installed["model-big"]["available"] and on_big_installed["model-small"]["available"], repr(on_big_installed))
offload_catalog = a.load_catalog_dir(os.environ["ENGINE_ROOT"])
offload_ids = {"inkling-2-mini-llamacpp-cuda-offload", "qwen4-35b-a3b-llamacpp-cuda-offload"}
offload_gpu = {"vendor": "nvidia", "family": "nvidia-rtx4090", "unified": False,
               "memory_gib": 24, "vram_gib": 24, "vram_class": 24, "compute_cap": "8.9"}
for machine, host in (("x86_64", "x86"), ("aarch64", "aarch64")):
  offload_profile = {"platform": host, "ram_gib": 31, "ram_class": 32, "gpus": [offload_gpu]}
  with patch.object(a.platform, "machine", return_value=machine):
    offered = {row["id"] for row in a.recipe_listing(offload_catalog, offload_profile, experimental=True)
               if row["available"] and row["id"] in offload_ids}
    if machine == "x86_64":
      text_pick, text_variant, _, _ = a.resolve_best(offload_catalog, offload_profile)
      check("the RTX 4090 selects Muse Glimmer 1.5 with its full window for text",
            text_pick == "muse-glimmer-1.5-30b-llamacpp-cuda-x86" and text_variant["ctx"] == 262144, repr((text_pick, text_variant)))
      voice_pick, voice_variant, _, _ = a.resolve_best(offload_catalog, offload_profile, field="voice_brains")
      check("the RTX 4090 selects the 128K Inkling offload Voice preset",
            voice_pick == "inkling-2-mini-llamacpp-cuda-offload" and voice_variant["ctx"] == 131072
            and a.voice_brain_recommendations(offload_catalog, offload_profile) == [voice_pick])
  check(f"CUDA expert offload availability follows the host architecture on {machine}",
        offered == (offload_ids if machine == "x86_64" else set()), repr(offered))

arc_voice_gpu = {"vendor": "intel", "family": "intel-arc-b390", "unified": True,
                 "memory_gib": 22.9, "max_memory_gib": 22.9}
arc_voice_profile = {"platform": "x86", "ram_gib": 30.9, "ram_class": 32, "gpus": [arc_voice_gpu]}
arc_voice_ids = ["qwen4-35b-a3b-iq3s-64k-llamacpp-arc", "inkling-2-mini-iq3s-64k-llamacpp-arc"]
with patch.object(a.platform, "machine", return_value="x86_64"):
  arc_voice_pick, arc_voice_variant, _, _ = a.resolve_best(offload_catalog, arc_voice_profile, field="voice_brains")
  check("32 GB Arc B390 recommends both tested Voice brains in first-clause order",
        arc_voice_pick == arc_voice_ids[0] and arc_voice_variant["ctx"] == 65536
        and a.voice_brain_recommendations(offload_catalog, arc_voice_profile) == arc_voice_ids)
  arc_picker = {row["id"] for row in a.recipe_listing(offload_catalog, arc_voice_profile) if row["available"]}
  check("32 GB Arc B390 keeps standard Inkling in the picker with a bounded Voice fallback",
        "inkling-2-mini-llamacpp" in arc_picker and arc_voice_ids[1] not in arc_picker)
  larger_arc_gpu = dict(arc_voice_gpu, memory_gib=96, max_memory_gib=96)
  larger_arc_profile = dict(arc_voice_profile, ram_gib=128, ram_class=128, gpus=[larger_arc_gpu])
  arc_text_pick, arc_text_variant, _, _ = a.resolve_best(offload_catalog, arc_voice_profile)
  check("32 GB Arc B390 leads text with Glimmer at 64K",
        arc_text_pick == "muse-glimmer-1.5-30b-64k-llamacpp-arc" and arc_text_variant["ctx"] == 65536,
        repr((arc_text_pick, arc_text_variant)))
  check("128 GB Arc B390 leads text with Glimmer, then Inkling",
        a.match_class(offload_catalog.best, larger_arc_profile, larger_arc_gpu)["recipes"]
        == ["muse-glimmer-1.5-30b-64k-llamacpp-arc", "inkling-2-mini-llamacpp"]
        and a.voice_brain_recommendations(offload_catalog, larger_arc_profile) == [])
  arc_listing = {row["id"]: row for row in a.recipe_listing(offload_catalog, larger_arc_profile) if row["available"]}
  long_arc_qwen = "qwen4-35b-a3b-llamacpp"
  check("128 GB Arc B390 lists both Qwen4 builds",
        arc_listing.get(arc_voice_ids[0], {}).get("context") == 65536
        and arc_listing.get(long_arc_qwen, {}).get("context") == 262144)

# An experimental recipe is kept for trying by name: listed once set up or when asked for, never recommended.
trial = dict(copy.deepcopy(recipe), experimental=True)
trial_catalog = SimpleNamespace(root=str(repo), recipes={"model": recipe, "trial": trial}, runtimes=both, best=images_best)
check("experimental takes only true or false", any(".experimental: true or false" in e for e in a.validate_recipe("trial", dict(trial, experimental="yes"), {"server": runtime})))
check("an experimental recipe is otherwise valid", not a.validate_recipe("trial", trial, {"server": runtime}))
check("best.toml can't recommend an experimental recipe", any("'trial' is experimental" in e for e in a.validate_best({"class": [dict(entry, recipes=["trial", "model"])]}, {"model": recipe, "trial": trial})))
with patch.object(a, "recipe_installed", return_value=False):
  hidden = {row["id"] for row in a.recipe_listing(trial_catalog, profile)}
  asked = {row["id"]: row for row in a.recipe_listing(trial_catalog, profile, experimental=True)}
check("the listing leaves an experimental recipe out", hidden == {"model"}, repr(hidden))
check("asked for, it lists it and says it's experimental", asked["trial"]["experimental"] and not asked["model"]["experimental"], repr(asked))
with patch.object(a, "recipe_installed", side_effect=lambda rid: rid == "trial"):
  installed = {row["id"] for row in a.recipe_listing(trial_catalog, profile)}
check("once set up, it's listed so it can be started, stopped and removed", installed == {"model", "trial"}, repr(installed))
printed, saved = [], []
with patch.object(a, "load_catalog", return_value=trial_catalog), patch.object(a, "machine_profile", return_value=profile), \
     patch.object(a, "running_models", return_value=set()), patch.object(a, "recipe_installed", return_value=False), \
     patch.object(a, "write_list_cache", side_effect=saved.append), patch("builtins.print", side_effect=printed.append):
  a.cmd_list(["--json", "--experimental"])
shown = {row["id"] for row in json.loads(printed[0])}
check("list --experimental shows it, and the panel's saved listing still leaves it out",
      shown == {"model", "trial"} and len(saved) == 1 and {row["id"] for row in saved[0]} == {"model"}, repr((shown, saved)))
# A retired recipe is no longer offered: left out like an experimental one, and kept so a setup keeps working.
old = dict(copy.deepcopy(recipe), retired=True)
old_catalog = SimpleNamespace(root=str(repo), recipes={"model": recipe, "trial": trial, "old": old}, runtimes=both, best=images_best)
check("retired takes only true or false", any(".retired: true or false" in e for e in a.validate_recipe("old", dict(old, retired="yes"), {"server": runtime})))
check("a retired recipe is otherwise valid", not a.validate_recipe("old", old, {"server": runtime}))
check("a recipe is experimental or retired, not both", any("experimental or retired, not both" in e for e in a.validate_recipe("old", dict(old, experimental=True), {"server": runtime})))
check("best.toml can't recommend a retired recipe", any("'old' is retired" in e for e in a.validate_best({"class": [dict(entry, recipes=["old", "model"])]}, {"model": recipe, "old": old})))
with patch.object(a, "recipe_installed", return_value=False):
  hidden = {row["id"] for row in a.recipe_listing(old_catalog, profile)}
  asked = {row["id"]: row for row in a.recipe_listing(old_catalog, profile, retired=True)}
check("the listing leaves a retired recipe out", hidden == {"model"}, repr(hidden))
check("asked for retired, it lists that alone and says it's retired", set(asked) == {"model", "old"} and asked["old"]["retired"] and not asked["model"]["retired"], repr(asked))
with patch.object(a, "recipe_installed", side_effect=lambda rid: rid == "old"):
  installed = {row["id"] for row in a.recipe_listing(old_catalog, profile)}
check("once set up, a retired recipe is listed so it can be started, stopped and removed", installed == {"model", "old"}, repr(installed))
printed, saved = [], []
with patch.object(a, "load_catalog", return_value=old_catalog), patch.object(a, "machine_profile", return_value=profile), \
     patch.object(a, "running_models", return_value=set()), patch.object(a, "recipe_installed", return_value=False), \
     patch.object(a, "write_list_cache", side_effect=saved.append), patch("builtins.print", side_effect=printed.append):
  a.cmd_list(["--json", "--retired"])
shown = {row["id"] for row in json.loads(printed[0])}
check("list --retired shows it, and the panel's saved listing still leaves it out",
      shown == {"model", "old"} and len(saved) == 1 and {row["id"] for row in saved[0]} == {"model"}, repr((shown, saved)))
# Video and music models are recommended beside them the same way, each kind its own use best.
check("best.toml lists video models of their own", not a.validate_best({"class": [dict(entry, videos=["clip"])]}, {"model": recipe, "clip": clip}))
check("best.toml lists a class with media models but no text one", not a.validate_best({"class": [dict({k: v for k, v in entry.items() if k != "recipes"}, videos=["clip"])]}, {"model": recipe, "clip": clip}))
check("best.toml rejects a class that recommends nothing", any("at least one model" in e for e in a.validate_best({"class": [dict(entry, recipes=[])]}, {"model": recipe})))
check("a kind's list takes only that kind", any(".music: 'picture' is of kind image, not music" in e for e in a.validate_best({"class": [dict(entry, music=["picture"])]}, {"model": recipe, "picture": picture})))
raises("a kind with nothing recommended says so", lambda: a.resolve_best(img_catalog, profile, gpu, field="videos"), "No video model is recommended")
said = []
with patch.object(a, "load_catalog", return_value=img_catalog), patch.object(a, "machine_profile", return_value=profile), patch.object(a, "say", side_effect=said.append):
  asked = a.cmd_use(["best"])
check("best alone names each kind's pick and sets nothing up", asked == 2 and "  text: model" in said and "  image: picture" in said and "  video: none for this machine yet" in said, repr(said))

brain_entry = dict(entry, voice_brains=["voice-model", "model"])
brain_catalog = SimpleNamespace(root=img_catalog.root, runtimes=img_catalog.runtimes,
                                recipes={**img_catalog.recipes, "voice-model": recipe},
                                best={"class": [brain_entry]})
check("best keeps Voice brain and text recommendations independent",
      a.voice_brain_recommendations(brain_catalog, profile) == ["voice-model", "model"]
      and a.resolve_best(brain_catalog, profile)[0] == "model")
check("voice_brains takes measured chat recipes only",
      not a.validate_best(brain_catalog.best, brain_catalog.recipes)
      and any(".voice_brains" in error and "kind image" in error for error in
              a.validate_best({"class": [dict(entry, voice_brains=["picture"])]}, brain_catalog.recipes)))
with patch.object(a, "load_catalog", return_value=brain_catalog), patch.object(a, "machine_profile", return_value=profile), \
     patch.object(a, "load_model", return_value={"recipe_id": "voice-model"}), patch.object(a, "Lock"), \
     patch.object(a, "_start", return_value=0) as voice_start, patch.object(a, "_use_setup") as voice_setup, \
     patch.object(a, "raise_gpu_memory") as raise_limit:
  result = a.cmd_use(["best", "voice-brain"])
check("Voice reuses existing setups without changing the agents' default or raising memory limits",
      result == 0 and voice_start.call_args.args[0].recipe == "voice-model"
      and voice_start.call_args.args[0].voice_requested_ms > 0 and not voice_setup.called and not raise_limit.called)
large_voice_variant = {"ctx": 8192, "peak_ram_gib": 25, "peak_gpu_gib": 25}
small_voice_variant = {"ctx": 8192, "peak_ram_gib": 12, "peak_gpu_gib": 12}
voice_recipe = dict(recipe, variant=[large_voice_variant, small_voice_variant])
with patch.object(a, "free_memory", return_value=(24, 24)):
  check("a new Voice setup can fit a smaller context variant beside running models",
        a.voice_variant(voice_recipe, large_voice_variant, profile, gpu, None) == small_voice_variant)
with patch.object(a, "free_memory", side_effect=[(10, 10), (24, 24)]), \
     patch.object(a, "check_headroom", side_effect=[a.LocalError("waiting for memory"), (24, 24)]):
  check("Voice rechecks smaller setups when memory opens up during admission",
        a.admit_voice_variant(voice_recipe, large_voice_variant, profile, gpu, None) == (small_voice_variant, (24, 24)))
with patch.object(a, "load_catalog", return_value=brain_catalog), patch.object(a, "machine_profile", return_value=profile), \
     patch.object(a, "load_model", return_value=None), patch.object(a, "Lock"), \
     patch.object(a, "unit_props", return_value={"ActiveState": "deactivating"}), \
     patch.object(a, "begin_installing") as begin_voice_setup, patch.object(a, "_use_setup") as download_voice:
  raises("Voice skips an existing unit that is stopping", lambda: a.cmd_use(["best", "voice-brain"]), "already has a live unit")
check("a Voice admission refusal leaves no install row", not begin_voice_setup.called and not download_voice.called)
with patch.object(a, "unit_active", return_value=False), patch.object(a, "render_container", return_value="unit"), \
     patch.object(a, "unit_props", side_effect=[{"ActiveState": "inactive"}, {"ActiveState": "active"}]), \
     patch.object(a, "clear_error"), patch.object(a, "evict_idle_weights"), patch.object(a, "check_headroom", return_value=(24, 24)), \
     patch.object(a, "peer_free_gib"), patch.object(a, "write_unit_files") as write_voice_unit, patch.object(a, "stop_unit") as stop_voice_unit:
  voice_manifest = {"recipe_id": "voice-model", "recipe": voice_recipe, "variant": small_voice_variant,
                    "roles": {}, "fileset": "abc"}
  raises("Voice refuses a unit started while admission waited",
         lambda: a.activate(voice_manifest, recipe, runtime, gpu, "", brain_catalog, profile, replace_running=False),
         "already has a live unit")
check("Voice never rewrites or stops a unit that became active independently",
      not write_voice_unit.called and not stop_voice_unit.called)
voice_reuse = SimpleNamespace(recipe="voice-model", voice_requested_ms=1_000)
with patch.object(a, "resolve_model", return_value=voice_manifest), patch.object(a, "unit_active", return_value=False), \
     patch.object(a, "unit_props", return_value={"ActiveState": "deactivating"}), patch.object(a, "systemctl") as start_voice_unit:
  raises("Voice cannot restart a stopped setup while its unit is deactivating",
         lambda: a._start(voice_reuse, brain_catalog, profile), "is stopping")
check("refusing a stopping unit requests no start", not start_voice_unit.called)
with patch.object(a, "resolve_model", return_value=dict(voice_manifest, gpu=gpu["family"])), \
     patch.object(a, "unit_active", return_value=False), patch.object(a, "unit_props", return_value={"ActiveState": "inactive"}), \
     patch.object(a, "stop_requested", side_effect=[False, False, True]) as stopping, \
     patch.object(a, "clear_error"), patch.object(a, "evict_idle_weights"), patch.object(a, "repair_unit_hooks"), \
     patch.object(a, "free_memory", return_value=(24, 24)), patch.object(a, "check_headroom", return_value=(24, 24)), \
     patch.object(a, "peer_free_gib"), \
     patch.object(a, "write_status"), patch.object(a, "systemctl") as start_voice_unit:
  result = a._start(voice_reuse, brain_catalog, profile)
check("Voice honors a stop immediately before submitting its start job",
      result == 1 and all(call.args[1] == 1_000 for call in stopping.call_args_list)
      and [call.args[0] for call in start_voice_unit.call_args_list] == ["reset-failed"])
inkling = tomllib.loads((Path(os.environ["ENGINE_ROOT"]) / "recipes/inkling-2-mini-gufo.toml").read_text())
saved, compact = inkling["variant"]
inkling_gpu = dict(gpu, memory_gib=88)
inkling_profile = dict(profile, ram_class=128, ram_gib=125, gpus=[inkling_gpu])
installed = dict(voice_manifest, recipe=inkling, runtime=runtime, variant=saved, gpu=gpu["family"])
with patch.object(a, "resolve_model", return_value=installed), patch.object(a, "unit_active", return_value=False), \
     patch.object(a, "unit_props", return_value={"ActiveState": "inactive"}), patch.object(a, "stop_requested", return_value=False), \
     patch.object(a, "clear_error"), patch.object(a, "evict_idle_weights"), patch.object(a, "repair_unit_hooks"), \
     patch.object(a, "free_memory", return_value=(60, 50)) as available, patch.object(a, "reclaim_page_cache"), \
     patch.object(a, "write_status"), patch.object(a, "systemctl", return_value=SimpleNamespace(returncode=0)), \
     patch.object(a, "render_container", side_effect=["compact unit", "saved unit"]) as render, \
     patch.object(a, "write_unit_files") as write_unit, patch.object(a, "write_atomic") as save, \
     patch.object(a, "warm_up"), patch.object(a, "ensure_key"):
  check("Voice starts the installed Inkling with its smaller same-context variant at 60/50 GiB",
        a._start(voice_reuse, brain_catalog, inkling_profile) == 0 and render.call_args.args[3] == compact)
  saved_manifest = next(call.args[1] for call in save.call_args_list if call.args[0] == a.model_manifest_path("voice-model"))
  check("Voice preserves the saved Inkling variant in the manifest", json.loads(saved_manifest)["variant"] == saved)
  available.return_value = (90, 70)
  with patch.object(a, "_read", return_value=write_unit.call_args.args[1]):
    check("The next text start renders the saved Inkling variant again",
          a._start(SimpleNamespace(recipe="voice-model"), brain_catalog, inkling_profile) == 0
          and render.call_args.args[3] == saved and write_unit.call_args.args[1] == "saved unit")
with patch.object(a, "systemctl", return_value=SimpleNamespace(returncode=1)), \
     patch.object(a.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as detach_voice:
  result = a.detach_use("voice-model", SimpleNamespace(for_voice=True, voice_requested_ms=1_000, ctx=None, gpu=None, seed=None), recipe)
check("detached Voice carries the original timestamp to the setup unit",
      result == 0 and detach_voice.call_args.args[0][-3:] == ["--for-voice", "--voice-requested-ms", "1000"])

# Status rows say what kind of model they are; an image model's has no context.
picture_manifest = {"schema": 1, "recipe_id": "picture", "recipe": picture, "runtime": sd_rt, "runtime_id": "sd", "image": sd_rt["image"],
                    "variant": picture_variant, "files": picture_files, "roles": picture_roles, "fileset": "f" * 16, "gpu": gpu["family"], "profile": profile}
# An image model's start measures nothing, since its server reads its weights in with the
# first image: it holds its measured peak. A text model holds what its start took.
check("an image model's memory is its peak, not what its start took",
      a.memory_used_gib(dict(picture_manifest, observed={"load_seconds": 4, "ram_used_gib": -1.2})) == picture_variant["peak_ram_gib"])
check("a text model's memory is what its start took",
      a.memory_used_gib({"recipe": recipe, "variant": {"peak_ram_gib": 40}, "observed": {"ram_used_gib": 38.2}}) == 38.2)
discrete_profile = {"platform": "x86", "ram_gib": 125.2, "ram_class": 128, "gpus": [nv_cards[1]]}
discrete_text_manifest = {"recipe": recipe, "gpu": nv_cards[1]["family"], "profile": discrete_profile,
                          "variant": {"peak_ram_gib": 4, "peak_gpu_gib": 23.3},
                          "observed": {"ram_used_gib": 1.9, "gpu_used_gib": 22.9}}
discrete_img_manifest = {"recipe": picture, "gpu": nv_cards[1]["family"], "profile": discrete_profile,
                         "variant": {"peak_ram_gib": 4, "peak_gpu_gib": 12},
                         "observed": {"ram_used_gib": 0.5, "gpu_used_gib": 0.0}}
check("discrete GPU models report GPU VRAM in memory_used_gib when it exceeds host RAM",
      a.memory_used_gib(discrete_text_manifest) == 22.9
      and a.memory_used_gib(discrete_img_manifest) == 12)
discrete_rt = dict(runtime, gpus=["nvidia-discrete"], run={"devices": ["cdi-nvidia"]})
discrete_cat = SimpleNamespace(
  root=str(shared),
  recipes={
    "gpu-fit": dict(recipe, runtime="cuda", variant=[{"ctx": 131072, "peak_ram_gib": 4, "peak_gpu_gib": 23.3}],
                    hardware=[{"gpu": nv_cards[1]["family"], "measured": "gb10.toml"}]),
    "ram-offload": dict(recipe, name="Offload Model", runtime="cuda", variant=[{"ctx": 65536, "peak_ram_gib": 20, "peak_gpu_gib": 5}],
                        hardware=[{"gpu": nv_cards[1]["family"], "measured": "gb10.toml"}]),
  },
  runtimes={"cuda": discrete_rt},
  best={"class": [{"gpu": nv_cards[1]["family"], "vram_class": 24, "recipes": ["gpu-fit"]}]},
)
discrete_rows = {row["id"]: row for row in a.recipe_listing(discrete_cat, discrete_profile)}
check("recipe_listing reports VRAM footprint as memory_gib and host RAM as ram_gib on discrete GPUs",
      discrete_rows["gpu-fit"]["memory_gib"] == 23.3 and discrete_rows["gpu-fit"]["ram_gib"] == 4
      and discrete_rows["ram-offload"]["memory_gib"] == 5 and discrete_rows["ram-offload"]["ram_gib"] == 20
      and discrete_rows["ram-offload"]["memory_kind"] == "vram",
      repr(discrete_rows))
with patch.object(a, "unit_props", return_value={}), patch.object(a, "free_memory", return_value=(64, 48)):
  picture_row = a.model_record("picture", picture_manifest, profile)
  text_row = a.model_record("current", manifest, profile)
check("an image model's status row says so, without a context, and fits by its memory", (picture_row["kind"], picture_row["ctx"], picture_row["fits"], picture_row["endpoint"]) == ("image", None, True, a.endpoint("picture")), repr(picture_row))
check("a text model's status row says text", text_row["kind"] == "text" and text_row["ctx"] == variant["ctx"])
# An edit model says so in its status row; only an image model may be one.
editor_manifest = dict(picture_manifest, recipe=dict(picture, edit=True))
with patch.object(a, "unit_props", return_value={}), patch.object(a, "free_memory", return_value=(64, 48)):
  check("an edit model's status row says it edits", a.model_record("picture", editor_manifest, profile)["edit"] is True and not picture_row["edit"])
check("only an image model can be an edit model", any(".edit" in e for e in a.validate_recipe("model", dict(recipe, edit=True), {"server": runtime})))
a.begin_installing("picture-setup", picture)
check("an image model being set up is listed as one", json.loads(Path(a.state_dir(), "status.json").read_text())["models"]["picture-setup"]["kind"] == "image")
a.clear_installing("picture-setup")
check("an installing row from before kinds reads as text", a.install_row("old", {"phase": "waiting"})["kind"] == "text")

# An image model is never the agents' model: not the last one, not the default, not an overlay or pi provider.
Path(a.state_dir(), "last").unlink(missing_ok=True)
a.save_model(picture_manifest)
check("starting an image model doesn't make it the last one started", not Path(a.state_dir(), "last").exists())
a.write_atomic(os.path.join(a.state_dir(), "last"), "picture\n")
check("a last that names an image model isn't the agents' default", a.last_model_id() is None)
with patch.object(a, "known_models", return_value=["picture"]), patch.object(a, "unit_active", return_value=True):
  raises("an agent launch never falls back to a running image model", lambda: a.resolve_model(running_only=True), "No local model is running")
  raises("an image model named for an agent is refused", lambda: a.overlay_target("picture"), "image model")
  check("pi's providers leave image models out", a.local_targets() == [])
  check("start and stop still find an image model by name", a.resolve_model("picture", running_only=True)["recipe_id"] == "picture")
os.unlink(os.path.join(a.state_dir(), "last"))

# An image model is shared on the tailnet like a text one, for Fantasi on the other machines.
with patch.object(a, "shared_recipes", return_value=["picture"]):
  listed = a.shared_listing({"models": {"picture": dict(picture_row, edit=True)}, "ram_total_gib": 64}, img_catalog, profile, "me.tail.ts.net")["models"]
  check("a shared image model is listed with its kind and whether it edits", [(m["recipe"], m["kind"], m["edit"]) for m in listed] == [("picture", "image", True)], repr(listed))
  check("and lists no reasoning efforts, having none", "reasoning_efforts" not in listed[0], repr(listed))
with patch.object(a, "shared_recipes", return_value=["thinker"]):
  efforts_catalog = SimpleNamespace(recipes={"thinker": {"name": "T", "runtime": "none", "reasoning_efforts": ["low", "high"]}}, runtimes={})
  thinker = a.shared_listing({"models": {"thinker": dict(picture_row, kind="text")}, "ram_total_gib": 64}, efforts_catalog, profile, "me.tail.ts.net")["models"]
  check("a shared text model lists the efforts its recipe takes", [m.get("reasoning_efforts") for m in thinker] == [["low", "high"]], repr(thinker))
  with patch.object(a, "load_model", return_value={"recipe": {"name": "T", "runtime": "none", "reasoning_efforts": ["high"]}, "variant": {"ctx": 8, "args": []}, "runtime": {}}):
    thinker = a.shared_listing({"models": {"thinker": dict(picture_row, kind="text")}, "ram_total_gib": 64}, efforts_catalog, profile, "me.tail.ts.net")["models"]
  check("and the ones it was set up with, when a newer catalog says otherwise", [m.get("reasoning_efforts") for m in thinker] == [["high"]], repr(thinker))
with patch.object(a, "shared_recipes", return_value=["picture"]):
  handlers.clear()
  with patch.object(a, "tailscale", side_effect=fake_tailscale), patch.object(a, "tailscale_status", return_value=ts_status), patch.object(a, "systemctl", return_value=SimpleNamespace(returncode=0, stderr="")):
    a.publish_shares({"models": {"picture": picture_row}, "ram_total_gib": 64}, img_catalog, profile, force=True)
  check("and gets a tailnet route", "/local-ai/picture" in handlers, repr(handlers))
# A paired host lists each shared model's speeds for the GPU that model runs on: single-node
# recipes match the single GPU rather than the pair GPU that outranks it in choose_gpu().
pair_meas_dir = Path(os.environ["HOME"], "pair-shared-catalog")
(pair_meas_dir / "measurements").mkdir(parents=True)
(pair_meas_dir / "measurements" / "single.toml").write_text("[long]\ndecode_tok_s = 52.2\nprefill_tok_s = 3033.0\n")
(pair_meas_dir / "measurements" / "pair.toml").write_text("[long]\ndecode_tok_s = 64.8\nprefill_tok_s = 1095.5\n")
(pair_meas_dir / "measurements" / "cpu.toml").write_text("[long]\ndecode_tok_s = 12.5\nprefill_tok_s = 80.0\n")
single_rt = dict(runtime, gpus=["nvidia-gb10"])
pair_rt = dict(runtime, gpus=["nvidia-gb10-pair"], pair=True)
cpu_rt = dict(runtime, gpus=["cpu"], run={"tmpfs": "/tmp"})
single_rec = dict(recipe, runtime="single", hardware=[{"gpu": "nvidia-gb10", "measured": "measurements/single.toml"}])
pair_rec = dict(recipe, runtime="pair", hardware=[{"gpu": "nvidia-gb10-pair", "measured": "measurements/pair.toml"}])
cpu_rec = dict(recipe, runtime="cpu", hardware=[{"gpu": "cpu", "measured": "measurements/cpu.toml"}])
pair_shared_catalog = SimpleNamespace(root=str(pair_meas_dir),
                                      recipes={"single": single_rec, "pair": pair_rec, "cpu-only": cpu_rec},
                                      runtimes={"single": single_rt, "pair": pair_rt, "cpu": cpu_rt}, best={"class": []})
pair_shared_profile = {"platform": "aarch64-gb10", "ram_class": 128, "ram_gib": 128, "gpus": [
  {"vendor": "nvidia", "family": "nvidia-gb10", "render_node": "/dev/dri/renderD128", "memory_gib": 110, "max_memory_gib": 110, "unified": True},
  {"vendor": "nvidia", "family": "nvidia-gb10-pair", "render_node": "/dev/dri/renderD128", "memory_gib": 220, "max_memory_gib": 220, "unified": True, "nodes": 2},
]}
shared_rows = {rid: dict(text_row, recipe=rid, name=rid) for rid in ("single", "pair", "cpu-only")}
with patch.object(a, "shared_recipes", return_value=["single", "pair", "cpu-only"]), patch.object(a, "load_model", return_value=None):
  pair_listed = {m["recipe"]: (m["decode_tok_s"], m["prefill_tok_s"]) for m in a.shared_listing({"models": shared_rows, "ram_total_gib": 128}, pair_shared_catalog, pair_shared_profile, "spark.tail.ts.net")["models"]}
check("a paired host publishes each shared model's own GPU measurement, including single-node and CPU recipes",
      pair_listed == {"single": (52.2, 3033.0), "pair": (64.8, 1095.5), "cpu-only": (12.5, 80.0)}, repr(pair_listed))
with patch.object(a, "shared_recipes", return_value=["single"]), patch.object(a, "load_model", return_value={"gpu": "nvidia-gb10", "recipe": single_rec, "runtime": single_rt, "variant": variant}):
  single_listed = a.shared_listing({"models": {"single": shared_rows["single"]}, "ram_total_gib": 128}, pair_shared_catalog, pair_shared_profile, "spark.tail.ts.net")["models"]
check("a shared model's manifest GPU selects its measurement on a paired host",
      [(m["decode_tok_s"], m["prefill_tok_s"]) for m in single_listed] == [(52.2, 3033.0)], repr(single_listed))
with patch.object(a, "shared_recipes", return_value=["cpu-only"]), patch.object(a, "load_model", return_value={"gpu": "cpu", "recipe": cpu_rec, "runtime": cpu_rt, "variant": variant}):
  cpu_listed = a.shared_listing({"models": {"cpu-only": shared_rows["cpu-only"]}, "ram_total_gib": 128}, pair_shared_catalog, {"platform": "x86", "ram_class": 128, "ram_gib": 128, "gpus": []}, "host.tail.ts.net")["models"]
check("a host with no supported GPU still publishes a shared CPU model's measurement",
      [(m["decode_tok_s"], m["prefill_tok_s"]) for m in cpu_listed] == [(12.5, 80.0)], repr(cpu_listed))
peer = a.clean_listing({"schema": a.NETWORK_SCHEMA, "models": [dict(listed[0]), {"recipe": "old", "name": "Old"}]}, "me.tail.ts.net")["models"]
check("a peer's listing keeps an image model's kind, and a row without one is text", [(m["kind"], m["edit"]) for m in peer] == [("image", True), ("text", False)], repr(peer))
image_remote = a.remote_record("spark", "spark.tail.ts.net", peer[0], True, 128, 0)
with patch.object(a, "resolve_remote", return_value=image_remote):
  raises("a paired host's image model is refused as an agent's", lambda: a.overlay_target("spark/picture"), "image model")
with patch.object(a, "load_remotes", return_value={"spark": {"host": "spark"}}), patch.object(a, "load_network", return_value={"hosts": {}, "models": {"spark/picture": image_remote}}):
  check("nor is it one of pi's providers", a.remote_targets() == [])

# sd-server checks the status of the startup model, which newer builds load on demand.
status_url = f"http://127.0.0.1:{a.port_for('picture')}/sdcpp/v1/models/status"
with patch.object(a, "http_status", side_effect=[(401, b""), (200, b'{"state": "ready", "model": "sd-cpp-local"}')]) as http:
  a.post_start_checks("picture", "test-key", sd_rt)
check("an sd-server is checked by its model status, without and then with the key",
      [call.args for call in http.call_args_list] == [(status_url,), (status_url, "test-key")], repr(http.call_args_list))
with patch.object(a, "http_status", side_effect=[(401, b""), (200, b'{"state": "configured", "origin": "command_line"}')]):
  a.post_start_checks("picture", "test-key", sd_rt)
for name, answers, message in (("that answers without the key", [(200, b'{"state": "ready"}')], "doesn't enforce its key"),
                               ("whose model isn't ready", [(401, b""), (200, b'{"state": "loading"}')], "loading, not ready"),
                               ("without the startup model", [(401, b""), (200, b'{"state": "configured"}')], "configured, not ready"),
                               ("that answers no status", [(401, b""), (200, b"not json")], "unknown state")):
  with patch.object(a, "http_status", side_effect=answers):
    raises(f"an sd-server {name} is refused", lambda: a.post_start_checks("picture", "test-key", sd_rt), message)
os.unlink(a.model_manifest_path("picture"))

# A music model runs on acestep.cpp's ace-server, which takes the folder holding its models and
# loads one only when asked for a song: it's ready when it has found every model a song takes.
ace_rt = {"image": "registry.example/test/ace@sha256:" + "e" * 64, "tier": "omarchy", "api": "acestep", "port": 8085,
          "health": {"probe": ["curl", "http://127.0.0.1:8085/health"]}, "command": ["ace-server"],
          "reserved": ["--port", "ACE_API_KEY"], "run": {"devices": ["render"], "tmpfs": "/tmp"}, "gpus": ["amd"],
          "inputs": {"model": {"arg": "--models"}, "key": {"env": "ACE_API_KEY"}}}
song = {"name": "Song", "kind": "music", "runtime": "ace", "hardware": recipe["hardware"],
        "artifacts": [{"repo": "test/ace", "revision": "a" * 40, "license": "mit", "files": ["lm.gguf", "dit.gguf"], "dest": "acestep", "model": "."}],
        "variant": [picture_variant]}
check("a music runtime and a music recipe validate, without an alias or a context", not a.validate_runtime("ace", ace_rt) and not a.validate_recipe("song", song, {"ace": ace_rt}),
      "\n".join(a.validate_runtime("ace", ace_rt) + a.validate_recipe("song", song, {"ace": ace_rt})))
ace_tree = [{"type": "file", "path": name, "size": 1, "lfs": {"oid": oid * 64, "size": 1}} for name, oid in (("lm.gguf", "7"), ("dit.gguf", "8"))]
with patch.object(a, "hf_tree", return_value=ace_tree):
  song_files, song_roles = a.build_artifacts(song)
_, song_argv, _, _ = a.server_invocation(ace_rt, song, picture_variant, song_roles, "song")
check("a music model's folder reaches the server", song_argv == ["ace-server", "--models", "/models/acestep"], repr(song_argv))
props_url = f"http://127.0.0.1:{a.port_for('song')}/props"
found = b'{"models": {"lm": ["lm.gguf"], "embedding": ["te.gguf"], "dit": ["dit.gguf"], "vae": ["vae.gguf"]}}'
with patch.object(a, "http_status", side_effect=[(401, b""), (200, found)]) as http:
  a.post_start_checks("song", "test-key", ace_rt)
check("an ace-server is checked by the models it found, without and then with the key",
      [call.args for call in http.call_args_list] == [(props_url,), (props_url, "test-key")], repr(http.call_args_list))
for name, answers, message in (("that answers without the key", [(200, found)], "doesn't enforce its key"),
                               ("missing a model a song takes", [(401, b""), (200, b'{"models": {"lm": ["lm.gguf"], "embedding": [], "dit": ["dit.gguf"]}}')], "found no embedding, vae model"),
                               ("that lists no models", [(401, b""), (200, b"not json")], "found no lm, embedding, dit, vae model")):
  with patch.object(a, "http_status", side_effect=answers):
    raises(f"an ace-server {name} is refused", lambda: a.post_start_checks("song", "test-key", ace_rt), message)

# The catalog's ACE-Step Vulkan recipe uses 256-frame VAE tiles on unified GPUs (to stay within
# amdgpu's compute ring timeout on APUs like Radeon 780M / 860M) while discrete cards take the
# discrete variant without --vae-chunk.
ace_cat = a.load_catalog_dir(os.environ["ENGINE_ROOT"])
ace_errors = ace_cat.errors()
check("catalog validates with ACE-Step unified VAE chunk override", not ace_errors, "\n".join(ace_errors))
ace_rid = "ace-step-1.5-turbo-acestep"
ace_recipe = ace_cat.recipes[ace_rid]
ace_runtime = ace_cat.runtimes[ace_recipe["runtime"]]
ace_roles = {"model": "acestep"}
for unified_name, unified_gpu in (
  ("Radeon 780M (amd-gfx1103)",
   {"vendor": "amd", "family": "amd-gfx1103", "render_node": "/dev/dri/renderD128",
    "vram_gib": 0.5, "gtt_gib": 22.63, "unified": True, "memory_gib": 23.13, "max_memory_gib": 24.5, "sysfs": ""}),
  ("Strix Point (amd-strix-point)",
   {"vendor": "amd", "family": "amd-strix-point", "render_node": "/dev/dri/renderD128",
    "vram_gib": 0.5, "gtt_gib": 22.63, "unified": True, "memory_gib": 23.13, "max_memory_gib": 24.5, "sysfs": ""}),
):
  unified_profile = {"platform": "x86", "ram_class": 32, "ram_gib": 31.5, "gpus": [unified_gpu]}
  ace_uv, ace_ureason = a.compatibility(ace_cat, ace_rid, unified_profile, unified_gpu)
  check(f"{unified_name} picks the unified ACE-Step variant with --vae-chunk 256",
        ace_uv is not None and not ace_ureason and not a.discrete_variant(ace_uv)
        and ace_uv.get("args") == ["--vae-chunk", "256"],
        repr((ace_uv, ace_ureason)))
  _, ace_uargv, _, _ = a.server_invocation(ace_runtime, ace_recipe, ace_uv, ace_roles, ace_rid)
  check(f"{unified_name} passes --vae-chunk 256 to ace-server",
        ace_uargv == ["ace-server", "--host", "0.0.0.0", "--port", "8085", "--models", "/models/acestep", "--vae-chunk", "256"],
        repr(ace_uargv))
  ace_uunit = a.render_container(ace_rid, ace_recipe, ace_runtime, ace_uv, ace_roles, unified_gpu, "a" * 16)
  ace_uexec = next((line for line in ace_uunit.splitlines() if line.startswith("Exec=")), "")
  check(f"{unified_name} Quadlet Exec line includes --vae-chunk 256",
        '"--vae-chunk" "256"' in ace_uexec, repr(ace_uexec))
rx_gpu = {"vendor": "amd", "family": "amd-gfx1200", "render_node": "/dev/dri/renderD128",
          "vram_gib": 15.92, "gtt_gib": 0, "unified": False, "memory_gib": 15.92,
          "max_memory_gib": 15.92, "vram_class": 16, "sysfs": ""}
rx_profile = {"platform": "x86", "ram_class": 32, "ram_gib": 32.0, "gpus": [rx_gpu]}
ace_dv, ace_dreason = a.compatibility(ace_cat, ace_rid, rx_profile, rx_gpu)
check("RX 9060 XT (amd-gfx1200) picks the discrete ACE-Step variant without --vae-chunk",
      ace_dv is not None and not ace_dreason and a.discrete_variant(ace_dv) and "args" not in ace_dv,
      repr((ace_dv, ace_dreason)))
_, ace_dargv, _, _ = a.server_invocation(ace_runtime, ace_recipe, ace_dv, ace_roles, ace_rid)
check("RX 9060 XT runs ace-server without --vae-chunk 256",
      ace_dargv == ["ace-server", "--host", "0.0.0.0", "--port", "8085", "--models", "/models/acestep"]
      and "--vae-chunk" not in ace_dargv,
      repr(ace_dargv))
ace_dunit = a.render_container(ace_rid, ace_recipe, ace_runtime, ace_dv, ace_roles, rx_gpu, "a" * 16)
ace_dexec = next((line for line in ace_dunit.splitlines() if line.startswith("Exec=")), "")
check("RX 9060 XT Quadlet Exec line omits --vae-chunk",
      ace_dexec.startswith('Exec="ace-server"') and "--vae-chunk" not in ace_dexec,
      repr(ace_dexec))
small_vram_gpu = dict(rx_gpu, vram_gib=6.0, memory_gib=6.0, max_memory_gib=6.0, vram_class=8)
check("ACE-Step variants do not cross over between discrete and unified GPUs when memory falls short",
      a.pick_variant(ace_recipe, dict(rx_profile, ram_gib=10.0), rx_gpu)[0] is None
      and a.pick_variant(ace_recipe, dict(rx_profile, gpus=[small_vram_gpu]), small_vram_gpu)[0] is None
      and a.pick_variant(ace_recipe, dict(unified_profile, ram_gib=14.0), unified_gpu)[0] is None)

# Stable Audio 3 music runtime: api = "sa3" checks /props for dit, decoder, text_encoder, tokenizer,
# and vocals = false marks an instrumental-only music recipe.
sa3_cuda_rt = {"image": "registry.example/test/sa3-cuda@sha256:" + "d" * 64, "tier": "omarchy", "api": "sa3", "port": 8085,
               "health": {"probe": ["curl", "http://127.0.0.1:8085/health"]}, "command": ["sa3-server"],
               "reserved": ["--port", "SA3_API_KEY"], "run": {"devices": ["cdi-nvidia"], "tmpfs": "/tmp"}, "gpus": ["nvidia-gb10"],
               "inputs": {"model": {"arg": "--models"}, "key": {"env": "SA3_API_KEY"}}}
sa3_cuda_song = {"name": "Stable Audio 3 Medium", "vendor": "stability", "kind": "music", "vocals": False, "runtime": "sa3-cuda",
                 "hardware": [{"gpu": "nvidia-n1x", "measured": "measurements/model.toml"}],
                 "artifacts": [{"repo": "test/sa3", "revision": "a" * 40, "license": "other", "files": ["dit.gguf"], "dest": "sa3", "model": "."}],
                 "variant": [picture_variant]}
check("an sa3 music runtime and instrumental recipe validate",
      not a.validate_runtime("sa3-cuda", sa3_cuda_rt) and not a.validate_recipe("sa3-song-cuda", sa3_cuda_song, {"sa3-cuda": sa3_cuda_rt}),
      "\n".join(a.validate_runtime("sa3-cuda", sa3_cuda_rt) + a.validate_recipe("sa3-song-cuda", sa3_cuda_song, {"sa3-cuda": sa3_cuda_rt})))
check("vocals is only for music recipes", any(".vocals" in e for e in a.validate_recipe("model", dict(recipe, vocals=False), {"server": runtime})))
sa3_found = b'{"models": {"dit": ["dit.gguf"], "decoder": ["same.gguf"], "text_encoder": ["t5.gguf"], "tokenizer": ["vocab.gguf"]}}'
with patch.object(a, "http_status", side_effect=[(401, b""), (200, sa3_found)]):
  a.post_start_checks("sa3-song-cuda", "test-key", sa3_cuda_rt)
with patch.object(a, "http_status", side_effect=[(401, b""), (200, b'{"models": {"dit": ["dit.gguf"]}}')]):
  raises("an sa3-server missing parts is refused", lambda: a.post_start_checks("sa3-song-cuda", "test-key", sa3_cuda_rt), "found no decoder, text_encoder, tokenizer model")
sa3_inst_rec = a.begin_installing("sa3-song-cuda", sa3_cuda_song)
sa3_inst_row = a.install_row("sa3-song-cuda", sa3_inst_rec)
check("an installing instrumental music recipe keeps vocals = False",
      sa3_inst_rec.get("vocals") is False and sa3_inst_row.get("vocals") is False, repr((sa3_inst_rec, sa3_inst_row)))
a.clear_installing("sa3-song-cuda")

# A CPU-only music model (Stable Audio 3): runs with gpus = ["cpu"], no GPU devices, peak_gpu_gib = 0,
# vocals = false, stays available on machines with no supported GPU, and yields to a GPU build of
# the same model when one runs on the machine.
sa3_rt = {"image": "registry.example/test/sa3@sha256:" + "d" * 64, "tier": "omarchy", "api": "sa3", "port": 8085,
          "health": {"probe": ["curl", "http://127.0.0.1:8085/health"]}, "command": ["sa3-server"],
          "reserved": ["--port", "SA3_API_KEY"], "run": {"tmpfs": "/tmp"}, "gpus": ["cpu"],
          "inputs": {"model": {"arg": "--models"}, "key": {"env": "SA3_API_KEY"}}}
sa3_variant = {"peak_ram_gib": 4, "peak_gpu_gib": 0}
sa3_song = {"name": "Stable Audio 3 Medium", "vendor": "stability", "kind": "music", "vocals": False, "runtime": "sa3",
            "hardware": [{"gpu": "cpu", "measured": "measurements/model.toml"}],
            "artifacts": [{"repo": "test/sa3", "revision": "a" * 40, "license": "other", "files": ["dit.tflite"], "dest": "sa3", "model": "."}],
            "variant": [sa3_variant]}
check("a CPU music runtime and instrumental recipe validate",
      not a.validate_runtime("sa3", sa3_rt) and not a.validate_recipe("sa3-song", sa3_song, {"sa3": sa3_rt}),
      "\n".join(a.validate_runtime("sa3", sa3_rt) + a.validate_recipe("sa3-song", sa3_song, {"sa3": sa3_rt})))
check("a CPU runtime rejects GPU devices", any("can't use GPU devices" in e for e in a.validate_runtime("sa3", dict(sa3_rt, run={"devices": ["render"]}))))
cpu_only_profile = {"platform": "x86", "ram_class": 32, "ram_gib": 16, "gpus": []}
cpu_catalog = SimpleNamespace(root=str(repo), recipes={"model": recipe, "sa3-song": sa3_song, "sa3-song-cuda": sa3_cuda_song},
                              runtimes={"server": runtime, "sa3": sa3_rt, "sa3-cuda": sa3_cuda_rt}, best={"class": []})
cpu_rows = {row["id"]: row for row in a.recipe_listing(cpu_catalog, cpu_only_profile)}
check("a CPU recipe is available on a machine with no supported GPU, while GPU recipes stay unavailable",
      cpu_rows["sa3-song"]["available"] and cpu_rows["sa3-song"]["vocals"] is False and not cpu_rows["model"]["available"] and not cpu_rows["sa3-song-cuda"]["available"], repr(cpu_rows))
check("a CPU recipe doesn't fit when RAM is below peak plus desktop reserve",
      not {row["id"]: row for row in a.recipe_listing(cpu_catalog, dict(cpu_only_profile, ram_gib=8))}["sa3-song"]["available"])
gb10_profile = {"platform": "aarch64-gb10", "ram_class": 128, "ram_gib": 128,
                "gpus": [{"vendor": "nvidia", "family": "nvidia-gb10", "render_node": "/dev/dri/renderD128", "memory_gib": 110, "max_memory_gib": 110, "unified": True}]}
gb10_rows = {row["id"]: row for row in a.recipe_listing(cpu_catalog, gb10_profile)}
check("when a GPU build of the same model fits, the CPU fallback yields to it in listings",
      gb10_rows["sa3-song-cuda"]["available"] and not gb10_rows["sa3-song"]["available"], repr(gb10_rows))
sa3_manifest = {"schema": 1, "recipe_id": "sa3-song", "recipe": sa3_song, "runtime": sa3_rt, "runtime_id": "sa3", "image": sa3_rt["image"],
                "variant": sa3_variant, "files": [], "roles": {"model": "sa3"}, "fileset": "d" * 16, "gpu": "cpu", "profile": cpu_only_profile}
with patch.object(a, "unit_props", return_value={}), patch.object(a, "free_memory", return_value=(10, 16)):
  sa3_row = a.model_record("sa3-song", sa3_manifest, cpu_only_profile)
check("a CPU music model's status row carries vocals = False and fits by RAM",
      sa3_row["kind"] == "music" and sa3_row["vocals"] is False and sa3_row["fits"] is True, repr(sa3_row))
sa3_unit = a.render_container("sa3-song", sa3_song, sa3_rt, sa3_variant, {"model": "sa3"}, a.cpu_device(cpu_only_profile), "d" * 16)
check("a CPU container unit adds no GPU devices", "AddDevice=" not in sa3_unit and "Tmpfs=/tmp" in sa3_unit)

# Vulkan Stable Audio 3 runtime for AMD GPUs: render node, tmpfs, api = "sa3", multi-artifact dir.
sa3_vk_rt = {"image": "registry.example/test/sa3-vulkan@sha256:" + "e" * 64, "tier": "omarchy", "api": "sa3", "port": 8085,
             "health": {"probe": ["curl", "http://127.0.0.1:8085/health"]}, "command": ["sa3-server"],
             "reserved": ["--port", "SA3_API_KEY"], "run": {"devices": ["render"], "group_add": "keep-groups", "tmpfs": "/tmp"},
             "gpus": ["amd"], "inputs": {"model": {"arg": "--models"}, "key": {"env": "SA3_API_KEY"}}}
sa3_vk_variant = {"peak_ram_gib": 4, "peak_gpu_gib": 4}
sa3_vk_song = {"name": "Stable Audio 3 Medium", "vendor": "stability", "kind": "music", "vocals": False, "runtime": "sa3-vulkan",
               "hardware": [{"gpu": "amd-strix-halo", "measured": "measurements/model.toml"}],
               "artifacts": [
                 {"repo": "test/sa3-m", "revision": "a" * 40, "license": "other", "files": ["dit.gguf", "same.gguf"], "dest": "sa3", "model": "."},
                 {"repo": "test/t5gemma", "revision": "b" * 40, "license": "gemma", "files": ["t5.gguf", "vocab.gguf"], "dest": "sa3"},
               ],
               "variant": [sa3_vk_variant]}
check("an AMD Vulkan sa3 runtime and multi-artifact instrumental recipe validate",
      not a.validate_runtime("sa3-vulkan", sa3_vk_rt) and not a.validate_recipe("sa3-vk-song", sa3_vk_song, {"sa3-vulkan": sa3_vk_rt}),
      "\n".join(a.validate_runtime("sa3-vulkan", sa3_vk_rt) + a.validate_recipe("sa3-vk-song", sa3_vk_song, {"sa3-vulkan": sa3_vk_rt})))
amd_profile = {"platform": "x86", "ram_class": 192, "ram_gib": 188,
               "gpus": [{"vendor": "amd", "family": "amd-strix-halo", "render_node": "/dev/dri/renderD128",
                         "vram_gib": 0.5, "gtt_gib": 180, "unified": True, "memory_gib": 180.5, "max_memory_gib": 180.5, "sysfs": ""}]}
sa3_vk_unit = a.render_container("sa3-vk-song", sa3_vk_song, sa3_vk_rt, sa3_vk_variant, {"model": "sa3"}, amd_profile["gpus"][0], "e" * 16)
check("an AMD Vulkan sa3 container unit mounts the render node and tmpfs",
      "AddDevice=/dev/dri/renderD128" in sa3_vk_unit and "Tmpfs=/tmp" in sa3_vk_unit and "--models" in sa3_vk_unit)


# A runtime's warm-up: a malformed one is refused; one prompt of the model's own vocabulary goes
# out with the key, nothing is sent without a tokenizer, and a failure doesn't fail the start.
for bad in ({"prompts": 0, "pieces": 20000}, {"prompts": 1}, {"prompts": True, "pieces": 20000}):
  changed = dict(runtime, warmup=bad)
  check(f"runtime rejects warmup {bad}", any(".warmup" in e for e in a.validate_runtime("server", changed)))
check("an OpenAI runtime takes a warm-up", not a.validate_runtime("server", dict(runtime, warmup={"prompts": 1, "pieces": 20000})))
tok = Path(a.data_dir(), "models", "warm", "f" * 16, "model")
# A rank folder's tokenizer.json links into /models, which only resolves inside the container.
rank_tok = Path(a.data_dir(), "models", "warm", "f" * 16 + ".abc.rank0", "model")
rank_tok.mkdir(parents=True, exist_ok=True)
(rank_tok / "tokenizer.json").unlink(missing_ok=True)
(rank_tok / "tokenizer.json").symlink_to("/models/model/tokenizer.json")
tok.mkdir(parents=True, exist_ok=True)
(tok / "tokenizer.json").write_text(json.dumps({"model": {"vocab": {"\u0120river": 0, "stone": 1, "<|eos|>": 2}}}))
sent = []
class Reply:
  def __enter__(self): return self
  def __exit__(self, *exc): return False
  def read(self, *a): return b"{}"
def fake_urlopen(request, timeout=None):
  sent.append(request)
  return Reply()
published = []
def fake_urlopen_checking(request, timeout=None):
  published.append(a.warming("warm"))
  return fake_urlopen(request, timeout)
with patch.object(a.urllib.request, "urlopen", side_effect=fake_urlopen_checking):
  a.warm_up("warm", "f" * 16, "test-key", {"warmup": {"prompts": 1, "pieces": 300}}, publish=lambda: published.append("published"))
check("the model shows loading while it warms up, and running after", published[:2] == ["published", True] and not a.warming("warm"), repr(published))
body = json.loads(sent[0].data) if sent else {}
text = body.get("messages", [{}])[0].get("content", "")
check("the warm-up sends one prompt of the model's vocabulary with the key",
      len(sent) == 1 and sent[0].get_header("Authorization") == "Bearer test-key" and " river" in text and "<|eos|>" not in text and body.get("max_tokens") == 1)
sent.clear()
with patch.object(a.urllib.request, "urlopen", side_effect=fake_urlopen):
  a.warm_up("missing", "f" * 16, "test-key", {"warmup": {"prompts": 1, "pieces": 300}})
check("no tokenizer, no warm-up prompt", not sent)
with patch.object(a.urllib.request, "urlopen", side_effect=a.urllib.error.URLError("refused")):
  a.warm_up("warm", "f" * 16, "test-key", {"warmup": {"prompts": 2, "pieces": 300}})
check("a failed warm-up leaves no marker behind", not a.warming("warm"))
Path(a.warming_path("warm")).write_text("999999999\n")
check("a marker whose process is gone holds nothing back", not a.warming("warm"))
# An app holds a model while it runs; stop --unless-used leaves a held model, or one a tailnet
# machine used lately, and stops the rest. The hold ends when the holder's input closes.
holder = subprocess.Popen([sys.executable, "-I", "-c", "import sys; sys.path.insert(0, sys.argv[1]); import agent_local as a; a.resolve_model = lambda rid: {'recipe_id': rid}; sys.exit(a.main(['hold', 'held']))", os.environ["ENGINE_ROOT"]],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
for _ in range(200):
  if a.hold_exclusively("held", []) is False:
    break
  __import__("time").sleep(0.05)
Path(a.clients_path()).write_text(json.dumps({"models": {"shared": 1}}))
stopped = []
def stop_unless_used(*rids):
  with patch.object(a, "resolve_model", side_effect=lambda rid: {"recipe_id": rid}), patch.object(a, "running_models", return_value={"held", "shared", "idle"}), \
       patch.object(a, "load_catalog", return_value={}), patch.object(a, "machine_profile", return_value={}), patch.object(a, "write_status"), \
       patch.object(a, "evict_idle_weights"), patch.object(a, "stop_unit", side_effect=stopped.append):
    return a.cmd_stop(["--unless-used", *rids])
stop_unless_used()
check("stop --unless-used stops only what no app holds and no tailnet machine uses", stopped == ["idle"], repr(stopped))
stopped.clear()
stop_unless_used("idle", "idle")
check("a model named twice is stopped once", stopped == ["idle"], repr(stopped))
holder.communicate(b"", timeout=10)
stopped.clear()
stop_unless_used("held", "shared")
check("a hold ends when the holder's input closes", holder.returncode == 0 and stopped == ["held"], repr((holder.returncode, stopped)))
os.unlink(a.clients_path())

# Voice models (kind = "voice", api = "voice"): checked via /props for stt, tts, vad and turn parts,
# available on CPU-only machines, and recommended via best.toml's cpu class fallback on both
# CPU-only machines and GPU machines whose class lists no voice model of its own.
voice_requests = []
def mock_voice_request(request, timeout):
  voice_requests.append(request)
  if request.selector.endswith("/audio/speech"):
    response = io.BytesIO(b"\x00\x00")
    response.headers = {"X-Sample-Rate": "24000", "X-Elapsed-Ms": "1"}
    return response
  return io.BytesIO(b'{"text": "bonjour"}')

with patch.dict(bench.voice_transcript.__globals__, {"endpoint": lambda rid: "http://127.0.0.1:8086/v1"}), \
     patch.object(a.urllib.request, "urlopen", side_effect=mock_voice_request):
  transcript, _ = bench.voice_transcript("voice", "test-key", "fr", b"\x00\x00", 16000)
  timing, _ = bench.bench_voice("voice", "test-key", "fr", [["bonjour"]], False)
check("voice benchmarks authenticate their initial speech and transcription requests",
      transcript == "bonjour" and timing["samples"] == 3 and len(voice_requests) == 5
      and all(req.get_header("Authorization") == "Bearer test-key" for req in voice_requests))
check("voice benchmarks keep the key out of redirectable headers",
      all("Authorization" not in req.headers for req in voice_requests))

voice_rt = {"image": "registry.example/test/voice-lite@sha256:" + "f" * 64, "tier": "omarchy", "api": "voice", "port": 8086,
            "health": {"probe": ["voice-server", "--health-check", "http://127.0.0.1:8086/health"]}, "command": ["voice-server"],
            "reserved": ["--host", "--port", "--api-key-file", "VOICE_API_KEY"], "run": {"tmpfs": "/tmp"}, "gpus": ["cpu"],
            "inputs": {"model": {"arg": "--models"}, "key": {"env": "VOICE_API_KEY"}}}
voice_variant = {"peak_ram_gib": 2, "peak_gpu_gib": 0}
voice_rec = {"name": "Parakeet + Kokoro Voice", "vendor": "omarchy", "kind": "voice", "runtime": "voice-lite",
             "hardware": [{"gpu": "cpu", "measured": "measurements/model.toml"}],
             "artifacts": [
               {"repo": "test/vad", "revision": "a" * 40, "license": "mit", "files": ["onnx/model.onnx"], "dest": "voice", "model": "."},
               {"repo": "test/stt", "revision": "b" * 40, "license": "cc-by-4.0", "files": ["encoder.int8.onnx"], "dest": "voice/stt"},
               {"repo": "test/tts", "revision": "c" * 40, "license": "apache-2.0", "files": ["model.onnx"], "dest": "voice/tts"},
             ],
             "variant": [voice_variant]}
check("a CPU voice runtime and multi-artifact recipe validate",
      not a.validate_runtime("voice-lite", voice_rt) and not a.validate_recipe("parakeet-kokoro-voice", voice_rec, {"voice-lite": voice_rt}),
      "\n".join(a.validate_runtime("voice-lite", voice_rt) + a.validate_recipe("parakeet-kokoro-voice", voice_rec, {"voice-lite": voice_rt})))
voice_best = {"class": [
  dict(entry),
  {"gpu": "cpu", "ram_class": 32, "voice": ["parakeet-kokoro-voice"]},
]}
check("best.toml accepts a cpu class recommending a voice recipe",
      not a.validate_best(voice_best, {"model": recipe, "parakeet-kokoro-voice": voice_rec}),
      "\n".join(a.validate_best(voice_best, {"model": recipe, "parakeet-kokoro-voice": voice_rec})))
voice_found = b'{"models": {"stt": ["stt/encoder.int8.onnx"], "tts": ["tts/model.onnx"], "vad": ["onnx/model.onnx"], "turn": ["turn/smart-turn-v3.2-cpu.onnx"]}}'
with patch.object(a, "http_status", side_effect=[(401, b""), (200, voice_found)]):
  a.post_start_checks("parakeet-kokoro-voice", "test-key", voice_rt)
with patch.object(a, "http_status", side_effect=[(401, b""), (200, b'{"models": {"stt": ["stt/encoder.int8.onnx"], "tts": ["tts/model.onnx"], "vad": ["onnx/model.onnx"]}}')]):
  raises("a voice-server missing turn is refused", lambda: a.post_start_checks("parakeet-kokoro-voice", "test-key", voice_rt), "found no turn model for voice")
with patch.object(a, "http_status", side_effect=[(401, b""), (200, b'{"models": null}')]):
  raises("a malformed null models /props payload raises LocalError for rollback", lambda: a.post_start_checks("parakeet-kokoro-voice", "test-key", voice_rt), "found no stt, tts, vad, turn model for voice")
recognition_rt = dict(voice_rt, api="voice-recognition")
recognition_found = b'{"models": {"stt": ["stt/model.bin"], "tts": [], "vad": ["onnx/model.onnx"], "turn": ["turn/model.onnx"]}, "tts_languages": []}'
with patch.object(a, "http_status", side_effect=[(401, b""), (200, recognition_found), (503, b"")]):
  a.post_start_checks("whisper-recognition", "test-key", recognition_rt)
with patch.object(a, "http_status", side_effect=[(401, b""), (200, voice_found)]):
  raises("a recognition-only runtime rejects a server advertising speech",
         lambda: a.post_start_checks("whisper-recognition", "test-key", recognition_rt), "exposed speech")
with patch.object(a, "http_status", side_effect=[(401, b""), (200, recognition_found), (200, b"")]):
  raises("a recognition-only runtime rejects a server responding to speech requests",
         lambda: a.post_start_checks("whisper-recognition", "test-key", recognition_rt), "did not reject speech")
voice_cat = SimpleNamespace(root=str(repo), recipes={"model": recipe, "parakeet-kokoro-voice": voice_rec},
                            runtimes={"server": runtime, "voice-lite": voice_rt}, best=voice_best)
cpu_best_rid, _, _, cpu_best_gpu = a.resolve_best(voice_cat, cpu_only_profile, field="voice")
check("resolve_best picks cpu voice model on a machine with no supported GPU",
      cpu_best_rid == "parakeet-kokoro-voice" and cpu_best_gpu["family"] == "cpu", repr((cpu_best_rid, cpu_best_gpu)))
raises("resolve_best still requires a GPU for text on a CPU-only machine",
       lambda: a.resolve_best(voice_cat, cpu_only_profile, field="recipes"), "No supported GPU")
gpu_best_rid, _, _, gpu_best_gpu = a.resolve_best(voice_cat, profile, field="voice")
check("resolve_best falls back to cpu voice model when a GPU class lists no voice recipe",
      gpu_best_rid == "parakeet-kokoro-voice" and gpu_best_gpu["family"] == "cpu", repr((gpu_best_rid, gpu_best_gpu)))
localized_cpu = dict(voice_rec, name="Danish CPU", voice_languages=["da"])
with tempfile.TemporaryDirectory() as evidence:
  best_da = {"class": [{"gpu": "cpu", "ram_class": 32, "voice": {"da": ["danish-cpu"]}}]}
  evidence_path = Path(evidence) / localized_cpu["hardware"][0]["measured"]
  evidence_path.parent.mkdir()
  run_validation = lambda: a.validate_best(best_da, {"danish-cpu": localized_cpu}, evidence, {"voice-lite": voice_rt})
  check("a localized recommendation needs spoken-language evidence", any("spoken-language" in e for e in run_validation()))
  lid_evidence = (
    f'recipe = "danish-cpu"\nimage = "{voice_rt["image"]}"\nmeasured_at = "2026-12-14"\n'
    '[machine]\ngpu = "cpu"\n'
    '[voice]\nlanguage = "da"\nlanguage_id_model = "speechbrain/lang-id-voxlingua107-ecapa@0253049ae131d6a4be1c4f0d8b0ff483a0f8c8e9"\n'
    'language_id_unit = "reply"\nlanguage_id_checked = 8\nlanguage_id_matching = 8\n'
    '[recognition]\ndataset = "google/fleurs@86d16aee3bf3cff25a23a354882b8e36a721f9b1/da_dk/test-00000-of-00001.parquet"\n'
    'utterances = 930\nword_error_rate = 0.15\nfinal_p50_ms = 802.2\nfinal_p90_ms = 954.9\n'
    + "".join(f'[[artifacts]]\nrepo = "{pin["repo"]}"\nrevision = "{pin["revision"]}"\n'
              for pin in localized_cpu["artifacts"])
  )
  evidence_path.write_text(lid_evidence)
  check("a localized recommendation accepts matching evidence", not run_validation())
  evidence_path.write_text(lid_evidence.replace('utterances = 930', 'utterances = 929'))
  check("the historical Danish exception requires its complete dataset evidence", bool(run_validation()))
  evidence_path.write_text(lid_evidence.replace('word_error_rate = 0.15', 'word_error_rate = nan'))
  check("the historical Danish exception requires valid recognition results", bool(run_validation()))
  evidence_path.write_text(lid_evidence.replace("matching = 8", "matching = 7"))
  check("a localized recommendation requires every checked sample to match",
        any("spoken-language" in e for e in run_validation()))
  evidence_path.write_text(lid_evidence.replace('repo = "test/tts"', 'repo = "test/other-tts"'))
  check("language evidence must match the recipe's weights", any("spoken-language" in e for e in run_validation()))
  evidence_path.write_text(lid_evidence.replace('language_id_unit = "reply"', 'language_id_unit = "clause"'))
  check("language evidence classifies complete replies", any("spoken-language" in e for e in run_validation()))
  localized_ar = dict(localized_cpu, voice_languages=["ar"])
  best_ar = {"class": [{"gpu": "cpu", "ram_class": 32, "voice": {"ar": ["arabic-cpu"]}}]}
  check_ar = lambda: a.validate_best(best_ar, {"arabic-cpu": localized_ar}, evidence, {"voice-lite": voice_rt})
  ar_lid = lid_evidence.replace('"danish-cpu"', '"arabic-cpu"').replace('language = "da"', 'language = "ar"')
  evidence_path.write_text(ar_lid)
  check("a new spoken recommendation also requires recognition and round-trip evidence", bool(check_ar()))
  split, samples, digest = a.VOICE_FLEURS_TEST["ar"]
  ar_evidence = ar_lid.replace('[voice]\n',
    '[voice]\nspeech_available = true\n'
    f'stt_split = "{split}"\nstt_samples = {samples}\nstt_revision = "{a.VOICE_FLEURS_REVISION}"\n'
    f'stt_sha256 = "{digest}"\nstt_metric = "wer"\nstt_error = 0.15\nstt_p50_ms = 340.0\nstt_p90_ms = 520.0\n'
    'roundtrip_metric = "wer"\nroundtrip_error = 0.2\n')
  evidence_path.write_text(ar_evidence)
  check("a spoken recommendation accepts pinned recognition and complete reply evidence", not check_ar())
  evidence_path.write_text(ar_evidence.replace('roundtrip_error = 0.2', 'roundtrip_error = nan'))
  check("a spoken recommendation rejects invalid round-trip evidence", bool(check_ar()))
recognition_recipe = dict(voice_rec, runtime="voice-recognition", voice_languages=["ja"], artifacts=voice_rec["artifacts"][:2])
recognition_best = {"class": [{"gpu": "cpu", "ram_class": 32, "voice": {"ja": ["whisper-recognition"]}}]}
with tempfile.TemporaryDirectory() as evidence:
  evidence_path = Path(evidence) / recognition_recipe["hardware"][0]["measured"]
  evidence_path.parent.mkdir()
  split, samples, digest = a.VOICE_FLEURS_TEST["ja"]
  stt_evidence = (
    f'recipe = "whisper-recognition"\nimage = "{recognition_rt["image"]}"\n'
    '[machine]\ngpu = "cpu"\n[voice]\nlanguage = "ja"\nspeech_available = false\n'
    f'stt_split = "{split}"\nstt_samples = {samples}\nstt_revision = "{a.VOICE_FLEURS_REVISION}"\n'
    f'stt_sha256 = "{digest}"\nstt_metric = "cer"\nstt_error = 0.15\nstt_p50_ms = 340.0\nstt_p90_ms = 520.0\n'
    + "".join(f'[[artifacts]]\nrepo = "{pin["repo"]}"\nrevision = "{pin["revision"]}"\n'
              for pin in recognition_recipe["artifacts"])
  )
  check_stt = lambda: a.validate_best(recognition_best, {"whisper-recognition": recognition_recipe},
                                      evidence, {"voice-recognition": recognition_rt})
  evidence_path.write_text(stt_evidence)
  check("recognition-only accepts the pinned complete Japanese FLEURS test split", not check_stt())
  for label, source, invalid in (
    ("another image", recognition_rt["image"], recognition_rt["image"][:-1] + "0"),
    ("another GPU", 'gpu = "cpu"', 'gpu = "nvidia-gb10"'),
    ("another locale", 'language = "ja"', 'language = "ko"'),
    ("another dataset revision", a.VOICE_FLEURS_REVISION, "0" * 40),
    ("another file hash", digest, "0" * 64),
    ("another split", f'stt_split = "{split}"', 'stt_split = "de_de"'),
    ("an incomplete split", f"stt_samples = {samples}", f"stt_samples = {samples - 1}"),
    ("a non-integer count", f"stt_samples = {samples}", f"stt_samples = {samples}.0"),
    ("the wrong metric", 'stt_metric = "cer"', 'stt_metric = "wer"'),
    ("a negative error rate", "stt_error = 0.15", "stt_error = -0.1"),
    ("an error rate of one", "stt_error = 0.15", "stt_error = 1"),
    ("zero latency", "stt_p50_ms = 340.0", "stt_p50_ms = 0"),
    ("reversed latency percentiles", "stt_p90_ms = 520.0", "stt_p90_ms = 300.0"),
    ("non-finite latency", "stt_p90_ms = 520.0", "stt_p90_ms = inf"),
    ("advertised speech", "speech_available = false", "speech_available = true"),
  ):
    evidence_path.write_text(stt_evidence.replace(source, invalid, 1))
    check(f"recognition-only rejects {label}", any("recognition measurement" in e for e in check_stt()))
  wrong_parquet = Path(evidence) / f"{split}.parquet"
  wrong_parquet.write_bytes(b"invalid FLEURS input")
  raises("benchmark rejects an unpinned parquet before parsing",
         lambda: bench.bench_voice_recognition("whisper-recognition", "test-key", "ja", str(wrong_parquet)),
         "does not match FLEURS revision")
localized_gpu = dict(voice_rec, name="Danish GPU", runtime=recipe["runtime"], voice_languages=["da"],
                     variant=[{"peak_ram_gib": 8192, "peak_gpu_gib": 8192}])
gpu_voice_class = dict(entry, voice={"da": ["danish-gpu"]})
localized_best = {"class": [
  gpu_voice_class,
  {"gpu": "cpu", "ram_class": 32, "voice": {"en": ["parakeet-kokoro-voice"], "da": ["danish-cpu"]}},
  {"gpu": "cpu", "ram_class": 64, "voice": {"en": ["parakeet-kokoro-voice"]}},
]}
localized_cat = SimpleNamespace(root=voice_cat.root, runtimes=voice_cat.runtimes, best=localized_best,
                               recipes={**voice_cat.recipes, "danish-cpu": localized_cpu, "danish-gpu": localized_gpu})
check("a voice language inherits its own list from a smaller class",
      a.match_class(localized_best, profile, a.cpu_device(profile), "voice", "en")["ram_class"] == 64
      and a.match_class(localized_best, profile, a.cpu_device(profile), "voice", "da")["ram_class"] == 32)
disabled_voice = {"class": [*localized_best["class"][:2], {"gpu": "cpu", "ram_class": 64, "voice": []}]}
check("an empty voice list masks inherited voice recipes in every language",
      all(a.match_class(disabled_voice, profile, a.cpu_device(profile), "voice", lang) is None for lang in ("en", "da")))
check("an oversized Danish GPU voice falls back to the Danish CPU voice",
      a.resolve_best(localized_cat, profile, field="voice", language="da")[0] == "danish-cpu")
raises("a missing voice language has no English fallback",
       lambda: a.resolve_best(localized_cat, cpu_only_profile, field="voice", language="sv"),
       "No voice model is recommended for sv")
voice_cpu_rows = {row["id"]: row for row in a.recipe_listing(voice_cat, cpu_only_profile)}
check("recipe_listing marks the cpu voice pick as best and available on a CPU-only machine",
      voice_cpu_rows["parakeet-kokoro-voice"]["available"] and voice_cpu_rows["parakeet-kokoro-voice"]["best"], repr(voice_cpu_rows))

# A first setup chooses its variant again after the download, when free memory may have dropped (#265).
drop_gpu = {"vendor": "amd", "family": "amd-gfx1200", "unified": False, "vram_gib": 16.0, "memory_gib": 16.0,
            "max_memory_gib": 16.0, "vram_class": 16, "render_node": "/dev/dri/renderD128"}
drop_profile = {"platform": "x86", "ram_class": 64, "ram_gib": 64.0, "gpus": [drop_gpu]}
drop_big = {"ctx": 65536, "peak_ram_gib": 4, "peak_gpu_gib": 15}
drop_small = {"ctx": 65536, "peak_ram_gib": 4, "peak_gpu_gib": 12}
drop_short = {"ctx": 32768, "peak_ram_gib": 4, "peak_gpu_gib": 12}
drop_catalog = SimpleNamespace(root=img_catalog.root, runtimes={"server": runtime}, best={"class": []}, recipes={
  "drop-same": dict(recipe, variant=[drop_big, drop_small]), "drop-short": dict(recipe, variant=[drop_big, drop_short])})
def setup_after_drop(argv, after, before=15.5, held=0.0):
  """The variant a first setup keeps, and whether it started, when free VRAM changes during its download."""
  rid = argv[-1]
  free = [before]
  def download(*_, **__):
    free[0] = after
    return "d" * 16
  with a.contextlib.ExitStack() as stack:
    for name, value in (("load_catalog", drop_catalog), ("machine_profile", drop_profile), ("preflight", None), ("build_artifacts", ([], {"model": "model.gguf"})),
                        ("ensure_key", "test-key"), ("ensure_image", None), ("unit_active", False), ("local_held_vram_gib", held), ("reclaim_page_cache", None),
                        ("write_unit_files", None), ("refresh_list_cache", None), ("write_status", None), ("prune_filesets", None), ("top_memory_users", "desktop (3 GiB)")):
      stack.enter_context(patch.object(a, name, return_value=value))
    stack.enter_context(patch.object(a, "free_memory", side_effect=lambda _: (40.0, free[0])))
    stack.enter_context(patch.object(a, "materialize", side_effect=download))
    stack.enter_context(patch.object(a, "activate", side_effect=lambda manifest, *_, **__: manifest.update(observed={"load_seconds": 1.0})))
    stack.enter_context(patch.object(a, "memory_used_gib", return_value=1))
    stack.enter_context(patch.object(a.time, "sleep"))
    a.cmd_use(argv)
  manifest = a.load_model(rid)
  os.unlink(a.model_manifest_path(rid))
  return manifest["variant"], not manifest.get("unchecked"), manifest
kept, started, manifest = setup_after_drop(["drop-same"], 13.0)
check("a first setup starts the smaller variant when VRAM fills during its download, with no update to the larger one",
      kept == drop_small and started and a.pending_update(manifest, drop_catalog, drop_profile) is None)
for label, argv, after, held, expected in (
  ("keeps its variant while there is room", ["drop-same"], 15.5, 0.0, (drop_big, True)),
  ("keeps its variant, stopped, when local models hold the room it needs", ["drop-same"], 12.0, 4.0, (drop_big, False)),
  ("starts the smaller variant when stopping local models would not be enough", ["drop-same"], 12.0, 2.0, (drop_small, True)),
  ("keeps its variant, stopped, when nothing smaller fits", ["drop-same"], 8.0, 0.0, (drop_big, False)),
  ("keeps its context", ["drop-short"], 13.0, 0.0, (drop_big, False)),
  ("for Voice never waits for local models", ["--for-voice", "drop-same"], 13.0, 4.0, (drop_small, True)),
  ("for Voice may shorten its context", ["--for-voice", "drop-short"], 13.0, 0.0, (drop_short, True)),
  ("for Voice keeps a context named with --ctx", ["--for-voice", "--ctx", "65536", "drop-short"], 13.0, 0.0, (drop_big, False)),
):
  result = setup_after_drop(argv, after, held=held)[:2]
  check(f"a first setup {label}", result == expected, repr(result))

# The images a change builds in CI.
workflows = Path(os.environ["ENGINE_ROOT"]) / ".github"
if (workflows / "images.py").is_file():
  spec = importlib.util.spec_from_file_location("ci_images", workflows / "images.py")
  ci = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(ci)
  ci_table = json.loads((workflows / "images.json").read_text())
  folders = {path.name for path in (workflows.parent / "images").iterdir() if path.is_dir()}
  check("CI has runners and a check for every image, and no others", folders == {ci.folder(name) for name in ci_table}
        and all(row["check"] and row["runners"] and set(row["runners"]) <= set(ci.RUNNERS) for row in ci_table.values()), repr(folders ^ set(ci_table)))
  check("a change to one image builds that image", ci.changed_images(["images/gufo/Containerfile", "README.md"], ci_table, ci_table) == {"gufo"})
  check("a change to a file other images take builds them too", ci.changed_images(["images/voice-lite/voice_cpu.py"], ci_table, ci_table) == {"voice-lite", "voice-danish-cpu"})
  edited = dict(ci_table, sdcpp=dict(ci_table["sdcpp"], check="old"))
  check("a change to one image's runners or check builds that image", ci.changed_images([ci.TABLE], ci_table, edited) == {"sdcpp"})
  removed = ci_table.copy()
  del removed["voice-lite-kokoro-cuda"]
  check("removing a row still selects the image for the missing runner check",
        ci.changed_images([ci.TABLE], removed, ci_table) == {"voice-lite-kokoro-cuda"})
  check("a change to the workflow builds the sample, not everything", ci.changed_images([".github/workflows/images.yml"], ci_table, ci_table) == set(ci.SAMPLE) <= set(ci_table))
  jobs, joined = ci.matrices({"voice-lite", "gufo"}, ci_table, ci.FORK_RUNNERS)
  check("a multi-arch image builds per architecture and is joined, on a fork's own machines", [job["arch"] for job in jobs] == ["", "amd64", "arm64"]
        and joined == [{"name": "voice-lite"}] and all("untrusted" in job["runner"] for job in jobs), repr(jobs))

# Every image that puts Caddy in front of a server runs under a read-only root without TLS:
# its Caddyfile must turn off admin, auto HTTPS, config persistence and storage cleaning, or
# Caddy's startup TLS cleaner tries to create $XDG_DATA_HOME/caddy/{instance.uuid,locks}.
caddyfiles = sorted((Path(os.environ["ENGINE_ROOT"]) / "images").glob("*/Caddyfile"))
check("Caddy-fronted images have Caddyfiles to check", bool(caddyfiles))
for caddyfile in caddyfiles:
  rel = caddyfile.relative_to(os.environ["ENGINE_ROOT"])
  body = "\n".join(line for line in caddyfile.read_text().splitlines() if not line.lstrip().startswith("#"))
  match = re.match(r"\s*\{([^}]*)\}", body)
  opts = {line.strip() for line in (match.group(1).splitlines() if match else ()) if line.strip()}
  needed = {"admin off", "auto_https off", "persist_config off", "storage_clean_interval off"}
  check(f"{rel} disables admin, auto HTTPS, config persistence and storage cleaning for read-only root",
        needed.issubset(opts), f"missing {sorted(needed - opts)}")

# Upscale kind, runtime API, server auth/HTTP behavior, and local + tailnet client routing.
upscale_rt = {
  "image": "registry.example/test/upscale@sha256:" + "e" * 64,
  "tier": "third-party", "review": "reviews/upscale.toml", "api": "upscale", "port": 8087,
  "health": {"probe": ["upscale-server", "--health-check", "http://127.0.0.1:8087/health", "--api-key-file", "/tmp/omarchy-local-api-key"]},
  "command": ["upscale-server", "--host", "0.0.0.0", "--port", "8087"],
  "reserved": ["--host", "--port", "UPSCALE_API_KEY"],
  "gpus": ["amd", "intel"], "run": {"devices": ["render"], "group_add": "keep-groups", "tmpfs": "/tmp"},
  "inputs": {"model": {"arg": "--models"}, "key": {"file_arg": "--api-key-file"}, "alias": {"arg": "--alias"}},
}
upscale_art = {"repo": "test/nomos8k", "revision": "f" * 40, "license": "mit",
               "files": ["4xNomos8kSC.param", "4xNomos8kSC.bin"], "dest": "nomos8k", "model": "."}
upscale_rec = {"name": "4xNomos8kSC", "kind": "upscale", "runtime": "upscale",
               "hardware": [{"gpu": "amd-strix-halo", "measured": "measurements/nomos.toml"}],
               "artifacts": [upscale_art], "variant": [{"peak_ram_gib": 2, "peak_gpu_gib": 2}]}
check("upscale runtime and recipe validate",
      not a.validate_runtime("upscale", upscale_rt)
      and not a.validate_recipe("nomos8k-sc-4x", upscale_rec, {"upscale": upscale_rt}))
upscale_best = {"class": [dict(entry, upscalers=["nomos8k-sc-4x"])]}
check("best.toml accepts upscalers for kind=upscale",
      not a.validate_best(upscale_best, {"model": recipe, "nomos8k-sc-4x": upscale_rec}))
cleaned_upscale = a.clean_listing({
  "schema": a.NETWORK_SCHEMA, "host": "gpu5090", "dns": "gpu5090.ts.net", "ram_total_gib": 128,
  "models": [
    {"recipe": "nomos8k-sc-4x", "name": "4xNomos8kSC", "kind": "upscale", "unit": "active"},
    {"recipe": "future-model", "name": "Future", "kind": "future-kind", "unit": "active"},
  ],
}, "gpu5090.ts.net")
check("clean_listing preserves kind=upscale and drops unknown future kinds",
      len(cleaned_upscale["models"]) == 1 and cleaned_upscale["models"][0]["kind"] == "upscale")

# Exercise the real images/upscale/upscale-server against a stub upscaler binary and cmd_upscale.
import socket as _socket
upscale_server_bin = Path(os.environ["ENGINE_ROOT"]) / "images" / "upscale" / "upscale-server"
check("images/upscale/upscale-server exists and is executable", upscale_server_bin.is_file() and os.access(upscale_server_bin, os.X_OK))
with tempfile.TemporaryDirectory() as udir:
  ud = Path(udir)
  models_dir = ud / "models"
  models_dir.mkdir()
  (models_dir / "4xNomos8kSC.param").write_text("7767517\n")
  (models_dir / "4xNomos8kSC.bin").write_bytes(b"\x00\x01\x02")
  key_file = ud / "key"
  key_file.write_text("upscale-test-secret-key\n")
  key_file.chmod(0o600)
  stub = ud / "stub-upscaler"
  # Copy input PNG to output path (simulates realesrgan-ncnn-vulkan -i IN -o OUT).
  # While the "slow" file exists, note the process and hang like a long upscale instead.
  stub.write_text(
    "#!/bin/sh\n"
    "IN=''; OUT=''\n"
    "while [ $# -gt 0 ]; do\n"
    "  case \"$1\" in\n"
    "    -i) IN=\"$2\"; shift 2 ;;\n"
    "    -o) OUT=\"$2\"; shift 2 ;;\n"
    "    *) shift ;;\n"
    "  esac\n"
    "done\n"
    f"[ -e '{ud}/slow' ] && echo $$ >>'{ud}/pids' && exec sleep 60\n"
    "cp \"$IN\" \"$OUT\"\n"
  )
  stub.chmod(0o700)
  with _socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    uport = sock.getsockname()[1]
  proc = subprocess.Popen(
    [sys.executable, str(upscale_server_bin), "--host", "127.0.0.1", "--port", str(uport),
     "--models", str(models_dir), "--api-key-file", str(key_file),
     "--alias", "nomos8k-sc-4x", "--tile-size", "64", "--binary", str(stub)],
    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
  )
  try:
    ready = False
    for _ in range(50):
      hc = subprocess.run(
        [sys.executable, str(upscale_server_bin), "--health-check",
         f"http://127.0.0.1:{uport}/health", "--api-key-file", str(key_file)],
        capture_output=True,
      )
      if hc.returncode == 0:
        ready = True
        break
      time.sleep(0.1)
    check("upscale-server passes --health-check with key", ready)
    with patch.object(a, "port_for", return_value=uport):
      a.post_start_checks("nomos8k-sc-4x", "upscale-test-secret-key", runtime=upscale_rt)
    check("post_start_checks accepts api=upscale with valid key and upscaler part", True)

    # Minimal valid 1x1 PNG bytes.
    import struct as _struct, zlib as _zlib
    def _png_chunk(tag, payload):
      return _struct.pack(">I", len(payload)) + tag + payload + _struct.pack(">I", _zlib.crc32(tag + payload) & 0xFFFFFFFF)
    tiny_png = (
      b"\x89PNG\r\n\x1a\n"
      + _png_chunk(b"IHDR", _struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
      + _png_chunk(b"IDAT", _zlib.compress(b"\x00\xff\x00\x00"))
      + _png_chunk(b"IEND", b"")
    )
    in_png = ud / "sample.png"
    out_png = ud / "sample_out.png"
    in_png.write_bytes(tiny_png)

    # resolve prints a running model's endpoint, which takes POST /v1/images/upscale.
    unit = {"ActiveState": "active"}
    def resolve(*argv):
      out, err = io.StringIO(), io.StringIO()
      with patch.object(sys, "stdout", out), patch.object(sys, "stderr", err):
        a.cmd_resolve(["upscale", *argv])
      return json.loads(out.getvalue()), out.getvalue(), err.getvalue()
    installed = {"nomos8k-sc-4x": {"recipe": upscale_rec}, "writer": {"recipe": {}}}
    with patch.object(a, "known_models", return_value=list(installed)), \
         patch.object(a, "load_model", side_effect=installed.get), \
         patch.object(a, "unit_props", side_effect=lambda *args: unit), \
         patch.object(a, "port_for", return_value=uport), \
         patch.object(a, "key_path", return_value=str(key_file)):
      resolved_json, printed, _ = resolve()
      check("resolve prints a running model's endpoint and key file, not the key",
            resolved_json == {"label": "nomos8k-sc-4x", "endpoint": f"http://127.0.0.1:{uport}/v1", "key_file": str(key_file)}
            and "upscale-test-secret-key" not in printed)
      raises("resolve takes only a model of the kind asked for", lambda: a.cmd_resolve(["upscale", "--model", "writer"]), "not an installed upscale model")
      req = a.urllib.request.Request(
        f"{resolved_json['endpoint']}/images/upscale?format=png",
        data=tiny_png,
        headers={"Content-Type": "image/png", "Authorization": f"Bearer {Path(resolved_json['key_file']).read_text().strip()}"},
        method="POST",
      )
      with a.urllib.request.urlopen(req, timeout=10) as resp:
        upscaled = resp.read()
      check("upscale-server POST /v1/images/upscale returns valid PNG with key",
            resp.status == 200 and upscaled.startswith(b"\x89PNG\r\n\x1a\n"))

      # Oversized native output (5000px * 4 = 20000px > 16384px) is rejected with 400 before upscaling.
      oversized_png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", _struct.pack(">IIBBBBB", 5000, 1, 8, 2, 0, 0, 0))
        + _png_chunk(b"IDAT", _zlib.compress(b"\x00" + b"\x00" * 15000))
        + _png_chunk(b"IEND", b"")
      )
      bad_req = a.urllib.request.Request(
        f"{resolved_json['endpoint']}/images/upscale?format=png&scale=4",
        data=oversized_png,
        headers={"Content-Type": "image/png", "Authorization": f"Bearer {Path(resolved_json['key_file']).read_text().strip()}"},
        method="POST",
      )
      try:
        a.urllib.request.urlopen(bad_req, timeout=10)
        check("upscale-server rejects oversized upscaled dimensions before inference", False)
      except a.urllib.error.HTTPError as err:
        check("upscale-server rejects oversized upscaled dimensions before inference", err.code == 400)

      # 4096px * 4 = 16384px exceeds cwebp's 16383px limit and is rejected with 400 before inference.
      webp_edge_png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", _struct.pack(">IIBBBBB", 4096, 1, 8, 2, 0, 0, 0))
        + _png_chunk(b"IDAT", _zlib.compress(b"\x00" + b"\x00" * 12288))
        + _png_chunk(b"IEND", b"")
      )
      bad_webp_req = a.urllib.request.Request(
        f"{resolved_json['endpoint']}/images/upscale?format=webp&scale=4",
        data=webp_edge_png,
        headers={"Content-Type": "image/png", "Authorization": f"Bearer {Path(resolved_json['key_file']).read_text().strip()}"},
        method="POST",
      )
      try:
        a.urllib.request.urlopen(bad_webp_req, timeout=10)
        check("upscale-server rejects 16384px WebP output before inference", False)
      except a.urllib.error.HTTPError as err:
        check("upscale-server rejects 16384px WebP output before inference", err.code == 400)

      # Chunked Transfer-Encoding (used by tailnet share-proxy) is accepted cleanly.
      conn = a.http.client.HTTPConnection("127.0.0.1", uport, timeout=10)
      try:
        conn.putrequest("POST", "/v1/images/upscale?format=png")
        conn.putheader("Authorization", f"Bearer {Path(resolved_json['key_file']).read_text().strip()}")
        conn.putheader("Transfer-Encoding", "chunked")
        conn.putheader("Content-Type", "image/png")
        conn.endheaders()
        conn.send(f"{len(tiny_png):x}\r\n".encode() + tiny_png + b"\r\n0\r\n\r\n")
        cresp = conn.getresponse()
        cbody = cresp.read()
        check("upscale-server accepts chunked Transfer-Encoding uploads",
              cresp.status == 200 and cbody.startswith(b"\x89PNG\r\n\x1a\n"))
      finally:
        conn.close()

      # A client that leaves takes its upscale with it, whether that is running or waiting its turn.
      def post_upscale():
        client = a.http.client.HTTPConnection("127.0.0.1", uport, timeout=10)
        client.request("POST", "/v1/images/upscale", body=tiny_png, headers={"Authorization": "Bearer upscale-test-secret-key"})
        return client
      def wait_until(condition):
        deadline = time.monotonic() + 5
        while not condition() and time.monotonic() < deadline:
          time.sleep(0.02)
        return condition()
      slow, pids = ud / "slow", ud / "pids"
      slow.touch()
      running = post_upscale()
      wait_until(lambda: pids.exists() and pids.read_text().endswith("\n"))
      slow_pid = int(pids.read_text())
      waiting = post_upscale()
      time.sleep(0.3)
      waiting.close()
      time.sleep(0.5)
      slow.unlink()
      following = post_upscale()
      time.sleep(0.3)
      check("upscale-server keeps working for a connected client when a waiting one leaves", Path(f"/proc/{slow_pid}").exists())
      running.close()
      check("upscale-server kills the upscale of a client that disconnects", wait_until(lambda: not Path(f"/proc/{slow_pid}").exists()))
      started = time.monotonic()
      fresp = following.getresponse()
      check("upscale-server gives the slot of a waiting client that left to the next, which starts once the running one is cancelled",
            fresp.status == 200 and fresp.read().startswith(b"\x89PNG") and time.monotonic() - started < 2)
      following.close()

    # A stopped or still starting model is started and waited for.
    def fake_start(argv):
      unit["started"] = argv
      print("Started")
      return 0
    with patch.object(a, "known_models", return_value=list(installed)), \
         patch.object(a, "load_model", side_effect=installed.get), \
         patch.object(a, "unit_props", side_effect=lambda *args: unit), \
         patch.object(a, "port_for", return_value=uport), \
         patch.object(a, "key_path", return_value=str(key_file)), \
         patch.object(a, "systemctl", side_effect=lambda *args: unit.update(ActiveState="active")), \
         patch.object(a, "cmd_start", side_effect=fake_start) as starter:
      for state in ("inactive", "activating"):
        unit.clear()
        unit["ActiveState"] = state
        resolved_json, _, said = resolve()
        check(f"resolve waits for a model that is {state}, with only its endpoint on stdout",
              unit["started"] == ["nomos8k-sc-4x"] and resolved_json["label"] == "nomos8k-sc-4x"
              and said == "Starting nomos8k-sc-4x\nStarted\n")
      unit["ActiveState"] = "inactive"
      starter.side_effect = a.LocalError("Not enough memory to start model")
      with patch.object(sys, "stderr", io.StringIO()):
        raises("resolve passes on why a model can't start", lambda: a.cmd_resolve(["upscale"]), "Not enough memory")
    with patch.object(a, "known_models", return_value=[]):
      raises("resolve says how to set up a model when there is none", lambda: a.cmd_resolve(["upscale"]), "omarchy models use best upscale")
  finally:
    proc.terminate()
    proc.wait(timeout=5)
PY
python3 -m unittest discover -s "$ROOT/tests" -p "test_mirror_*.py" -v
