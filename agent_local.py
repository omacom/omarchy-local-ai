"""Local models for Omarchy agents: recipes from the packaged catalog, run as Podman Quadlet units.

The catalog (omacom/omarchy-local-ai) chooses what runs: recipes, runtime definitions and the
per-machine recommendation in best.toml. This module owns the boundary every choice runs inside:
an internal network with no egress, a read-only root, dropped capabilities, allowlisted devices
and limits, the key as a Podman secret, typed unit generation, and post-start checks that the
server answers only with the key. See docs/engine.md.
"""

import argparse
import concurrent.futures
import contextlib
import ctypes
import fcntl
import fnmatch
import hashlib
import http.client
import ipaddress
import itertools
import json
import math
import os
import platform
import posixpath
import pty
import random
import re
import secrets
import select
import shlex
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import termios
import threading
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request

SCHEMA = 1
BASE_PORT = 11435
UNIT_PREFIX = "omarchy-agent-local-model-"
NETWORK_UNIT = "omarchy-agent-local.network"
NETWORK_NAME = "omarchy-agent-local"
SECRET = "omarchy-agent-local-key"
KEY_FILE = "/tmp/omarchy-local-api-key"
KEY_ENV = "OMARCHY_LOCAL_KEY"
KEY_PLACEHOLDER = "@OMARCHY_LOCAL_KEY@"
RESERVE_GIB = 8
N1X_MIN_RESERVE_GIB = 6
TINY_RESERVE_GIB = 6
# Recipes left out of the listings and the recommendations: kept for trying by name, or no longer offered.
HIDDEN_FLAGS = ("experimental", "retired")
# This engine's own entry script, which the units and detached setups it writes run by path.
ENGINE = os.path.join(os.path.dirname(os.path.realpath(__file__)), "omarchy-local-ai")
# How often a setup rewrites its progress for the panel, and the window its speed is averaged over.
PROGRESS_PUBLISH_SECONDS = 0.5
PROGRESS_WINDOW_SECONDS = 4
# How long a model's unit may take to stop before systemd kills what is left of it. A unit that
# sets none takes the user manager's default, which Omarchy lowers to 2s (DefaultTimeoutStopSec
# in user.conf.d/10-faster-shutdown.conf): less than a server holding tens of GiB needs to let
# them go, so a stop that was asked for ended as a timeout and read as a crash. The stop is
# podman rm, which gives the server podman's own stop timeout, 10s by default, between SIGTERM
# and SIGKILL, then removes the container. 30s holds that and the removal after it, so at
# podman's default the unit needs no StopTimeout= of its own.
STOP_TIMEOUT_SECONDS = 30
# Share of a pulled image's compressed size reserved on the bar for unpacking its layers to disk,
# and the typical wchar-to-compressed ratio used to pace writes within large layers.
IMAGE_EXTRACT_WEIGHT = 0.4
IMAGE_UNPACK_RATIO = 3.5
NOT_ENOUGH_MEMORY = "Not enough memory to start model"
REBOOT_FOR_GPU_MEMORY = "Reboot to raise the GPU memory limit"
# The kernel lets a GPU map at most half of RAM. A unified-memory AMD or Intel GPU has next to no
# VRAM of its own, so that is all it can use; use raises the cap to all of RAM but the desktop's
# reserve, through a kernel parameter in this drop-in that applies at the next boot.
# The same drop-in Omarchy writes on AMD and Intel machines (omarchy-apply-gpu-memory; before
# omacom/omarchy#19765, omarchy-apply-amd-gpu-memory), named from when only AMD got it, so a raise
# already waiting is found whichever wrote it.
GPU_MEMORY_DROP_IN = "/etc/limine-entry-tool.d/amd-gpu-memory.conf"
TTM_PAGES_LIMIT = "/sys/module/ttm/parameters/pages_limit"
GPU_TOO_SMALL = "Not enough GPU memory"
# What a start reclaims past the model's own need: the kernel keeps its watermarks free.
RECLAIM_MARGIN_GIB = 2
# Run as root with the drop-in and the page count. A failed rebuild puts the drop-in back as it
# was, so the next use rebuilds again rather than finding its value already saved.
GPU_MEMORY_SCRIPT = r"""
drop_in=$1 pages=$2 previous=
if [[ -f $drop_in ]]; then
  previous=$(<"$drop_in")
fi
# A drop-in that can't be written stops here, before a rebuild that would succeed without it.
mkdir -p "${drop_in%/*}" && printf 'KERNEL_CMDLINE[default]+=" ttm.pages_limit=%s"\n' "$pages" > "$drop_in" || exit 1
# limine-mkinitcpio reports a kernel it could not rebuild and still exits 0.
if ! log=$(limine-mkinitcpio 2>&1) || grep -q 'mkinitcpio failed for kernel' <<<"$log"; then
  printf '%s\n' "$log" >&2
  if [[ -n $previous ]]; then
    printf '%s\n' "$previous" > "$drop_in"
  else
    rm -f "$drop_in"
  fi
  exit 1
fi
"""
RAM_CLASSES = (32, 48, 64, 96, 128, 192, 256, 512)
VRAM_CLASSES = (8, 10, 12, 16, 24, 32, 48, 80, 96)
STANDARD_INPUTS = ("model", "draft", "text_encoder", "vae", "audio_vae", "lora", "ctx", "alias", "key", "temperature", "top_p", "top_k")
# The files a recipe's artifacts can name, each reaching the server through the runtime input of
# the same name: the model, and a draft for speculative decoding (text) or the text encoder and
# VAE a diffusion model needs beside it (image).
ROLES = ("model", "draft", "text_encoder", "vae", "audio_vae", "lora")
# What a recipe serves: text (chat completions, for the agents), images, video, music, voice or upscale.
# Agents, overlays and the default model only ever see text models.
KINDS = ("text", "image", "video", "music", "voice", "upscale")
# Where best.toml lists each kind's recommendations, in order of preference: the agents' text
# models, and the models that make pictures, clips, music, speech and upscales beside them.
BEST_FIELDS = {"text": "recipes", "image": "images", "video": "videos", "music": "music", "voice": "voice", "upscale": "upscalers"}
BEST_USES = {**BEST_FIELDS, "voice-brain": "voice_brains"}
VOICE_LANGUAGE_RE = re.compile(r"[a-z]{2,3}(?:-[A-Z]{2})?")
# FLEURS parquet configuration, test row count, and LFS SHA-256 at the pinned revision.
VOICE_FLEURS_TEST = {
  "ar": ("ar_eg", 428, "3386d58ff9619c2b1395dcaed0a476363fae15420bc68b7ca4870cffdff9936d"),
  "bg": ("bg_bg", 658, "add62dde8f667a27f31043d2cae4930e2ea70784783cf61dc271c6b18444c78d"),
  "bn": ("bn_in", 920, "7193d9b9c3c28add1e4c5ceac84805dba57d6fcd34772e16a76e26a5309443a7"),
  "ca": ("ca_es", 940, "f2498800706a5c3420058d37db51f3ccc63d5f8486f475d08c847af8b110041b"),
  "cs": ("cs_cz", 723, "c1ee814b2a5461cd5f87e0a68c522968447b0a5f358ee87d4d149f0434311456"),
  "el": ("el_gr", 650, "11000f96d937817a47de27343ee0fa816302ed11c3b3329b11137fce0c086d0a"),
  "et": ("et_ee", 893, "e96286608c13c469a7045d0db2e91a3ebf325ae1e0f47243862fd1b581a530a7"),
  "fa": ("fa_ir", 871, "e8982e2e5bb7c505c90aed9c5dde5c533076f6b74d1104d250cfc1ae7cb02a36"),
  "fi": ("fi_fi", 918, "1ebca1177f39a6b5a476ab36b4a250ba29ec0edc32d4737293fc3510ae88d859"),
  "fil": ("fil_ph", 964, "cf89a30f324ca7c10dcc3d768d24c21966d7c9d66e1e9bc687237413e1cd88e8"),
  "ga": ("ga_ie", 842, "eeaeba91133348775c1cb93898948cdb07c48343689cf30149ed68054cffa11c"),
  "he": ("he_il", 792, "a02a744c016aa48289cfc50368e88ed3762df12ccfb330a3b53668db718fdace"),
  "hi": ("hi_in", 418, "8a0be26c5584c1478233a6f47fb90275c713f72565327ea1da76c9f1cd5dd38b"),
  "hr": ("hr_hr", 914, "637904a6c94ff0486accffaac28a757a5f5a4d22dbf797be23efb11f92c18251"),
  "hu": ("hu_hu", 905, "6917a16373dcddd900aebe82e93a49ad3d4548b170d9c714f6f6914fcad34723"),
  "id": ("id_id", 687, "910017ff324772fdd6fac9c859255b867d90066f098d2b5db6dbab6c530dd7d8"),
  "is": ("is_is", 46, "e99b8cb31b8cd77b61f1e0e9f7d1f632b13f6c0067dfb54d966fb66be864968c"),
  "lt": ("lt_lt", 986, "2675b6ad121384ff1a6e913937b9f6dcb2fa275058f4c788d33a3670909bb95d"),
  "lv": ("lv_lv", 851, "ec808603d8be00cf6cfcea9b55b85a6a28e7724041945692083596a2c39196b4"),
  "ms": ("ms_my", 749, "e5ed76b594a003367c1999b58217c63d94620eb4bd7493b25179e995d7f534a8"),
  "ro": ("ro_ro", 883, "7261a11a2aff1ddb2c447b4512eed3368b973ad92ffd586ef38b0c0529e63aef"),
  "ru": ("ru_ru", 775, "1e5bbee150c05a219c6c318e95d765886d34b4d179e8ab06dbecdb2791ac9a5d"),
  "sk": ("sk_sk", 792, "8265c95f508b86af5bc225863c592526045a077afad0522e202577860b32e262"),
  "sl": ("sl_si", 834, "31762cee19d49e36d13ac0b70ebe2dc9ef240b9aea0f80d870d1e75ea1036707"),
  "sr": ("sr_rs", 700, "f571e333eb716705f4ecabae363c0190a85814c52b4b782a9b9c36c5d98ff9db"),
  "sw": ("sw_ke", 487, "259850cf7924563885fe8dd7ed459b231b63b65e5f8d63f7cfb37d73d9341293"),
  "ta": ("ta_in", 591, "6a0ca70812792cb075e20ecef7b69aac173af5f1f4ae37d3a42c58e219ea4bb6"),
  "th": ("th_th", 1021, "9a7223b0678bf9ce9bf0a716a0e703cceecb0bbb7fe6093c84a1a046b723a802"),
  "tr": ("tr_tr", 743, "ced63953ed29a51ae618fffb03125c04bdf2b14ea461ccea503406cc61f94d3d"),
  "uk": ("uk_ua", 750, "6b495a04bc8c630f978f6e3ec071bd08d00958ea7bce524eec90a0b5105b1049"),
  "ur": ("ur_pk", 299, "0f91bf4eff7ab888a26b6a439b3571ed7422afdba308882eccde940fcacf938b"),
  "uz": ("uz_uz", 862, "4772b17310b5cd0494d9f33a19140288ea13bad1c44fd8833aca4069b1e8ec07"),
  "vi": ("vi_vn", 857, "65325be18bef84bb97b5bad1145958ae752919bb0b6696e7cfa8409ef5c46c77"),
  "de": ("de_de", 862, "3b40c214cabd603f1ddbf3da0499f7780975d6c56b75240f07a8990dbb7a6c07"),
  "en": ("en_us", 647, "6428a4d04d3aac29e16b45e039bb1470a8bd7aa334cf92f7984c9c520d1f234d"),
  "es": ("es_419", 908, "f1e8b7f6eecb91d16b79d91bc1838d8b0e5ebc0b37b317e2b58eb8694c64d3c0"),
  "fr": ("fr_fr", 676, "99a08ff00edbc7b6f040e23b33e49bc4a1fce38f364d50c603227d612fd797ef"),
  "it": ("it_it", 865, "6b648b2851cd0d0cf50254c9a7ecf8d91d7e41ecdb536f5614b10ef33b6b11a8"),
  "ja": ("ja_jp", 650, "e954b67e934b9a31d7a74a070a75225379660d50c8d1aacdb755852c57f23e6b"),
  "ko": ("ko_kr", 382, "1a8319fc61c7996e8c15acde633786de97054e28ae1e463eb13901716176a7ec"),
  "nl": ("nl_nl", 364, "a89456e5219b9cd311d1fedc9088a8fcaa4724c840de6db32df613a7968b15a1"),
  "no": ("nb_no", 357, "2f632d6d98efe7500c4cff5932478fefbdd3070cc24a69eb68628f7760bdc00f"),
  "pl": ("pl_pl", 758, "99b9ac3c34e21290bf1c7cc97715bf448f4bd30275d96b2056b18540b51a1757"),
  "pt": ("pt_br", 919, "dde5da617c30a9c88703f1095077bc1e263c31190f76d613ba31bdc57602ff49"),
  "sv": ("sv_se", 759, "efaddda3e8460662b26d07c9fa1e52cbf57fb18365acf5bc232ea1bcf43ed935"),
  "zh": ("cmn_hans_cn", 945, "87c0aebbe183f3a36ac87b5c3421b6ab57036824744ff695029a3f858e7622fd"),
  "da": ("da_dk", 930, "0588b3da249eb8e668fa8eee17cf8727a4169fe4359a75bf2919035eea93d5f6"),
}
VOICE_FLEURS_REVISION = "d5f215a493cfee7cb1c6cf53fca907904cd02f61"
# How the engine checks a server it just started answers only with the key: an OpenAI-compatible
# /v1/models that lists the recipe id, stable-diffusion.cpp's model status reporting ready, or
# acestep.cpp's / sa3-server's / voice-server's / upscale-server's list of the models it found.
APIS = ("openai", "sdcpp", "acestep", "sa3", "voice", "voice-recognition", "upscale")
GFX_FAMILIES = {"gfx1151": "amd-strix-halo", "gfx1150": "amd-strix-point"}
# Linux UAPI constants from <drm/amdgpu_drm.h> for DRM_IOCTL_AMDGPU_INFO / AMDGPU_INFO_DEV_INFO.
# DRM_IOCTL_AMDGPU_INFO = _IOW('d', 0x45, struct drm_amdgpu_info [32 bytes]) per asm-generic/ioctl.h
# (_IOC_WRITE == 1, x86_64/arm64).
# The kernel sets AMDGPU_IDS_FLAGS_FUSION in drm_amdgpu_info_device.ids_flags (offset 136) iff
# adev->flags & AMD_IS_APU, distinguishing unified APUs from discrete cards regardless of BIOS UMA size.
DRM_IOCTL_AMDGPU_INFO = 0x40206445
AMDGPU_INFO_DEV_INFO = 0x16
AMDGPU_IDS_FLAGS_OFFSET = 136
AMDGPU_IDS_FLAGS_FUSION = 0x1
# Known AMD APU GFX IP targets (exclusively integrated/unified architectures), used as a
# sysfs-only fallback when the DRM render node ioctl isn't available.
AMD_APU_GFX = frozenset({
  "gfx902", "gfx909", "gfx90c",
  "gfx1033", "gfx1035", "gfx1036",
  "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153",
})
# Unified AMD iGPUs below this Compute Unit count (e.g. 2-CU Radeon 610M / gfx1036) are
# display-only GPUs that time out under compute workloads and are excluded like Intel's i915.
MIN_AMD_UNIFIED_CU = 8
# Intel integrated graphics on the xe kernel driver (Lunar Lake and newer) is a GPU here. Those
# named by PCI device id keep that name; any other is intel-xe-<device id>.
INTEL_FAMILIES = {"0xb080": "intel-arc-b390", "0x64a0": "intel-arc-140v", "0xe20b": "intel-arc-b580"}
# What a runtime's `gpus` may name besides a GPU class: every GPU of a vendor.
VENDORS = ("amd", "intel", "npu", "nvidia", "qualcomm")
# The NPUs in x86 processors, by PCI vendor and device (None for any). Their GPUs are other devices,
# with runtimes of their own.
NPU_FAMILIES = {("0x1022", "0x17f0"): "npu-amd-xdna2", ("0x8086", None): "npu-intel"}
# AMD's driver counts an NPU's buffers as locked memory, and runtimes fall back to the CPU without it.
NPU_MEMLOCK_GIB = 2
# The device tree names the Snapdragon SoC. On Hexagon v81 each CDSP user process
# has a 32-bit address space, of which 3.7 GiB is available for model buffers.
QUALCOMM_NPU_FAMILIES = {"qcom,glymur": "qualcomm-x2-elite"}
QUALCOMM_NPU_MEMORY_GIB = {"qualcomm-x2-elite": 3.7}
FASTRPC_NODE = "/dev/fastrpc-cdsp"
DMA_HEAP_NODE = "/dev/dma_heap/system"
# Firmware packages map each device tree model to its DSP folder in conf.d.
QCOM_CONFIG_DIR = "/usr/share/qcom"
# HexEngine opens an unsigned CDSP process. FastRPC cannot use the signed shell for it.
FASTRPC_SHELL = "fastrpc_shell_unsigned_3"
SAFE_PATH_RE = re.compile(r"^/[A-Za-z0-9._/+-]+$")
# Mesa lets its Intel driver address three quarters of RAM, and the kernel's ttm.pages_limit
# (half of RAM unless raised) caps what the driver may map of it.
INTEL_MEMORY_SHARE = 0.75
# NVIDIA platforms whose GPU shares the system's memory. The N1x is the GB10's GPU in a
# laptop: it keeps its own family name so a measurement records which machine it came from,
# but it runs what a GB10 with the same memory runs.
NVIDIA_UNIFIED_FAMILIES = {"aarch64-gb10": "nvidia-gb10", "aarch64-n1x": "nvidia-n1x"}
# Families that share recipes, qualification and recommendations: only memory sets them apart.
GPU_CLASSES = {"nvidia-n1x": "nvidia-gb10"}


def gpu_class(family):
  return GPU_CLASSES.get(family, family) if isinstance(family, str) else family


def runtime_is_cpu(runtime):
  return "cpu" in (runtime or {}).get("gpus", [])


def cpu_device(profile):
  ram = profile["ram_gib"]
  return {"vendor": "cpu", "family": "cpu", "render_node": "", "vram_gib": 0, "gtt_gib": 0,
          "unified": True, "memory_gib": ram, "max_memory_gib": ram, "sysfs": ""}


def recipe_kind(recipe):
  return (recipe or {}).get("kind", "text")


def manifest_kind(manifest):
  return recipe_kind((manifest or {}).get("recipe"))

ID_RE = re.compile(r"^[a-z0-9]+([.-][a-z0-9]+)*$")
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
IMAGE_RE = re.compile(r"^[a-z0-9.-]+(:[0-9]+)?(/[a-z0-9._-]+)+@sha256:[0-9a-f]{64}$")
ENV_RE = re.compile(r"^[A-Z_][A-Z0-9_]*$")
ARG_RE = re.compile(r"^-{1,2}[A-Za-z0-9][A-Za-z0-9-]*$")
CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")

# Run options a runtime may ask for, mapped to fixed Quadlet directives. Read-only root,
# capabilities and privileges are not options: every container gets the same. The network is
# the internal one, except for runtimes whose ranks span two machines (network = "fabric"):
# they share the host's network namespace to reach each other over the ConnectX-7 link, and
# their API is bound to loopback by the engine.
RUN_OPTIONS = {
  "devices": ("render", "kfd", "cdi-nvidia", "infiniband", "fastrpc", "accel"),
  "group_add": ("keep-groups",),
  # The most a user's services can lock is Omarchy's to set: "2g" fits within it, "unlimited" needs `link setup`.
  "memlock": ("unlimited", f"{NPU_MEMLOCK_GIB}g"),
  "network": ("fabric",),
  # A writable tmpfs at /tmp under the read-only root, for servers that write scratch files there.
  "tmpfs": ("/tmp",),
}
MAX_SHM_GIB = 16
# A machine joined to another of its kind by a direct ConnectX-7 cable runs recipes across both
# as one GPU family of its own, with each machine's memory as the per-node figure.
PAIR_FAMILIES = {"nvidia-gb10": "nvidia-gb10-pair"}
# The link's NCCL settings, which the engine finds on each machine at every start.
PAIR_NCCL = ("NCCL_SOCKET_IFNAME", "NCCL_IB_HCA", "NCCL_IB_GID_INDEX")


class LocalError(Exception):
  """A failure with its full explanation, and optionally a one-line reason
  short enough for the local models panel to show where a model's progress bar was."""

  def __init__(self, message, short=None):
    super().__init__(message)
    self.short = short or str(message).splitlines()[0]


# ---------------------------------------------------------------- paths


def home():
  return os.path.expanduser("~")


def state_dir():
  return os.path.join(home(), ".local", "state", "omarchy", "agent-local")


def data_dir():
  """Where the model's weights live.

  Omarchy links the user's data tree into its root-owned package directory, so the weights
  go beside the engine's state when that tree cannot be written."""
  share = os.path.join(home(), ".local", "share", "omarchy")
  if os.path.islink(share) and not os.access(os.path.realpath(share), os.W_OK):
    return os.path.join(state_dir(), "data")
  return os.path.join(share, "agent-local")


def config_dir():
  return os.path.join(home(), ".config", "omarchy", "agent-local")


def quadlet_dir():
  return os.path.join(home(), ".config", "containers", "systemd")


def key_path():
  return os.path.join(config_dir(), "key")


def ensure_dir(path, mode=0o755):
  os.makedirs(path, mode=mode, exist_ok=True)
  return path


def write_atomic(path, text, mode=0o644):
  ensure_dir(os.path.dirname(path))
  fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".tmp-")
  try:
    with os.fdopen(fd, "w") as handle:
      handle.write(text)
    os.chmod(tmp, mode)
    os.replace(tmp, path)
  except BaseException:
    if os.path.exists(tmp):
      os.unlink(tmp)
    raise


def gib(value):
  return value / 2**30


def floor_gib(value):
  """GiB to one decimal, rounded down, so a shortfall never reads as enough: 7.96 is 7.9, not 8.0."""
  return f"{int(value * 10) / 10:.1f}"


def say(message):
  print(message, flush=True)


# ---------------------------------------------------------------- machine profile


def _read(path, default=""):
  try:
    with open(path) as handle:
      return handle.read().strip()
  except (OSError, UnicodeDecodeError):
    return default


def _kv_file(path):
  values = {}
  for line in _read(path).splitlines():
    parts = line.split()
    if len(parts) == 2:
      values[parts[0]] = parts[1]
  return values


def meminfo():
  values = {}
  for line in _read("/proc/meminfo").splitlines():
    name, _, rest = line.partition(":")
    number = rest.strip().split()
    if number:
      values[name] = int(number[0]) * 1024
  return values


def platform_name():
  try:
    return subprocess.run(["omarchy-hw-platform"], capture_output=True, text=True, timeout=10).stdout.strip() or "x86"
  except (OSError, subprocess.SubprocessError):
    return "x86"


def gfx_name(version):
  version = int(version)
  return f"gfx{version // 10000}{(version // 100) % 100:x}{version % 100:x}"


def _amd_drm_is_apu(render_node):
  """Ask the amdgpu kernel driver via DRM_IOCTL_AMDGPU_INFO whether this render node is an APU.
  Returns True/False on success, or None if the node can't be opened or queried."""
  try:
    fd = os.open(render_node, os.O_RDONLY | os.O_CLOEXEC)
  except OSError:
    return None
  try:
    buf = ctypes.create_string_buffer(AMDGPU_IDS_FLAGS_OFFSET + 8)
    req = struct.pack("=QII16x", ctypes.addressof(buf), len(buf), AMDGPU_INFO_DEV_INFO)
    fcntl.ioctl(fd, DRM_IOCTL_AMDGPU_INFO, req)
    ids_flags = struct.unpack_from("=Q", buf.raw, AMDGPU_IDS_FLAGS_OFFSET)[0]
    return bool(ids_flags & AMDGPU_IDS_FLAGS_FUSION)
  except OSError:
    return None
  finally:
    os.close(fd)


def _amd_is_unified(device, render_node, props, gfx, vram):
  if render_node and _read(os.path.join(device, "vendor")) == "0x1002":
    fusion = _amd_drm_is_apu(render_node)
    if fusion is not None:
      return fusion
  if int(props.get("cpu_cores_count", "0") or 0) > 0:
    return True
  if gfx in AMD_APU_GFX:
    return True
  return vram < 4 * 2**30


def amd_gpus(kfd_root="/sys/class/kfd/kfd/topology/nodes", drm_root="/sys/class/drm", dev_dri=None):
  gpus = []
  if dev_dri is None and drm_root == "/sys/class/drm":
    dev_dri = "/dev/dri"
  try:
    nodes = sorted(os.listdir(kfd_root))
  except OSError:
    return gpus
  for node in nodes:
    props = _kv_file(os.path.join(kfd_root, node, "properties"))
    version = int(props.get("gfx_target_version", "0") or 0)
    if not version:
      continue
    minor = props.get("drm_render_minor", "")
    render = f"renderD{minor}"
    device = os.path.join(drm_root, render, "device")
    vram = int(_read(os.path.join(device, "mem_info_vram_total"), "0") or 0)
    gtt = int(_read(os.path.join(device, "mem_info_gtt_total"), "0") or 0)
    gfx = gfx_name(version)
    render_node = os.path.join(dev_dri, render) if dev_dri else None
    unified = _amd_is_unified(device, render_node, props, gfx, vram)
    simd_count = int(props.get("simd_count", "0") or 0)
    simd_per_cu = int(props.get("simd_per_cu", "0") or 0)
    cus = simd_count // simd_per_cu if simd_count and simd_per_cu else 0
    if unified and 0 < cus < MIN_AMD_UNIFIED_CU:
      continue
    card = {
      "vendor": "amd",
      "family": GFX_FAMILIES.get(gfx, f"amd-{gfx}"),
      "gfx": gfx,
      "render_node": f"/dev/dri/{render}",
      "vram_gib": round(gib(vram), 2),
      "gtt_gib": round(gib(gtt), 2),
      "unified": unified,
      "memory_gib": round(gib(vram + gtt if unified else vram), 2),
      "sysfs": device,
    }
    if not unified:
      # A discrete card holds a model in its own VRAM, like a discrete NVIDIA card: what spills
      # into GTT runs from system RAM over PCIe, too slow to count, so VRAM is all it addresses.
      card.update({
        "memory_gib": card["vram_gib"],
        "max_memory_gib": card["vram_gib"],
        "vram_class": vram_class(card["vram_gib"]),
        "pdev": os.path.basename(os.path.realpath(device)),
      })
    gpus.append(card)
  return gpus


# xe's DRM_IOCTL_XE_DEVICE_QUERY (_IOWR('d', 0x40), a 40-byte struct drm_xe_device_query) asking for
# DRM_XE_DEVICE_QUERY_MEM_REGIONS: each region is 88 bytes, VRAM being memory class 1. It needs no
# privilege, and is the only place xe gives a card's VRAM size: sysfs has none, and BAR 2 is the
# resizable BAR's size, not the memory's.
XE_DEVICE_QUERY = (3 << 30) | (40 << 16) | (ord("d") << 8) | 0x40
XE_QUERY_MEM_REGIONS = 1
XE_MEM_REGION_VRAM = 1


def xe_vram(render_node):
  """(total, used) bytes of an xe card's VRAM, from the driver's memory-region query, or None."""
  try:
    fd = os.open(render_node, os.O_RDWR | os.O_CLOEXEC)
  except OSError:
    return None
  try:
    head = bytearray(struct.pack("<QIIQQQ", 0, XE_QUERY_MEM_REGIONS, 0, 0, 0, 0))
    fcntl.ioctl(fd, XE_DEVICE_QUERY, head)
    size = struct.unpack_from("<QII", head)[2]
    if size < 8:
      return None
    buffer = ctypes.create_string_buffer(size)
    fcntl.ioctl(fd, XE_DEVICE_QUERY, bytearray(struct.pack("<QIIQQQ", 0, XE_QUERY_MEM_REGIONS, size, ctypes.addressof(buffer), 0, 0)))
    data = buffer.raw
  except OSError:
    return None
  finally:
    os.close(fd)
  total = used = 0
  for index in range(struct.unpack_from("<I", data)[0]):
    if 8 + (index + 1) * 88 > len(data):
      break
    mem_class, _, _, region_total, region_used = struct.unpack_from("<HHIQQ", data, 8 + index * 88)
    if mem_class == XE_MEM_REGION_VRAM:
      total += region_total
      used += region_used
  return (total, used) if total else None


def intel_gpus(ram_gib, drm_root="/sys/class/drm"):
  gpus = []
  try:
    renders = sorted(name for name in os.listdir(drm_root) if name.startswith("renderD"))
  except OSError:
    return gpus
  memory = ram_gib * INTEL_MEMORY_SHARE
  pages_limit = int(_read(TTM_PAGES_LIMIT, "0") or 0)
  if pages_limit:
    memory = min(memory, gib(pages_limit * os.sysconf("SC_PAGE_SIZE")))
  for render in renders:
    device = os.path.join(drm_root, render, "device")
    pci_id = _read(os.path.join(device, "device"))
    # Integrated graphics is always the device at 00:02.0; an Arc card has memory of its own.
    # The older i915 driver's GPUs are left out: too slow for the models to be worth it.
    if (_read(os.path.join(device, "vendor")) != "0x8086" or not pci_id
        or os.path.basename(os.path.realpath(os.path.join(device, "driver"))) != "xe"):
      continue
    family = INTEL_FAMILIES.get(pci_id, f"intel-xe-{pci_id.removeprefix('0x')}")
    address = os.path.basename(os.path.realpath(device))
    if address != "0000:00:02.0":
      # An Arc card holds a model in its own VRAM, judged like any discrete card; one whose
      # memory xe won't report is left out.
      vram = xe_vram(f"/dev/dri/{render}")
      if not vram:
        continue
      vram_gib = round(gib(vram[0]), 2)
      gpus.append({
        "vendor": "intel",
        "family": family,
        "render_node": f"/dev/dri/{render}",
        "vram_gib": vram_gib,
        "gtt_gib": 0,
        "unified": False,
        "memory_gib": vram_gib,
        "max_memory_gib": vram_gib,
        "vram_class": vram_class(vram_gib),
        "pdev": address,
        "sysfs": "",
      })
      continue
    gpus.append({
      "vendor": "intel",
      "family": family,
      "render_node": f"/dev/dri/{render}",
      "vram_gib": 0,
      "gtt_gib": 0,
      "unified": True,
      "memory_gib": round(memory, 2),
      "sysfs": "",
    })
  return gpus


def vram_class(vram_gib):
  for size in VRAM_CLASSES:
    if vram_gib <= size + 0.5:
      return size
  return VRAM_CLASSES[-1]


def nvidia_family(name):
  tokens = [tok for tok in re.sub(r"[^a-z0-9]+", " ", name.lower()).split()
            if tok not in ("nvidia", "geforce", "gpu", "max", "q")]
  merged = []
  i = 0
  while i < len(tokens):
    if i + 1 < len(tokens) and tokens[i] in ("rtx", "gtx", "a", "l", "h", "b", "t") and tokens[i + 1][0].isdigit():
      merged.append(tokens[i] + tokens[i + 1])
      i += 2
    else:
      merged.append(tokens[i])
      i += 1
  return f"nvidia-{'-'.join(merged) or 'gpu'}"


def _nvidia_smi(query, device=None):
  argv = ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"]
  if device is not None:
    argv += ["-i", str(device)]
  try:
    result = subprocess.run(argv, capture_output=True, text=True, timeout=10)
  except (OSError, subprocess.SubprocessError):
    return []
  if result.returncode != 0:
    return []
  return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def _yaml_pair(text):
  """Read one block YAML key and value, ignoring a trailing comment. FastRPC's machine
  files use plain or quoted scalars without escapes."""
  def scalar(text):
    if text.startswith(("'", '"')):
      end = text.find(text[0], 1)
      if end < 0 or "\\" in text[1:end]:
        return None, ""
      return text[1:end], text[end + 1:]
    end = len(text)
    for mark in (": ", " #"):
      if mark in text:
        end = min(end, text.index(mark))
    if text[:end].endswith(":"):
      end -= 1
    return text[:end].strip(), text[end:]
  key, rest = scalar(text)
  if key is None or not rest.startswith(":"):
    return None
  value = rest[1:].strip()
  if not value or value.startswith("#"):
    return key, ""
  value, rest = scalar(value)
  if value is None or (rest.strip() and not rest.strip().startswith("#")):
    return None
  return key, value


def qualcomm_machines(text):
  """Map device tree models to DSP_LIBRARY_PATH under the top-level machines key.
  Only the indented block mappings used in FastRPC's conf.d files are supported."""
  machines, in_machines, machine, machine_indent = {}, False, None, None
  for line in text.splitlines():
    body = line.lstrip(" ")
    if not body or body.startswith("#"):
      continue
    if body.startswith("\t"):
      return {}
    indent = len(line) - len(body)
    pair = _yaml_pair(body)
    if indent == 0:
      in_machines, machine = pair == ("machines", ""), None
    elif in_machines and pair:
      key, value = pair
      if machine_indent is None or indent <= machine_indent:
        machine_indent, machine = indent, (key if not value else None)
      elif machine is not None and key == "DSP_LIBRARY_PATH":
        machines[machine] = value
  return machines


def qualcomm_dsp_dir(model, config_dir=QCOM_CONFIG_DIR):
  """Find the DSP folder selected by the last conf.d file naming this model in filename
  order. The folder will be bind mounted, so resolve symlinks before checking containment."""
  root = os.path.realpath(config_dir)
  conf = os.path.join(root, "conf.d")
  try:
    names = sorted(os.listdir(conf), reverse=True)
  except OSError:
    return None
  value = None
  for name in names:
    if not name.endswith((".yaml", ".yml")):
      continue
    value = qualcomm_machines(_read(os.path.join(conf, name))).get(model)
    # An explicit empty path clears a mapping from an earlier file.
    if value is not None:
      break
  if not value or os.path.isabs(value):
    return None
  folder = os.path.realpath(os.path.join(root, value))
  if (SAFE_PATH_RE.fullmatch(folder) and folder.startswith(root.rstrip("/") + "/")
      and os.path.isfile(os.path.join(folder, "cdsp", FASTRPC_SHELL))):
    return folder
  return None


def qualcomm_npus(dt_root="/sys/firmware/devicetree/base", config_dir=QCOM_CONFIG_DIR):
  """Keep a supported NPU in the profile even when it lacks device access or firmware,
  so setup and start can report the problem."""
  compatible = _read(os.path.join(dt_root, "compatible")).split("\0")
  family = next((QUALCOMM_NPU_FAMILIES[c] for c in compatible if c in QUALCOMM_NPU_FAMILIES), None)
  if not family:
    return []
  model = _read(os.path.join(dt_root, "model")).rstrip("\0")
  dsp_dir = qualcomm_dsp_dir(model, config_dir)
  nodes = (FASTRPC_NODE, DMA_HEAP_NODE)
  missing = [node for node in nodes if not os.path.exists(node)]
  closed = [node for node in nodes if node not in missing and not os.access(node, os.R_OK)]
  if missing:
    issue = (f"Missing {' and '.join(missing)}. Check the FastRPC and DMA heap drivers "
             "and the DSP firmware if the compute DSP hasn't started.")
  elif closed:
    issue = (f"Cannot read {' and '.join(closed)}. Omarchy's NPU udev rule grants access to the user "
             "logged in at the machine. Check permissions with getfacl.")
  elif not dsp_dir:
    issue = (f"No DSP firmware found for {model or 'unknown model'}. Check the machine's firmware "
             f"package and its FastRPC mapping in {config_dir}/conf.d.")
  else:
    issue = ""
  memory = QUALCOMM_NPU_MEMORY_GIB[family]
  return [{
    "vendor": "qualcomm",
    "family": family,
    "render_node": "",
    "vram_gib": 0,
    "gtt_gib": 0,
    "unified": True,
    "memory_gib": memory,
    "max_memory_gib": memory,
    "dsp_dir": dsp_dir or "",
    "issue": issue,
    "sysfs": "",
  }]


def npus(accel_root="/sys/class/accel", dev_accel="/dev/accel"):
  """The NPU in an AMD or Intel processor. Its memory is the machine's own RAM."""
  found = []
  for name in sorted(os.listdir(accel_root)) if os.path.isdir(accel_root) else []:
    vendor, device = (_read(os.path.join(accel_root, name, "device", part)).strip() for part in ("vendor", "device"))
    family = NPU_FAMILIES.get((vendor, device)) or NPU_FAMILIES.get((vendor, None))
    if not family:
      continue
    node = os.path.join(dev_accel, name)
    issue = "" if os.access(node, os.R_OK | os.W_OK) else f"Cannot open {node}. Check its permissions with ls -l."
    if not issue and family.startswith("npu-amd") and user_memlock_bytes() < NPU_MEMLOCK_GIB * 2**30:
      issue = f"The NPU needs to lock {NPU_MEMLOCK_GIB} GiB of memory, more than this session may. Update Omarchy and restart."
    memory = round(gib(meminfo().get("MemTotal", 0)) / 2, 2)
    found.append({"vendor": "npu", "family": family, "render_node": "", "accel_node": node, "vram_gib": 0, "gtt_gib": 0,
                  "unified": True, "memory_gib": memory, "max_memory_gib": memory, "issue": issue, "sysfs": ""})
  return found


def user_memlock_bytes():
  """The most memory this user's services can lock: the hard limit of the systemd that starts them."""
  for pid in filter(str.isdigit, os.listdir("/proc")):
    folder = f"/proc/{pid}"
    # Processes come and go meanwhile.
    with contextlib.suppress(OSError):
      if _read(f"{folder}/comm").strip() == "systemd" and os.stat(folder).st_uid == os.getuid():
        match = re.search(r"^Max locked memory\s+\S+\s+(\S+)", _read(f"{folder}/limits"), re.M)
        if match:
          return float("inf") if match.group(1) == "unlimited" else int(match.group(1))
  return 0


def nvidia_gpus():
  gpus = []
  for line in _nvidia_smi("index,name,memory.total,compute_cap,uuid,driver_version"):
    parts = [part.strip() for part in line.split(",")]
    if len(parts) < 5:
      continue
    index, name, total_mib, compute_cap, uuid = parts[:5]
    driver = parts[5] if len(parts) > 5 else ""
    try:
      vram_gib = round(float(total_mib) / 1024, 2)
    except ValueError:
      continue
    if vram_gib <= 0:
      continue
    gpus.append({
      "vendor": "nvidia",
      "family": nvidia_family(name),
      "render_node": "",
      "vram_gib": vram_gib,
      "gtt_gib": 0,
      "unified": False,
      "memory_gib": vram_gib,
      "max_memory_gib": vram_gib,
      "vram_class": vram_class(vram_gib),
      "compute_cap": compute_cap,
      "driver_version": driver,
      "nvidia_index": index,
      "nvidia_uuid": uuid,
      "sysfs": "",
    })
  return gpus


def gpu_rank(gpu):
  """Ordering key for GPU selection: pairs outrank single nodes, discrete GPUs outrank
  integrated ones (whose GTT share of system RAM can exceed a card's VRAM), those outrank
  the NPU beside them, and larger memory wins ties."""
  return (gpu.get("nodes", 1), -1 if gpu.get("vendor") == "npu" else 0 if gpu.get("unified") else 1, gpu["memory_gib"])


def discrete_gpu(gpu):
  """A card with its own VRAM, a discrete NVIDIA, AMD or Intel GPU: its weights live apart from host RAM."""
  return gpu.get("vendor") in ("nvidia", "amd", "intel") and not gpu.get("unified", True)


def discrete_variant(variant):
  """A variant sized for a discrete GPU: on unified memory the GPU's share is RAM, so a variant
  for it holds peak_ram_gib >= peak_gpu_gib, and one that needs less RAM than GPU memory can
  only be one whose weights sit in a card's own VRAM."""
  return variant["peak_ram_gib"] < variant["peak_gpu_gib"]


def gpu_memory_class(profile, gpu):
  if not gpu.get("unified") and gpu.get("vram_class") is not None:
    return ("vram_class", gpu["vram_class"])
  return ("ram_class", profile["ram_class"])


def entry_memory_class(entry):
  if not isinstance(entry, dict):
    return None
  has_ram = "ram_class" in entry
  has_vram = "vram_class" in entry
  if has_ram == has_vram:
    return None
  if has_ram:
    return ("ram_class", entry["ram_class"]) if entry["ram_class"] in RAM_CLASSES else None
  return ("vram_class", entry["vram_class"]) if entry["vram_class"] in VRAM_CLASSES else None


def gpu_memory_label(profile, gpu):
  kind, size = gpu_memory_class(profile, gpu)
  return f"{size} GB VRAM" if kind == "vram_class" else f"{size} GB"


def _uma_vram_gib(gpu):
  """BIOS-carved UMA VRAM excluded from Linux MemTotal (unified AMD APUs only)."""
  if gpu and gpu.get("vendor") == "amd" and gpu.get("unified"):
    return gpu.get("vram_gib", 0)
  return 0


def desktop_reserve_gib(tiny):
  """The RAM no model may count on: less in Tiny, which runs Hyprland alone."""
  return TINY_RESERVE_GIB if tiny else RESERVE_GIB


def gpu_memory_ceiling_gib(gpu, ram_gib, tiny=False):
  """The most memory this GPU can be given to address: a unified AMD GPU's cap can rise to its
  BIOS UMA carve-out plus all of Linux-visible RAM but the desktop's reserve (since BIOS carves
  UMA VRAM out before Linux computes MemTotal, so vram_gib and GTT are disjoint), an Intel one's
  to the three quarters Mesa lets it address (xe sizes its own share at all of RAM, so the
  kernel's page limit is all that holds it lower), any other GPU has what it has."""
  if gpu["vendor"] == "amd" and gpu.get("unified"):
    return round(max(gpu["memory_gib"], _uma_vram_gib(gpu) + max(0, ram_gib - desktop_reserve_gib(tiny))), 2)
  if gpu["vendor"] == "intel" and gpu.get("unified"):
    return round(max(gpu["memory_gib"], min(ram_gib * INTEL_MEMORY_SHARE, ram_gib - desktop_reserve_gib(tiny))), 2)
  return gpu["memory_gib"]


def gpu_pages_limit(ram_bytes, tiny=False):
  return max(0, ram_bytes - desktop_reserve_gib(tiny) * 2**30) // os.sysconf("SC_PAGE_SIZE")


def pending_pages_limit():
  match = re.search(r"ttm\.pages_limit=(\d+)", _read(GPU_MEMORY_DROP_IN))
  return int(match.group(1)) if match else 0


def gpu_memory_pending(variant, gpu):
  """Whether a raised cap waits for the next boot, and covers the variant once it applies."""
  if not gpu.get("unified"):
    return False
  pending = pending_pages_limit()
  current = int(_read(TTM_PAGES_LIMIT, "0") or 0)
  return pending > current and gib(pending * os.sysconf("SC_PAGE_SIZE")) + _uma_vram_gib(gpu) >= variant["peak_gpu_gib"]


def gpu_short_error(variant, gpu):
  """Why a variant can't start on what the GPU addresses now: a reboot when a raised cap is
  waiting for it, otherwise the shortfall, and that use raises the cap where it can."""
  have = floor_gib(gpu["memory_gib"])
  if gpu_memory_pending(variant, gpu):
    return LocalError(f"the GPU addresses {have} GiB and the model needs {variant['peak_gpu_gib']:g}, until a reboot raises its memory limit",
                      short=REBOOT_FOR_GPU_MEMORY)
  hint = "; omarchy models use raises its memory limit" if variant["peak_gpu_gib"] <= gpu.get("max_memory_gib", gpu["memory_gib"]) else ""
  return LocalError(f"the GPU addresses {have} GiB and the model needs {variant['peak_gpu_gib']:g}{hint}", short=GPU_TOO_SMALL)


def raise_gpu_memory(variant, gpu, detach=False):
  """Raises a unified GPU's memory cap when the variant needs more than the GPU addresses now.
  It applies at the next boot, so the model starts once the machine has rebooted. The panel's
  setup has no terminal for sudo, so polkit asks for the password instead."""
  if variant["peak_gpu_gib"] <= 0 or gpu["vendor"] == "cpu":
    return
  if variant["peak_gpu_gib"] <= gpu["memory_gib"] or variant["peak_gpu_gib"] > gpu.get("max_memory_gib", gpu["memory_gib"]):
    return
  pages = gpu_pages_limit(meminfo().get("MemTotal", 0), tiny_session())
  limit_gib = gib(pages * os.sysconf("SC_PAGE_SIZE")) + _uma_vram_gib(gpu)
  if int(_read(TTM_PAGES_LIMIT, "0") or 0) >= pages:
    hint = ": amdgpu.gttsize on the kernel command line may be holding it lower" if gpu["vendor"] == "amd" else ""
    raise LocalError(f"The kernel already lets the GPU map {limit_gib:.1f} GiB, but it addresses {floor_gib(gpu['memory_gib'])}{hint}")
  if pending_pages_limit() >= pages:
    return
  if not shutil.which("limine-mkinitcpio"):
    have = floor_gib(gpu["memory_gib"])
    raise LocalError(f"The model needs {variant['peak_gpu_gib']:g} GiB of GPU-addressable memory and the kernel lets this GPU map {have}. "
                     f"Add ttm.pages_limit={pages} to the kernel command line and reboot.")
  say(f"Raising the GPU memory limit to {limit_gib:.0f} GiB from the next boot, which rebuilds the boot image")
  argv = ["pkexec" if detach else "sudo", "/usr/bin/bash", "-c", GPU_MEMORY_SCRIPT, "omarchy-local-ai", GPU_MEMORY_DROP_IN, str(pages)]
  status = subprocess.run(argv).returncode
  if detach and status == 126:
    raise LocalError("Authentication was cancelled")
  if status != 0:
    raise LocalError("Couldn't raise the GPU memory limit (see above)")


def ram_class(ram_gib, *, spark=False):
  for size in RAM_CLASSES:
    if ram_gib <= size and (size != 48 or spark):
      return size
  return RAM_CLASSES[-1]


def tiny_session():
  """Whether Omarchy runs in Tiny (Hyprland alone) this boot: omarchy-system-tiny's marker."""
  return os.path.isfile(os.path.join(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}", "omarchy-tiny"))


def machine_profile():
  """This machine's GPUs and memory. The machine `link setup` joined to this one (pair.json)
  adds a pair GPU."""
  mem = meminfo()
  ram = gib(mem.get("MemTotal", 0))
  platform = platform_name()
  tiny = tiny_session()
  gpus = amd_gpus()
  for gpu in gpus:
    gpu["max_memory_gib"] = gpu_memory_ceiling_gib(gpu, ram, tiny)
  for gpu in intel_gpus(ram):
    gpu["max_memory_gib"] = gpu_memory_ceiling_gib(gpu, ram, tiny)
    gpus.append(gpu)
  if platform == "aarch64-qualcomm":
    gpus.extend(qualcomm_npus())
  if platform in NVIDIA_UNIFIED_FAMILIES:
    # CUDA runtimes need NVIDIA_DRIVER_FLOOR; a driver that can't be read is left empty and allowed.
    driver = next(iter(_nvidia_smi("driver_version")), "")
    gpus.append({"vendor": "nvidia", "family": NVIDIA_UNIFIED_FAMILIES[platform], "render_node": "", "vram_gib": 0, "gtt_gib": 0, "unified": True, "memory_gib": round(ram, 2), "sysfs": "", "driver_version": driver})
  else:
    gpus.extend(nvidia_gpus())
  gpus.extend(npus())
  uma_vram = sum(_uma_vram_gib(gpu) for gpu in gpus)
  profile = {"platform": platform, "ram_gib": round(ram, 2),
             "ram_class": ram_class(ram + uma_vram, spark=platform in NVIDIA_UNIFIED_FAMILIES), "gpus": gpus}
  if tiny:
    profile["tiny"] = True
  pair = cached_pair(profile)
  if pair:
    local = next(gpu for gpu in gpus if gpu["family"] in PAIR_FAMILIES)
    # Memory figures are per node: the smaller machine bounds what each rank may hold.
    gpus.append(dict(local, family=PAIR_FAMILIES[local["family"]], nodes=2, memory_gib=round(min(ram, pair["ram_gib"]), 2), peer=pair["peer"]))
    profile["pair"] = pair
  return profile


def gpu_selector(gpu):
  """What `--gpu` takes to name this card: a discrete one's own id, as a machine can hold two of a family."""
  return (discrete_gpu(gpu) and (gpu.get("nvidia_uuid") or gpu.get("pdev"))) or gpu["family"]


def manifest_gpu(profile, manifest):
  """The card a model was set up on, or one of its family when that card is gone."""
  selector = manifest.get("gpu_device")
  return next((gpu for gpu in profile.get("gpus", []) if selector and gpu_selector(gpu) == selector), None) or choose_gpu(profile, manifest.get("gpu"))


def choose_gpu(profile, family=None):
  if family == "cpu":
    return cpu_device(profile)
  gpus = profile["gpus"]
  if family:
    matches = [gpu for gpu in gpus if family in (gpu["family"], gpu_selector(gpu))]
    if not matches:
      raise LocalError(f"No {family} GPU on this machine (found: {', '.join(g['family'] for g in gpus) or 'none'})")
    return max(matches, key=gpu_rank)
  if not gpus:
    raise LocalError("No supported GPU found on this machine")
  return max(gpus, key=gpu_rank)


def recipe_gpu(profile, recipe, family=None, runtime=None, ctx=None):
  """The GPU a recipe runs on here: the one named, else the best of this machine's GPUs its
  runtime runs on that fits a variant (a pair machine still runs single-node recipes on its own
  GPU, a CPU runtime runs on CPU even without a supported GPU, and when none fits it falls back
  to the highest-ranked matching GPU so the caller reports that shortfall)."""
  if family:
    return choose_gpu(profile, family)
  if runtime is not None:
    if runtime_is_cpu(runtime):
      return cpu_device(profile)
    matches = [gpu for gpu in profile["gpus"] if runtime_supports(runtime, gpu)]
  else:
    measured = {hw.get("gpu") for hw in recipe.get("hardware", [])}
    matches = [gpu for gpu in profile["gpus"] if gpu["family"] in measured]
    if not matches and "cpu" in measured:
      return cpu_device(profile)
  if matches:
    if recipe.get("variant"):
      fitting = []
      for gpu in matches:
        try:
          if pick_variant(recipe, profile, gpu, ctx)[0] is not None:
            fitting.append(gpu)
        except LocalError:
          pass
      if fitting:
        return max(fitting, key=gpu_rank)
    return max(matches, key=gpu_rank)
  return choose_gpu(profile)


# ---------------------------------------------------------------- paired machines
#
# Two DGX Sparks cabled through their ConnectX-7 ports run one model as two ranks: this machine
# serves rank 0 and the API, the peer runs rank 1. The peer is found on the cable, reached by
# key-based SSH (no password prompts: BatchMode), and needs rootless Podman with the NVIDIA CDI
# GPU and its RDMA devices. Nothing of the engine is installed there; this machine drives it.

def pair_key():
  return os.path.join(home(), ".ssh", "id_ed25519")


def pair_ssh_argv(tty=False):
  """SSH to the peer with the key `link setup` installed there, and only that key: an agent
  offering several (1Password's does) would spend the server's MaxAuthTries before it."""
  argv = ["ssh", "-t" if tty else "-T", "-o", "ConnectTimeout=4", "-o", "StrictHostKeyChecking=accept-new", "-o", "ServerAliveInterval=15"]
  if not tty:
    argv += ["-o", "BatchMode=yes"]
  if os.path.exists(pair_key()):
    argv += ["-o", "IdentitiesOnly=yes", "-i", pair_key()]
  return argv

# This machine's (or, sent over SSH, the peer's) side of the cable to an address: the netdev and
# source address the route takes, its RoCE device, the RoCE v2 GID index holding that IPv4
# address (an all-zero or v1 entry makes NCCL fail a minute in), and every RoCE device with an
# IPv4 RoCE v2 GID at the same index, the link's own first: a Spark's QSFP port is two PCIe
# links, each its own netdev and rail. Standard library only, so it runs unchanged on the peer.
FABRIC_SIDE = r'''
import ipaddress, json, os, shutil, subprocess
def fabric_side(peer):
  route = subprocess.run(["ip", "-o", "-4", "route", "get", peer], capture_output=True, text=True).stdout.split()
  if "dev" not in route or "src" not in route:
    return None
  dev, src = route[route.index("dev") + 1], route[route.index("src") + 1]
  base = "/sys/class/infiniband"
  def hca_of(netdev):
    try:
      return sorted(os.listdir(f"/sys/class/net/{netdev}/device/infiniband"))[0]
    except (OSError, IndexError):
      return None
  hca = hca_of(dev)
  if not hca:
    return {"addr": src, "dev": dev, "hca": None, "gid": None, "hcas": []}
  def v2_ipv4(device, index):
    try:
      gid = open(f"{base}/{device}/ports/1/gids/{index}").read().strip()
      kind = open(f"{base}/{device}/ports/1/gid_attrs/types/{index}").read().strip()
    except OSError:
      return None
    return gid if gid.startswith("0000:0000:0000:0000:0000:ffff:") and "v2" in kind else None
  want = "0000:0000:0000:0000:0000:ffff:" + "{:02x}{:02x}:{:02x}{:02x}".format(*ipaddress.IPv4Address(src).packed)
  gid = next((index for index in sorted(os.listdir(f"{base}/{hca}/ports/1/gids"), key=int) if v2_ipv4(hca, index) == want), None)
  hcas = [hca]
  if gid is not None:
    for other in sorted(os.listdir(base)):
      if other != hca and v2_ipv4(other, gid):
        hcas.append(other)
  def netdevs(device):
    try:
      return sorted(os.listdir(f"{base}/{device}/device/net"))
    except OSError:
      return []
  return {"addr": src, "dev": dev, "hca": hca, "gid": gid, "hcas": hcas, "devs": [d for h in hcas for d in netdevs(h)]}
def carry_prepared(base, fileset, folder, rank, keep):
  """Gives a new generation's rank folder what the one before it holds at the paths in keep, as hard links: they
  take no disk, and removing either generation leaves the other whole."""
  others = [name for name in (os.listdir(base) if os.path.isdir(base) else [])
            if name != folder and name.startswith(fileset + ".") and name.endswith(f".rank{rank}")]
  carried = []
  for path in keep:
    dest = os.path.join(base, folder, path)
    sources = [source for source in (os.path.join(base, name, path) for name in others) if os.path.isdir(source)]
    if os.path.exists(dest) or not sources:
      continue
    shutil.rmtree(dest + ".carry", ignore_errors=True)
    shutil.copytree(max(sources, key=os.path.getmtime), dest + ".carry", copy_function=os.link)
    os.rename(dest + ".carry", dest)
    carried.append(path)
  return carried
def drop_cache(root, marker):
  """Drops the page cache of every file under root's directories whose name holds marker."""
  for top in (os.listdir(root) if os.path.isdir(root) else []):
    if marker not in top:
      continue
    for directory, _, names in os.walk(os.path.join(root, top)):
      for name in names:
        try:
          fd = os.open(os.path.join(directory, name), os.O_RDONLY)
        except OSError:
          continue
        try:
          os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
          os.close(fd)
def ports():
  """Each RDMA-capable netdev with a carrier, and its IPv4 addresses as address/prefix."""
  links = json.loads(subprocess.run(["ip", "-j", "-4", "addr"], capture_output=True, text=True).stdout or "[]")
  found = {}
  for link in links:
    dev = link.get("ifname", "")
    try:
      carrier = open(f"/sys/class/net/{dev}/carrier").read().strip() == "1"
    except OSError:
      carrier = False
    if carrier and os.path.isdir(f"/sys/class/net/{dev}/device/infiniband"):
      found[dev] = [f"{a['local']}/{a['prefixlen']}" for a in link.get("addr_info", []) if a.get("family") == "inet"]
  return found
def reclaim_files(size):
  """Asks the kernel to reclaim size bytes of file pages from this user's cgroups, which hold
  the models and their weights, through the memory.reclaim the user owns. swappiness=0 keeps it
  to file pages, so no app is swapped into zram for it; an older kernel without that key refuses
  the write, and nothing is reclaimed. Whether it reclaimed all of it."""
  uid = os.getuid()
  try:
    with open(f"/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service/memory.reclaim", "w") as file:
      file.write(f"{int(size)} swappiness=0")
    return True
  except OSError:
    return False
def gpu_reclaim(mem, counted):
  """GPUReclaim, up to the RAM that `counted` (MemAvailable or MemFree) leaves out. It can read
  far above MemTotal, as about 129 GiB on a 32 GiB machine with two amdgpu cards."""
  pooled = mem.get("GPUReclaim", 0)
  if "MemTotal" not in mem:
    return pooled
  return max(0, min(pooled, mem["MemTotal"] - counted))
def node():
  name = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
  mem = {line.split(":")[0]: int(line.split()[1]) * 1024 for line in open("/proc/meminfo") if line.split()[1:2]}
  return {"gpu": name, "ram_total": mem.get("MemTotal", 0), "ram_available": mem.get("MemAvailable", 0),
          "ram_free": mem.get("MemFree", 0) + gpu_reclaim(mem, mem.get("MemFree", 0)), "home": os.path.expanduser("~"), "host": os.uname().nodename,
          "tiny": os.path.isfile(f"/run/user/{os.getuid()}/omarchy-tiny")}
def data_dir():
  home = os.path.expanduser("~")
  share = os.path.join(home, ".local", "share", "omarchy")
  if os.path.islink(share) and not os.access(os.path.realpath(share), os.W_OK):
    return os.path.join(home, ".local", "state", "omarchy", "agent-local", "data")
  return os.path.join(share, "agent-local")
'''

# The same copy here: node() needs it wherever it runs.
_FABRIC_SCOPE = {}
exec(FABRIC_SIDE, _FABRIC_SCOPE)
gpu_reclaim = _FABRIC_SCOPE["gpu_reclaim"]
carry_prepared = _FABRIC_SCOPE["carry_prepared"]


def _fabric(peer):
  scope = {}
  exec(FABRIC_SIDE, scope)
  return scope["fabric_side"](peer)


def pair_ssh(peer, command, input=None, timeout=60, check=True):
  """Runs a shell command on the peer. Every value interpolated into it is shlex-quoted by the caller."""
  try:
    result = subprocess.run(pair_ssh_argv() + [peer, command], input=input, capture_output=True, text=True, timeout=timeout)
  except subprocess.TimeoutExpired:
    raise LocalError(f"The peer {peer} didn't answer within {timeout}s", short="Peer machine not answering")
  if check and result.returncode != 0:
    raise LocalError(f"On {peer}: {command.split()[0]} failed: {result.stderr.strip()[-800:]}", short="Failed on the peer machine")
  return result


def pair_python(peer, expression, timeout=20):
  """Evaluates FABRIC_SIDE's functions on the peer and returns the JSON result."""
  program = FABRIC_SIDE + f"\nprint(json.dumps({expression}))\n"
  result = pair_ssh(peer, "python3 -I -", input=program, timeout=timeout)
  return json.loads(result.stdout)


PEER_RE = re.compile(r"^([A-Za-z0-9._-]+@)?[A-Za-z0-9._:%-]+$")


def peer_address(peer):
  """The address part of an SSH target, user@address or address."""
  return peer.rsplit("@", 1)[-1]


def pair_path():
  return os.path.join(state_dir(), "pair.json")


def cached_pair(profile):
  if profile["platform"] not in NVIDIA_UNIFIED_FAMILIES or NVIDIA_UNIFIED_FAMILIES[profile["platform"]] not in PAIR_FAMILIES:
    return None
  try:
    with open(pair_path()) as handle:
      pair = json.load(handle)
  except (OSError, ValueError):
    return None
  return pair if isinstance(pair, dict) and pair.get("peer") else None


def cable_peer(peer):
  """The peer as SSH reaches it over the cable from now on: its address on a port both machines
  share, with the user it was given."""
  theirs, _ = link_rules(local_ports(), pair_python(peer, "ports()"), set(local_ports()))
  if not theirs:
    raise LocalError("The cable has no address on both ends: check that both ends of the link are up")
  user = peer.rsplit("@", 1)[0] + "@" if "@" in peer else ""
  return user + theirs[0].split("=", 1)[1]


def record_pair(profile, peer):
  """Records the machine link setup joined to this one, as SSH reaches it over the cable, once it
  shows a GB10 of this machine's RAM class with a RoCE device on the route to it."""
  node = pair_python(peer, "node()", timeout=8)
  if "GB10" not in node.get("gpu", "") or ram_class(gib(node["ram_total"]), spark=True) != profile["ram_class"]:
    raise LocalError(f"{peer} isn't a DGX Spark of this one's memory ({node.get('gpu') or 'no GPU'}, {gib(node['ram_total']):.0f} GiB)")
  side = _fabric(peer_address(peer))
  if not side or not side.get("hca"):
    raise LocalError(f"The route to {peer_address(peer)} doesn't go over a ConnectX-7 port")
  pair = {"peer": peer, "host": node["host"], "home": node["home"], "ram_gib": round(gib(node["ram_total"]), 2)}
  write_atomic(pair_path(), json.dumps(pair, indent=2) + "\n")
  return pair


def pair_link(pair):
  """Both sides of the cable as the ranks use them now: rank 0 here, rank 1 on the peer.
  Rails are used only when both sides have as many."""
  here = _fabric(peer_address(pair["peer"]))
  if not here or not here.get("hca") or here.get("gid") is None:
    raise LocalError(f"No RoCE v2 address on this machine's link to {pair['peer']}: is it the ConnectX-7 cable, with an IPv4 address on each end?", short="Pair link has no RoCE address")
  there = pair_python(pair["peer"], f"fabric_side({here['addr']!r})")
  if not there or not there.get("hca") or there.get("gid") is None:
    raise LocalError(f"The peer {pair['peer']} has no RoCE v2 address on its link back to {here['addr']}", short="Pair link has no RoCE address")
  if len(here["hcas"]) != len(there["hcas"]):
    here["hcas"], there["hcas"] = here["hcas"][:1], there["hcas"][:1]
  return here, there


# ---------------------------------------------------------------- validation


def _safe_string(value, where, errors):
  if not isinstance(value, str) or not value:
    errors.append(f"{where}: must be a non-empty string")
    return False
  if CONTROL_RE.search(value):
    errors.append(f"{where}: contains control characters")
    return False
  return True


def _safe_relpath(value, where, errors, glob=False):
  if not _safe_string(value, where, errors):
    return False
  parts = value.split("/")
  if value.startswith("/") or any(part in ("", ".", "..") for part in parts):
    errors.append(f"{where}: must be a relative path without '.', '..' or empty parts")
    return False
  if not glob and any(ch in value for ch in "*?["):
    errors.append(f"{where}: must not contain glob characters")
    return False
  return True


def validate_runtime(rid, runtime, root=None):
  errors = []
  where = f"runtimes/{rid}"
  if not ID_RE.match(rid):
    errors.append(f"{where}: id must match {ID_RE.pattern}")
  image = runtime.get("image", "")
  if not isinstance(image, str) or not IMAGE_RE.match(image):
    errors.append(f"{where}: image must be <registry>/<path>@sha256:<64 hex>")
  tier = runtime.get("tier")
  if tier not in ("omarchy", "third-party"):
    errors.append(f"{where}: tier must be 'omarchy' or 'third-party'")
  if tier == "third-party":
    review = runtime.get("review", "")
    if _safe_relpath(review, f"{where}.review", errors) and root:
      path = os.path.join(root, review)
      if not os.path.isfile(path):
        errors.append(f"{where}.review: {review} is missing")
      else:
        try:
          with open(path, "rb") as handle:
            data = tomllib.load(handle)
          if data.get("image") != image:
            errors.append(f"{where}.review: reviews a different image digest")
          for field in ("publisher", "reviewer", "date", "license_url", "license_sha256", "checked"):
            if not data.get(field):
              errors.append(f"{where}.review: missing {field}")
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
          errors.append(f"{where}.review: {error}")
  # The GPUs its image works on, each a vendor or a GPU class (or ["cpu"] for CPU-only runtimes),
  # and only what its devices reach: an NVIDIA GPU through CDI, an AMD or Intel one through the
  # render node, a Qualcomm NPU through FastRPC, another NPU through accel, CPU with no GPU devices.
  gpus = runtime.get("gpus")
  devices = runtime["run"].get("devices", []) if isinstance(runtime.get("run"), dict) else []
  devices = devices if isinstance(devices, list) else []
  if gpus == ["cpu"]:
    if devices:
      errors.append(f"{where}.gpus: cpu can't use GPU devices {devices}")
  elif not isinstance(gpus, list) or not gpus or not all(isinstance(g, str) and (g in VENDORS or any(g.startswith(f"{v}-") for v in VENDORS)) for g in gpus):
    errors.append(f"{where}.gpus: must list the vendors ({', '.join(VENDORS)}), GPU classes (such as amd-strix-halo), or ['cpu']")
  else:
    for entry in gpus:
      vendor = entry.split("-")[0]
      if vendor == "qualcomm":
        reachable = "fastrpc" in devices and not any(d in devices for d in ("render", "kfd", "cdi-nvidia", "accel"))
      elif vendor == "npu":
        reachable = devices == ["accel"]
      elif vendor == "nvidia":
        reachable = "cdi-nvidia" in devices and "fastrpc" not in devices and "accel" not in devices
      else:
        reachable = ("render" in devices and "cdi-nvidia" not in devices and "fastrpc" not in devices and "accel" not in devices
                     and (vendor != "intel" or "kfd" not in devices))
      if not reachable:
        errors.append(f"{where}.gpus: {entry} can't be reached through devices {devices}")
  if "compute_caps" in runtime:
    caps = runtime["compute_caps"]
    if (not isinstance(caps, list) or not caps
        or not all(isinstance(c, str) and _parse_compute_cap(c[:-1] if c.endswith("+") else c) is not None for c in caps)):
      errors.append(f"{where}.compute_caps: must be a non-empty list of compute capabilities like '8.6' or '12.0+'")
    elif "cdi-nvidia" not in devices:
      errors.append(f"{where}.compute_caps: only applies to NVIDIA runtimes using cdi-nvidia")
  if "nvidia_driver" in runtime:
    if type(runtime["nvidia_driver"]) is not int or runtime["nvidia_driver"] < 1:
      errors.append(f"{where}.nvidia_driver: must be a driver's major version, such as 580")
    elif "cdi-nvidia" not in devices:
      errors.append(f"{where}.nvidia_driver: only applies to NVIDIA runtimes using cdi-nvidia")
  if "arch" in runtime and runtime["arch"] not in ("x86_64", "aarch64"):
    errors.append(f"{where}.arch: must be x86_64 or aarch64")
  port = runtime.get("port")
  if not isinstance(port, int) or not 1 <= port <= 65535:
    errors.append(f"{where}.port: must be 1-65535")
  health = runtime.get("health", {})
  probe = health.get("probe") if isinstance(health, dict) else None
  if not isinstance(probe, list) or not probe:
    errors.append(f"{where}.health.probe: must be a non-empty list")
  else:
    for index, part in enumerate(probe):
      _safe_string(part, f"{where}.health.probe[{index}]", errors)
  command = runtime.get("command", [])
  if not isinstance(command, list):
    errors.append(f"{where}.command: must be a list")
  else:
    for index, part in enumerate(command):
      _safe_string(part, f"{where}.command[{index}]", errors)
  run = runtime.get("run", {})
  if not isinstance(run, dict):
    errors.append(f"{where}.run: must be a table")
    run = {}
  for option, value in run.items():
    if option == "shm_size_gib":
      if not isinstance(value, (int, float)) or not 0 < value <= MAX_SHM_GIB:
        errors.append(f"{where}.run.shm_size_gib: must be between 0 and {MAX_SHM_GIB}")
      continue
    if option not in RUN_OPTIONS:
      errors.append(f"{where}.run.{option}: not an allowed run option ({', '.join(sorted(list(RUN_OPTIONS) + ['shm_size_gib']))})")
      continue
    if option == "devices":
      if not isinstance(value, list):
        errors.append(f"{where}.run.devices: must be a list")
        continue
      values = value
    else:
      if not isinstance(value, str):
        errors.append(f"{where}.run.{option}: must be a scalar string")
        continue
      values = [value]
    for item in values:
      if item not in RUN_OPTIONS[option]:
        errors.append(f"{where}.run.{option}: '{item}' is not allowed ({', '.join(RUN_OPTIONS[option])})")
  reserved = runtime.get("reserved", [])
  if not isinstance(reserved, list) or not all(isinstance(item, str) for item in reserved):
    errors.append(f"{where}.reserved: must be a list of strings")
    reserved = []
  inputs = runtime.get("inputs", {})
  if not isinstance(inputs, dict):
    errors.append(f"{where}.inputs: must be a table")
    inputs = {}
  targets = {}
  for name, mapping in inputs.items():
    if name not in STANDARD_INPUTS:
      errors.append(f"{where}.inputs.{name}: not a standard input ({', '.join(STANDARD_INPUTS)})")
      continue
    if not isinstance(mapping, dict) or len(mapping) != 1 or set(mapping) - {"arg", "env", "positional", "file_arg"}:
      errors.append(f"{where}.inputs.{name}: must map exactly one of arg, env, positional or file_arg")
      continue
    kind, target = next(iter(mapping.items()))
    if kind == "file_arg":
      if name != "key":
        errors.append(f"{where}.inputs.{name}: only the key can map a file argument")
        continue
      kind = "arg"
    # A server that takes its model as a bare argument (`serve <dir>`) gets it right after the command.
    if kind == "positional":
      if name != "model" or target is not True:
        errors.append(f"{where}.inputs.{name}: only the model can be positional, as {{ positional = true }}")
      continue
    if kind == "env" and not (isinstance(target, str) and ENV_RE.match(target)):
      errors.append(f"{where}.inputs.{name}: bad environment variable name")
      continue
    if kind == "arg" and not (isinstance(target, str) and ARG_RE.match(target)):
      errors.append(f"{where}.inputs.{name}: bad argument name")
      continue
    if (kind, target) in targets:
      errors.append(f"{where}.inputs.{name}: same target as {targets[(kind, target)]}")
    targets[(kind, target)] = name
    # The key is the one input that belongs in a reserved switch, and only in one
    # that names a key: never a bind address, port or download source.
    if target in reserved and not (name == "key" and "key" in target.lower()):
      errors.append(f"{where}.inputs.{name}: targets reserved {target}")
    if name == "key" and "key" not in str(target).lower():
      errors.append(f"{where}.inputs.key: {target} doesn't name a key")
    if kind == "env" and target == KEY_ENV:
      errors.append(f"{where}.inputs.{name}: {KEY_ENV} belongs to Omarchy")
  api = runtime.get("api", "openai")
  if api not in APIS:
    errors.append(f"{where}.api: must be one of {', '.join(APIS)}")
  warmup = runtime.get("warmup")
  if warmup is not None:
    if api != "openai":
      errors.append(f"{where}.warmup: only an OpenAI API takes warm-up prompts")
    elif not (isinstance(warmup, dict) and set(warmup) == {"prompts", "pieces"}
              and all(isinstance(warmup[k], int) and not isinstance(warmup[k], bool) for k in warmup)
              and 1 <= warmup["prompts"] <= 16 and 256 <= warmup["pieces"] <= 65536):
      errors.append(f"{where}.warmup: must be {{prompts = 1-16, pieces = 256-65536}}")
  # The OpenAI check finds the recipe by the alias the server is given; sd-server names no model.
  for required in ("model", "key") + (("alias",) if api == "openai" else ()):
    if required not in inputs:
      errors.append(f"{where}.inputs: must map '{required}'")
  key = inputs.get("key", {})
  if isinstance(key, dict) and "file_arg" in key and runtime.get("pair") is not None:
    errors.append(f"{where}.inputs.key: paired runtimes do not support file_arg")
  if isinstance(key, dict) and "arg" in key:
    if runtime.get("key_on_cmdline") is not True:
      errors.append(f"{where}.inputs.key: an argument key needs key_on_cmdline = true, shown as a warning")
    if not runtime.get("shell"):
      errors.append(f"{where}: key_on_cmdline needs shell = '/bin/bash' to substitute the key inside the container")
  if runtime.get("shell") and runtime.get("shell") != "/bin/bash":
    errors.append(f"{where}.shell: only /bin/bash is supported")
  errors += validate_prepare(where, runtime)
  errors += validate_pair_runtime(where, runtime, run)
  return errors


def validate_prepare(where, runtime):
  """What a single-machine runtime makes from its file set before the first start: the command its
  image runs, and the disk it fills."""
  if "prepare" not in runtime:
    return []
  prepare, errors = runtime["prepare"], []
  if runtime.get("pair") is not None:
    errors.append(f"{where}.prepare: a paired runtime names its own in pair.prepare")
  if not isinstance(prepare, dict) or set(prepare) != {"command", "gib"}:
    return errors + [f"{where}.prepare: must be {{ command = [...], gib = <disk it fills> }}"]
  command, size = prepare["command"], prepare["gib"]
  if not isinstance(command, list) or not command:
    errors.append(f"{where}.prepare.command: must be a non-empty list")
  else:
    for index, part in enumerate(command):
      _safe_string(part, f"{where}.prepare.command[{index}]", errors)
  if not isinstance(size, (int, float)) or isinstance(size, bool) or size <= 0:
    errors.append(f"{where}.prepare.gib: must be a positive number of GiB")
  return errors


def validate_pair_runtime(where, runtime, run):
  """A runtime spanning two machines: its own network, the ranks' commands and environment,
  and the flags the engine binds its API to loopback with."""
  errors = []
  pair = runtime.get("pair")
  fabric = run.get("network") == "fabric"
  if pair is None:
    if fabric:
      errors.append(f"{where}.run.network: 'fabric' is only for runtimes with a [pair] table")
    return errors
  if not fabric:
    errors.append(f"{where}.pair: a paired runtime needs run.network = 'fabric'")
  if not isinstance(pair, dict):
    return errors + [f"{where}.pair: must be a table"]
  if pair.get("nodes") != 2:
    errors.append(f"{where}.pair.nodes: only 2 is supported")
  port = pair.get("master_port")
  if not isinstance(port, int) or not 1024 <= port <= 65535:
    errors.append(f"{where}.pair.master_port: must be 1024-65535")
  model = pair.get("model")
  if model is not None and not (isinstance(model, str) and model.startswith("/prepared/") and _safe_relpath(model[len("/prepared/"):], f"{where}.pair.model", [])):
    errors.append(f"{where}.pair.model: must be a path under /prepared")
  state = pair.get("state")
  if state is not None and not (isinstance(state, str) and re.match(r"^/[a-z][a-z0-9_-]*$", state) and state not in ("/models", "/prepared", "/tmp")):
    errors.append(f"{where}.pair.state: must be one top-level path such as /state, not /models, /prepared or /tmp")
  secret = pair.get("secret")
  if secret is not None and not (isinstance(secret, str) and ENV_RE.match(secret) and secret != KEY_ENV and secret not in PAIR_NCCL
                                 and not any(secret in pair[name] for name in ("env", "head_env", "worker_env") if isinstance(pair.get(name), dict))):
    errors.append(f"{where}.pair.secret: must be the variable that names the ranks' key file, which no env table sets")
  # Without a worker command rank 1 runs the head's own invocation: its server compares the two.
  prepared = pair.get("prepared_gib")
  if prepared is not None and not (isinstance(prepared, (int, float)) and prepared > 0):
    errors.append(f"{where}.pair.prepared_gib: must be a positive number of GiB")
  keep = pair.get("keep")
  if keep is not None:
    if not isinstance(keep, list) or not keep or "prepare" not in pair:
      errors.append(f"{where}.pair.keep: must be a non-empty list of paths, beside a prepare command")
    else:
      for index, path in enumerate(keep):
        if not isinstance(path, str) or not path:
          errors.append(f"{where}.pair.keep[{index}]: must be a path in a rank's folder")
        else:
          _safe_relpath(path, f"{where}.pair.keep[{index}]", errors)
  for name in ("prepare", "worker"):
    command = pair.get(name)
    if command is None:
      continue
    if not isinstance(command, list) or not command:
      errors.append(f"{where}.pair.{name}: must be a non-empty list")
      continue
    for index, part in enumerate(command):
      _safe_string(part, f"{where}.pair.{name}[{index}]", errors)
  for name in ("env", "head_env", "worker_env"):
    table = pair.get(name, {})
    if not isinstance(table, dict):
      errors.append(f"{where}.pair.{name}: must be a table")
      continue
    for key, value in table.items():
      if not ENV_RE.match(key) or key == KEY_ENV or key in PAIR_NCCL:
        errors.append(f"{where}.pair.{name}.{key}: not an allowed variable name ({', '.join(PAIR_NCCL)} are the engine's)")
      _safe_string(value, f"{where}.pair.{name}.{key}", errors)
  command = runtime.get("command", [])
  reserved = runtime.get("reserved", [])
  listen = runtime.get("listen")
  if not (isinstance(listen, dict) and set(listen) == {"host", "port"} and all(isinstance(v, str) and ARG_RE.match(v) for v in listen.values())):
    errors.append(f"{where}.listen: a host-network runtime names its bind flags, as {{ host = '--host', port = '--port' }}")
  elif isinstance(command, list) and any(flag in command for flag in listen.values()):
    errors.append(f"{where}.command: the engine sets {', '.join(listen.values())} itself")
  elif not (isinstance(reserved, list) and all(flag in reserved for flag in listen.values())):
    errors.append(f"{where}.reserved: must reserve {', '.join(listen.values())}")
  return errors


ARCHITECTURES = ("dense", "moe")
INPUTS = ("text", "image")
# OpenAI's reasoning efforts, weakest first.
REASONING_EFFORTS = ("minimal", "low", "medium", "high", "xhigh", "max")


def validate_recipe(rid, recipe, runtimes, root=None, invalid_runtimes=()):
  errors = []
  where = f"recipes/{rid}"
  if not ID_RE.match(rid):
    errors.append(f"{where}: id must match {ID_RE.pattern}")
  if rid.startswith(EXTERNAL_PREFIX):
    errors.append(f"{where}: ids starting with {EXTERNAL_PREFIX} are for models Omarchy doesn't run")
  _safe_string(recipe.get("name"), f"{where}.name", errors)
  # The model maker, naming the logo the local models panel shows (assets/<vendor>.svg).
  if "vendor" in recipe and not (isinstance(recipe["vendor"], str) and ID_RE.match(recipe["vendor"])):
    errors.append(f"{where}.vendor: must match {ID_RE.pattern}")
  kind = recipe_kind(recipe)
  if kind not in KINDS:
    errors.append(f"{where}.kind: must be one of {', '.join(KINDS)}")
  if "voice_languages" in recipe:
    languages = recipe["voice_languages"]
    if (kind != "voice" or not isinstance(languages, list) or not languages
        or not all(isinstance(code, str) and VOICE_LANGUAGE_RE.fullmatch(code) for code in languages)
        or len(set(languages)) != len(languages)):
      errors.append(f"{where}.voice_languages: must list distinct language codes for a voice recipe")
  # An image model that changes a picture by an instruction, given it as a reference image,
  # rather than redrawing it from a description.
  if "edit" in recipe and (not isinstance(recipe["edit"], bool) or kind != "image"):
    errors.append(f"{where}.edit: true or false, for image models only")
  # Whether a music model sings with lyrics; omitted means true.
  if "vocals" in recipe and (not isinstance(recipe["vocals"], bool) or kind != "music"):
    errors.append(f"{where}.vocals: true or false, for music models only")
  # A model kept for trying by name (experimental) or no longer offered (retired): out of the
  # listings until it's set up, and never recommended.
  for flag in HIDDEN_FLAGS:
    if flag in recipe and not isinstance(recipe[flag], bool):
      errors.append(f"{where}.{flag}: true or false")
  if all(recipe.get(flag) is True for flag in HIDDEN_FLAGS):
    errors.append(f"{where}: experimental or retired, not both")
  # What a setup downloads, for a first-run screen to say before it starts.
  if "download_gib" in recipe and (not isinstance(recipe["download_gib"], (int, float)) or isinstance(recipe["download_gib"], bool)
                                   or not math.isfinite(recipe["download_gib"]) or recipe["download_gib"] <= 0):
    errors.append(f"{where}.download_gib: must be a finite positive number")
  # Dense or mixture of experts, shown on the recipe's card.
  if "architecture" in recipe and recipe["architecture"] not in ARCHITECTURES:
    errors.append(f"{where}.architecture: must be one of {', '.join(ARCHITECTURES)}")
  # What the model takes, which the agent overlays declare: an agent sending a
  # screenshot to a model it thinks is text-only fails every later request.
  if "input" in recipe and not (isinstance(recipe["input"], list) and "text" in recipe["input"] and all(item in INPUTS for item in recipe["input"]) and len(set(recipe["input"])) == len(recipe["input"])):
    errors.append(f"{where}.input: must list text and optionally image")
  runtime_id = recipe.get("runtime")
  runtime = runtimes.get(runtime_id) if isinstance(runtime_id, str) else None
  if isinstance(runtime_id, str) and runtime_id in invalid_runtimes:
    errors.append(f"{where}.runtime: runtime '{runtime_id}' doesn't validate")
    runtime = {}
  elif runtime is None:
    errors.append(f"{where}.runtime: unknown runtime '{runtime_id}'")
    runtime = {}
  inputs = runtime.get("inputs", {})
  hardware = recipe.get("hardware", [])
  if not isinstance(hardware, list) or not hardware:
    errors.append(f"{where}.hardware: needs at least one [[hardware]] entry")
    hardware = []
  seen_hw = set()
  for index, entry in enumerate(hardware):
    if not isinstance(entry, dict):
      errors.append(f"{where}.hardware[{index}]: must be a table")
      continue
    if "ram_class" in entry:
      errors.append(f"{where}.hardware[{index}].ram_class: measurements are per chip, not per RAM class")
    if "vram_class" in entry:
      errors.append(f"{where}.hardware[{index}].vram_class: measurements are per chip, not per VRAM class")
    if "opt_in_ctx" in entry and entry["opt_in_ctx"] not in [v.get("ctx") for v in recipe.get("variant", []) if isinstance(v, dict)]:
      errors.append(f"{where}.hardware[{index}].opt_in_ctx: must be the context of a variant")
    if not _safe_string(entry.get("gpu"), f"{where}.hardware[{index}].gpu", errors):
      continue
    if "platform" in entry and not _safe_string(entry.get("platform"), f"{where}.hardware[{index}].platform", errors):
      continue
    hw_key = (entry["gpu"], entry.get("platform"))
    if hw_key in seen_hw:
      errors.append(f"{where}.hardware[{index}]: duplicate measurement for {entry['gpu']}")
    seen_hw.add(hw_key)
    measured = entry.get("measured")
    if _safe_relpath(measured, f"{where}.hardware[{index}].measured", errors) and root and not os.path.isfile(os.path.join(root, measured)):
      errors.append(f"{where}.hardware[{index}].measured: {measured} is missing")
  artifacts = recipe.get("artifacts", [])
  if not isinstance(artifacts, list) or not artifacts:
    errors.append(f"{where}.artifacts: needs at least one [[artifacts]] entry")
    artifacts = []
  roles = {}
  for index, artifact in enumerate(artifacts):
    at = f"{where}.artifacts[{index}]"
    if not isinstance(artifact, dict):
      errors.append(f"{at}: must be a table")
      continue
    if not isinstance(artifact.get("repo"), str) or not re.match(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", artifact.get("repo", "")):
      errors.append(f"{at}.repo: must be <owner>/<name>")
    if not SHA_RE.match(str(artifact.get("revision", ""))):
      errors.append(f"{at}.revision: must be a 40-hex commit")
    _safe_string(artifact.get("license"), f"{at}.license", errors)
    files = artifact.get("files", [])
    if not isinstance(files, list) or not files:
      errors.append(f"{at}.files: must be a non-empty list")
      files = []
    files = [pattern for findex, pattern in enumerate(files) if _safe_relpath(pattern, f"{at}.files[{findex}]", errors, glob=True)]
    if "dest" in artifact:
      _safe_relpath(artifact["dest"], f"{at}.dest", errors)
    for role in ROLES:
      if role in artifact:
        # "." names the directory the artifact lands in, for servers that load a checkpoint
        # directory rather than one file; a dest keeps it apart from the other artifacts.
        if artifact[role] == ".":
          named = "dest" in artifact
          if not named:
            errors.append(f"{at}.{role}: '.' names this artifact's directory, so it needs a dest")
        else:
          named = _safe_relpath(artifact[role], f"{at}.{role}", errors)
          if named and not any(fnmatch.fnmatchcase(artifact[role], pattern) for pattern in files):
            errors.append(f"{at}.{role}: not matched by this artifact's files")
        if named:
          if role in roles:
            errors.append(f"{at}.{role}: already named by artifacts[{roles[role]}]")
          roles[role] = index
  if "model" not in roles:
    errors.append(f"{where}.artifacts: one artifact must name the model file")
  for role in ROLES[1:]:
    if role in roles and runtime and role not in inputs:
      errors.append(f"{where}.artifacts: names a {role} but runtime '{runtime_id}' has no {role} input")
  variants = recipe.get("variant", [])
  if not isinstance(variants, list) or not variants:
    errors.append(f"{where}.variant: needs at least one [[variant]]")
    variants = []
  for index, variant in enumerate(variants):
    at = f"{where}.variant[{index}]"
    if not isinstance(variant, dict):
      errors.append(f"{at}: must be a table")
      continue
    # An image model has no context: its variants may leave it out. A text model's is required.
    if ("ctx" in variant or kind == "text") and (not isinstance(variant.get("ctx"), int) or variant["ctx"] <= 0):
      errors.append(f"{at}.ctx: must be a positive integer")
      continue
    if not isinstance(variant.get("peak_ram_gib"), (int, float)) or isinstance(variant.get("peak_ram_gib"), bool) or variant["peak_ram_gib"] <= 0:
      errors.append(f"{at}.peak_ram_gib: must be a positive number")
    if "n1x_desktop_reserve_gib" in variant:
      reserve = variant["n1x_desktop_reserve_gib"]
      if type(reserve) not in (int, float) or not 0 < reserve <= RESERVE_GIB:
        errors.append(f"{at}.n1x_desktop_reserve_gib: must be positive and at most {RESERVE_GIB}")
      elif not recipe.get("experimental"):
        if reserve < N1X_MIN_RESERVE_GIB:
          errors.append(f"{at}.n1x_desktop_reserve_gib: must be at least {N1X_MIN_RESERVE_GIB} on non-experimental recipes")
        if not any(family == "nvidia-n1x" for family, _ in seen_hw):
          errors.append(f"{at}.n1x_desktop_reserve_gib: requires an N1x measurement on non-experimental recipes")
    cpu_rt = runtime_is_cpu(runtime) or not runtime
    if (not isinstance(variant.get("peak_gpu_gib"), (int, float)) or isinstance(variant.get("peak_gpu_gib"), bool)
        or (variant["peak_gpu_gib"] < 0 if cpu_rt else variant["peak_gpu_gib"] <= 0)):
      errors.append(f"{at}.peak_gpu_gib: must be a {'non-negative' if cpu_rt else 'positive'} number")
    if variant.get("ctx") and runtime and "ctx" not in inputs:
      errors.append(f"{at}: runtime '{runtime_id}' has no ctx input")
  # A video model's clip lengths: the longest it makes, and how its GPU peak grows with the clip,
  # from the variant's peak at reference_frames by gib_per_frame for each frame more.
  if "video" in recipe:
    video = recipe["video"]
    if kind != "video" or not isinstance(video, dict):
      errors.append(f"{where}.video: a table, for video models only")
    else:
      for field, number in (("max_seconds", int), ("reference_frames", int), ("fps", int), ("gib_per_frame", (int, float))):
        value = video.get(field, 24 if field == "fps" else None)
        if not isinstance(value, number) or isinstance(value, bool) or value <= 0:
          errors.append(f"{where}.video.{field}: must be a positive number")
  # The reasoning efforts the model's chat template takes, for one that refuses the rest: an agent
  # that sends another gets a 400, so the overlays send the nearest one it takes instead.
  if "reasoning_efforts" in recipe:
    efforts = recipe["reasoning_efforts"]
    if kind != "text" or not isinstance(efforts, list) or not efforts or len(set(map(str, efforts))) != len(efforts) or any(effort not in REASONING_EFFORTS for effort in efforts):
      errors.append(f"{where}.reasoning_efforts: must list some of {', '.join(REASONING_EFFORTS)}, for text models only")
  sampling = recipe.get("sampling", {})
  if not isinstance(sampling, dict):
    errors.append(f"{where}.sampling: must be a table")
    sampling = {}
  for name, value in sampling.items():
    if name not in ("temperature", "top_p", "top_k") or not isinstance(value, (int, float)):
      errors.append(f"{where}.sampling.{name}: unknown or not a number")
  args = recipe.get("server", {}).get("args", []) if isinstance(recipe.get("server", {}), dict) else None
  if not isinstance(args, list):
    errors.append(f"{where}.server.args: must be a list")
    args = []
  reserved = set(runtime.get("reserved", []))
  mapped = {mapping.get("arg", mapping.get("file_arg")) for mapping in inputs.values() if isinstance(mapping, dict)}

  def check_args(args, at):
    flags = set()
    for index, arg in enumerate(args):
      if not _safe_string(arg, f"{at}[{index}]", errors):
        continue
      flag = arg.split("=", 1)[0]
      if flag.startswith("-"):
        flags.add(flag)
      if flag in reserved:
        errors.append(f"{at}[{index}]: {flag} is reserved by runtime '{runtime_id}'")
      if flag in mapped:
        errors.append(f"{at}[{index}]: {flag} is set by Omarchy from the recipe's inputs")
      if KEY_PLACEHOLDER in arg:
        errors.append(f"{at}[{index}]: may not reference the key")
    return flags

  shared = check_args(args, f"{where}.server.args")
  # A variant's own args follow the shared ones, for settings that depend on the memory it is
  # sized for (streams, caches). They add flags; overriding a shared one would leave both.
  for index, variant in enumerate(variants):
    if not isinstance(variant, dict) or "args" not in variant:
      continue
    at = f"{where}.variant[{index}].args"
    if not isinstance(variant["args"], list):
      errors.append(f"{at}: must be a list")
      continue
    for flag in sorted(check_args(variant["args"], at) & shared):
      errors.append(f"{at}: {flag} is already in server.args")
  return errors


def voice_error_metric(language):
  return "cer" if language.split("-")[0] in ("ja", "zh", "ko", "th") else "wer"


def valid_voice_recognition_stats(error, p50, p90):
  return (
    type(error) in (int, float) and 0 <= error < 1
    and type(p50) in (int, float) and type(p90) in (int, float)
    and 0 < p50 <= p90 < float("inf")
  )


def verified_voice_measurement(root, hardware, rid, recipe, language, runtime):
  measured = hardware.get("measured")
  if not isinstance(measured, str) or not _safe_relpath(measured, "measured", []):
    return False
  try:
    with open(os.path.join(root, measured), "rb") as handle:
      record = tomllib.load(handle)
  except (OSError, ValueError):
    return False
  voice = record.get("voice")
  machine = record.get("machine")
  if not isinstance(voice, dict) or not isinstance(machine, dict):
    return False
  recorded_pins = record.get("artifacts")
  recipe_pins = recipe.get("artifacts")
  if not isinstance(recorded_pins, list) or not isinstance(recipe_pins, list):
    return False
  recorded_revisions = {(str(pin.get("repo")), str(pin.get("revision"))) for pin in recorded_pins if isinstance(pin, dict)}
  recipe_revisions = {(str(pin.get("repo")), str(pin.get("revision"))) for pin in recipe_pins if isinstance(pin, dict)}
  verified = (
    record.get("recipe") == rid
    and isinstance(record.get("image"), str)
    and record.get("image") == runtime.get("image")
    and machine.get("gpu") == hardware.get("gpu")
    and recorded_revisions == recipe_revisions
    and voice.get("language") == language
  )
  samples, error = voice.get("stt_samples"), voice.get("stt_error")
  p50, p90 = voice.get("stt_p50_ms"), voice.get("stt_p90_ms")
  split = VOICE_FLEURS_TEST.get(language.split("-")[0])
  metric = voice_error_metric(language)
  recognized = (
    voice.get("stt_metric") == metric
    and voice.get("stt_revision") == VOICE_FLEURS_REVISION
    and type(samples) is int
    and split == (voice.get("stt_split"), samples, voice.get("stt_sha256"))
    and valid_voice_recognition_stats(error, p50, p90)
  )
  if runtime.get("api") == "voice-recognition":
    return verified and recognized and voice.get("speech_available") is False
  # The original Danish spoken measurements keep their FLEURS evidence in a separate table.
  original_recognition = record.get("recognition")
  historical_danish = (
    language == "da" and record.get("measured_at") == "2026-12-14"
    and "stt_samples" not in voice and voice.get("speech_available") is not False
    and isinstance(original_recognition, dict)
    and original_recognition.get("dataset") == "google/fleurs@86d16aee3bf3cff25a23a354882b8e36a721f9b1/da_dk/test-00000-of-00001.parquet"
    and original_recognition.get("utterances") == 930
    and valid_voice_recognition_stats(original_recognition.get("word_error_rate"),
                                      original_recognition.get("final_p50_ms"),
                                      original_recognition.get("final_p90_ms"))
  )
  if not historical_danish:
    roundtrip = voice.get("roundtrip_error")
    verified = (
      verified and recognized and voice.get("speech_available") is True
      and voice.get("roundtrip_metric") == metric
      and type(roundtrip) in (int, float) and 0 <= roundtrip < 1
    )
  classifier = voice.get("language_id_model")
  checked = voice.get("language_id_checked")
  return (
    verified
    and voice.get("language_id_unit") == "reply"
    and classifier == "speechbrain/lang-id-voxlingua107-ecapa@0253049ae131d6a4be1c4f0d8b0ff483a0f8c8e9"
    and type(checked) is int and checked >= 8
    and type(voice.get("language_id_matching")) is int
    and voice["language_id_matching"] == checked
  )


def validate_best(best, recipes, root=None, runtimes=None):
  errors = []
  classes = best.get("class", [])
  if not isinstance(classes, list) or not classes:
    return ["best.toml: needs at least one [[class]]"]
  seen = {}
  for index, entry in enumerate(classes):
    where = f"best.toml class[{index}]"
    if not isinstance(entry, dict):
      errors.append(f"{where}: must be a table")
      continue
    mem_class = entry_memory_class(entry)
    if mem_class is None:
      errors.append(f"{where}: needs exactly one of ram_class ({RAM_CLASSES}) or vram_class ({VRAM_CLASSES})")
    if not _safe_string(entry.get("gpu"), f"{where}.gpu", errors):
      continue
    if "platform" in entry:
      errors.append(f"{where}.platform: not a class selector; use gpu and ram_class or vram_class")
    selectors = (gpu_class(entry.get("gpu")), mem_class)
    if selectors in seen:
      errors.append(f"{where}: same selectors as class[{seen[selectors]}]")
    seen[selectors] = index
    # A machine too small for any text model can still be recommended pictures, clips or music,
    # so a class needs a list of some kind, not necessarily text.
    names = entry.get("recipes", [])
    if not isinstance(names, list):
      errors.append(f"{where}.recipes: must be a list")
      continue
    if not any(entry.get(field) for field in BEST_USES.values()):
      errors.append(f"{where}: must recommend at least one model ({', '.join(BEST_USES.values())})")
      continue
    # `recipes` choose the agents' model and `use best text`; the other kinds' lists, the models
    # recommended beside it, each its own `use best <kind>`.
    listed = []
    for kind, field in BEST_USES.items():
      values = names if field == "recipes" else entry.get(field, [])
      if field == "voice" and isinstance(values, dict):
        for language, voice_recipes in values.items():
          at = f"{field}.{language}"
          if not VOICE_LANGUAGE_RE.fullmatch(language) or not isinstance(voice_recipes, list) or not voice_recipes:
            errors.append(f"{where}.{at}: must be a nonempty list for a language code")
            continue
          listed += [(at, kind, name, language) for name in voice_recipes]
        continue
      if not isinstance(values, list):
        errors.append(f"{where}.{field}: must be a list")
        continue
      listed += [(field, "text" if kind == "voice-brain" else kind, name, "en") for name in values]
    for field, kind, name, language in listed:
      recipe = recipes.get(name) if isinstance(name, str) else None
      if recipe is None:
        errors.append(f"{where}: unknown recipe '{name}'")
        continue
      if recipe_kind(recipe) != kind:
        errors.append(f"{where}.{field}: '{name}' is of kind {recipe_kind(recipe)}, not {kind}")
        continue
      speech_languages = recipe.get("voice_languages", ["en"])
      if kind == "voice" and (not isinstance(speech_languages, list) or language not in speech_languages):
        errors.append(f"{where}.{field}: '{name}' does not list {language} in voice_languages")
        continue
      hidden = next((flag for flag in HIDDEN_FLAGS if recipe.get(flag)), None)
      if hidden:
        errors.append(f"{where}.{field}: '{name}' is {hidden}, so it can't be recommended")
        continue
      qualified = [
        hw
        for hw in (recipe.get("hardware") if isinstance(recipe.get("hardware"), list) else []) if isinstance(hw, dict)
        and gpu_class(hw.get("gpu")) == gpu_class(entry.get("gpu"))
      ]
      if not qualified:
        errors.append(f"{where}: recipe '{name}' has no measured [[hardware]] entry for this GPU")
      elif root is not None and kind == "voice":
        runtime_id = recipe.get("runtime")
        runtime = (runtimes or {}).get(runtime_id, {}) if isinstance(runtime_id, str) else {}
        recognition_only = runtime.get("api") == "voice-recognition"
        if (language != "en" or recognition_only) and not any(
          verified_voice_measurement(root, hw, name, recipe, language, runtime) for hw in qualified
        ):
          required = "a recognition measurement" if recognition_only else "passing spoken-language and recognition evidence"
          errors.append(f"{where}.{field}: '{name}' needs {required} for this image and GPU")
  return errors


def _load_toml_dir(root, sub):
  items = {}
  directory = os.path.join(root, sub)
  if not os.path.isdir(directory):
    return items
  for name in sorted(os.listdir(directory)):
    if name.endswith(".toml"):
      with open(os.path.join(directory, name), "rb") as handle:
        items[name[:-5]] = tomllib.load(handle)
  return items


class Catalog:
  def __init__(self, root):
    self.root = root
    with open(os.path.join(root, "catalog.toml"), "rb") as handle:
      self.meta = tomllib.load(handle)
    self.runtimes = _load_toml_dir(root, "runtimes")
    self.recipes = _load_toml_dir(root, "recipes")
    with open(os.path.join(root, "best.toml"), "rb") as handle:
      self.best = tomllib.load(handle)

  def errors(self):
    errors = []
    if self.meta.get("schema") != SCHEMA:
      errors.append(f"catalog.toml: schema {self.meta.get('schema')} is not {SCHEMA}")
    invalid = set()
    for rid, runtime in self.runtimes.items():
      found = validate_runtime(rid, runtime, self.root)
      errors += found
      if found:
        invalid.add(rid)
    valid = {rid: runtime for rid, runtime in self.runtimes.items() if rid not in invalid}
    for rid, recipe in self.recipes.items():
      errors += validate_recipe(rid, recipe, valid, self.root, invalid)
    errors += validate_best(self.best, self.recipes, self.root, self.runtimes)
    return errors


def load_catalog_dir(root):
  try:
    return Catalog(root)
  except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
    raise LocalError(f"Catalog at {root} can't be read: {error}")


# ---------------------------------------------------------------- installed catalog


def load_catalog():
  root = os.environ.get("OMARCHY_LOCAL_AI_CATALOG", os.path.dirname(os.path.realpath(__file__)))
  catalog = load_catalog_dir(root)
  errors = catalog.errors()
  if errors:
    raise LocalError("Catalog failed validation:\n  " + "\n  ".join(errors))
  return catalog


# ---------------------------------------------------------------- compatibility and best


def _parse_compute_cap(value):
  if not isinstance(value, str):
    return None
  match = re.fullmatch(r"(\d+)\.(\d+)", value.strip())
  return (int(match.group(1)), int(match.group(2))) if match else None


def compute_cap_supported(runtime, gpu):
  """Whether `gpu`'s CUDA compute capability matches `runtime`'s optional `compute_caps` list."""
  caps = runtime.get("compute_caps")
  if not caps:
    return True
  have = _parse_compute_cap(gpu.get("compute_cap"))
  if have is None:
    return False
  for entry in caps:
    if entry.endswith("+"):
      floor = _parse_compute_cap(entry[:-1])
      if floor is not None and have >= floor:
        return True
    elif have == _parse_compute_cap(entry):
      return True
  return False


# Most CUDA images are built with CUDA 13.4, whose compressed fatbins an older driver can't read: on the 580
# driver (CUDA 13.0) they fail to load with "no kernel image is available for execution on the device".
# A runtime known to work on an older driver says so in `nvidia_driver`.
NVIDIA_DRIVER_FLOOR = 615


def driver_supported(runtime, gpu):
  """Whether `gpu`'s NVIDIA driver can load a CUDA runtime's kernels. A driver that wasn't read gets the benefit
  of the doubt."""
  if "cdi-nvidia" not in (runtime.get("run") or {}).get("devices", []):
    return True
  major = str(gpu.get("driver_version") or "").split(".")[0]
  return not major.isdigit() or int(major) >= runtime.get("nvidia_driver", NVIDIA_DRIVER_FLOOR)


def runtime_supports(runtime, gpu):
  """Whether the runtime's image works on this GPU: its vendor, its class, or
  `nvidia-discrete` for discrete NVIDIA GPUs, is in `gpus`, its compute capability
  matches `compute_caps` when the runtime restricts CUDA targets, and a CUDA runtime's
  driver is new enough. An architecture-specific image also has to match the host."""
  if "arch" in runtime and runtime["arch"] != platform.machine():
    return False
  if bool(runtime.get("pair")) != (gpu.get("nodes", 1) == 2):
    return False
  if runtime_is_cpu(runtime):
    return True
  if gpu["vendor"] == "cpu":
    return False
  gpus = runtime.get("gpus", [])
  matched = (
    (gpu["vendor"] == "nvidia" and not gpu.get("unified") and "nvidia-discrete" in gpus)
    or gpu["vendor"] in gpus
    or gpu_class(gpu["family"]) in gpus
  )
  return matched and compute_cap_supported(runtime, gpu) and driver_supported(runtime, gpu)


def fits(variant, profile, gpu):
  """Static fit of a variant on this machine, as Omarchy runs now: (ok, reason)."""
  tiny = bool(profile.get("tiny"))
  ok, reason = _fits(variant, profile, gpu, tiny)
  if not ok and not tiny and _fits(variant, profile, gpu, True)[0]:
    reason += "; it fits in Tiny (omarchy system tiny on)"
  return ok, reason


def check_tiny_only(variant, profile, gpu):
  """Refuses a start on the full desktop of a model set up in Tiny that fits only there: what's
  free right now doesn't tell, as the desktop grows after the model has loaded."""
  if not profile.get("tiny"):
    ok, reason = fits(variant, profile, gpu)
    if not ok and _fits(variant, profile, gpu, True)[0]:
      raise LocalError(f"The model {reason}", short="Fits only in Tiny")


def _fits(variant, profile, gpu, tiny):
  # Judged by the most the GPU can be given: use raises a cap that's lower.
  ceiling = gpu.get("max_memory_gib", gpu["memory_gib"])
  if tiny:
    ceiling = max(ceiling, gpu_memory_ceiling_gib(gpu, profile["ram_gib"], True))
  if variant["peak_gpu_gib"] > 0 and variant["peak_gpu_gib"] > ceiling:
    return False, f"needs {variant['peak_gpu_gib']:g} GiB GPU-addressable memory, this GPU has {floor_gib(ceiling)}"
  if discrete_variant(variant) and not discrete_gpu(gpu):
    return False, f"sized for a discrete GPU's own {variant['peak_gpu_gib']:g} GiB of VRAM"
  uma = _uma_vram_gib(gpu)
  total_ram = profile["ram_gib"] + uma
  host_reserve = reserve = desktop_reserve_gib(tiny)
  # The firmware reservation belongs to the laptop platform.
  if profile.get("platform") == "aarch64-n1x" and gpu.get("unified") and gpu_class(gpu["family"]) == "nvidia-gb10":
    reserve = min(reserve, variant.get("n1x_desktop_reserve_gib", reserve))
  if variant["peak_ram_gib"] + reserve > total_ram:
    return False, f"needs {variant['peak_ram_gib']:g} GiB RAM plus {reserve:g} GiB for the desktop, this machine has {floor_gib(total_ram)}"
  if uma > 0:
    host_ram = max(0, variant["peak_ram_gib"] - max(0, variant["peak_gpu_gib"]))
    if host_ram + host_reserve > profile["ram_gib"]:
      return False, f"needs {host_ram:g} GiB host RAM plus {host_reserve} GiB for the desktop, this machine has {floor_gib(profile['ram_gib'])}"
  return True, ""


def ordered_variants(recipe, gpu):
  discrete = discrete_gpu(gpu)
  return sorted(recipe.get("variant", []),
                key=lambda v: (v.get("ctx") or 0, discrete and discrete_variant(v), v["peak_ram_gib"]), reverse=True)


def opt_in_ctx(recipe, gpu):
  """The context a recipe gives this chip only when `--ctx` asks for it, or 0."""
  return next((hw["opt_in_ctx"] for hw in recipe.get("hardware", []) if hw.get("gpu") == gpu["family"] and "opt_in_ctx" in hw), 0)


def pick_variant(recipe, profile, gpu, ctx=None):
  # The largest context first, and at the same context the larger setup (more streams, a bigger
  # prompt cache) where it fits, so a smaller machine falls back to the variant sized for it.
  # An image model's variants have no context and go by memory alone. On a discrete GPU a variant
  # sized for its VRAM comes first at the same context: one sized for unified memory counts the
  # GPU's share as RAM, which a card's weights don't take.
  variants = ordered_variants(recipe, gpu)
  if ctx:
    variants = [v for v in variants if v.get("ctx") == ctx]
    if not variants:
      raise LocalError(f"No measured variant with ctx {ctx} (have: {', '.join(str(v['ctx']) for v in recipe.get('variant', []) if v.get('ctx')) or 'none'})")
  else:
    variants = [v for v in variants if v.get("ctx") != opt_in_ctx(recipe, gpu)]
  if not discrete_gpu(gpu):
    variants = [v for v in variants if not discrete_variant(v)] or variants
  reasons = []
  for variant in variants:
    ok, reason = fits(variant, profile, gpu)
    if ok:
      return variant, ""
    reasons.append(reason)
  return None, reasons[-1] if reasons else "no variants"


def compatibility(catalog, rid, profile, gpu, ctx=None):
  recipe = catalog.recipes[rid]
  runtime = catalog.runtimes.get(recipe.get("runtime"), {})
  # Whether it works here and whether it fits: measurements decide only what best.toml recommends.
  if not runtime_supports(runtime, gpu):
    if not driver_supported(runtime, gpu):
      return None, (f"runtime {recipe.get('runtime')} needs NVIDIA driver {runtime.get('nvidia_driver', NVIDIA_DRIVER_FLOOR)} or newer, "
                    f"this machine has {gpu['driver_version']}")
    return None, f"runtime {recipe.get('runtime')} can't run on {gpu['family']}"
  if gpu.get("issue"):
    return None, gpu["issue"]
  return pick_variant(recipe, profile, gpu, ctx)


def local_held_vram_gib(gpu):
  """The VRAM of a discrete card that running or stopping local models hold: what letting them finish stopping would free."""
  held = 0
  for rid in known_models():
    props = unit_props(rid, "ActiveState", "ControlGroup")
    if props.get("ActiveState") in ("active", "activating", "reloading", "deactivating") and props.get("ControlGroup"):
      held += gpu_held_vram_bytes(props["ControlGroup"], gpu)
  return gib(held)


def vram_room_gib(gpu):
  """What a discrete card could give a model: its free VRAM and what stopping every local model would free."""
  return free_memory(gpu)[1] + local_held_vram_gib(gpu)


def roomy_variant(recipe, variant, profile, gpu, *, allow_shorter=False):
  """The variant to set up on a discrete card that something besides local models shares, such
  as the desktop it drives. Fit goes by the card's size, so the largest variant can fit a card
  and never what the desktop leaves of it: a 15 GiB variant on a 16 GB card whose desktop holds
  2. Stopping every local model wouldn't make that room, so use the largest variant the card
  can give. An explicitly requested context can only use variants at that context."""
  if not discrete_gpu(gpu) or variant["peak_gpu_gib"] <= 0:
    return variant
  room = vram_room_gib(gpu)
  if variant["peak_gpu_gib"] <= room:
    return variant
  ctx = variant.get("ctx")
  for other in ordered_variants(recipe, gpu):
    other_ctx = other.get("ctx")
    context_fits = other_ctx == ctx or (allow_shorter and ctx and other_ctx and other_ctx < ctx)
    if (other is not variant and context_fits and 0 < other["peak_gpu_gib"] <= room
        and fits(other, profile, gpu)[0]):
      return other
  return variant


def roomiest_card(catalog, rid, profile, gpu, ctx=None):
  """Where a recipe set up without `--gpu` goes when several discrete cards can run it: the card
  it is on already, else one that can start it now, then one that could once local models stop,
  each with the largest setup that has room. The card that drives the desktop may have none."""
  cards = [card for card in profile["gpus"] if discrete_gpu(card) and compatibility(catalog, rid, profile, card, ctx)[0]]
  if gpu not in cards or len(cards) < 2:
    return gpu
  manifest = load_model(rid)
  try:
    if manifest and (current := manifest_gpu(profile, manifest)) in cards:
      return current
  except LocalError:
    pass  # That card is gone, and no other of its family is here.
  variants = [v for v in ordered_variants(catalog.recipes[rid], gpu) if not ctx or v.get("ctx") == ctx]

  def room(card):
    free = free_memory(card)[1]
    for now, vram in ((True, free), (False, free + local_held_vram_gib(card))):
      for index, variant in enumerate(variants):
        if variant["peak_gpu_gib"] <= vram and fits(variant, profile, card)[0]:
          return now, -index, gpu_rank(card)
    return False, -len(variants), gpu_rank(card)

  return max(cards, key=room)


def class_recipes(entry, field, language="en"):
  values = entry.get(field, [])
  if field == "voice":
    if isinstance(values, dict):
      return values.get(language) or values.get(language.split("-")[0], [])
    if language.split("-")[0] != "en":
      return []
  return values


def match_class(best, profile, gpu, field="recipes", language="en"):
  """The class this machine takes its `field` list from: its own GPU class at its memory class
  (ram_class for unified GPUs, vram_class for discrete GPUs), or, where that lists none,
  the nearest smaller memory class of the same GPU that does. A bigger machine recommends what
  a smaller one does until best.toml says otherwise, so a recommendation needs measuring only
  on the smallest machine that makes it."""
  want_kind, want_size = gpu_memory_class(profile, gpu)
  same = []
  for entry in best.get("class", []):
    if gpu_class(entry["gpu"]) != gpu_class(gpu["family"]) or field not in entry:
      continue
    if field == "voice" and entry[field] and not class_recipes(entry, field, language):
      continue
    mem = entry_memory_class(entry)
    if mem and mem[0] == want_kind and mem[1] <= want_size:
      same.append((mem[1], entry))
  match = max(same, key=lambda pair: pair[0], default=(0, {}))[1]
  return match if class_recipes(match, field, language) else None


def resolve_best(catalog, profile, gpu=None, ctx=None, field="recipes", language="en"):
  """The first fitting recipe of the class of `gpu`, or, with none named, of this machine's
  GPUs from the strongest down (a pair's class first, then discrete GPUs, then integrated ones),
  falling back to the CPU class when best.toml recommends one for `field`.
  `field` is the class's list to choose from: its text recipes, or another kind's list (BEST_FIELDS)."""
  if gpu is not None:
    return _resolve_class(catalog, profile, gpu, ctx, field, language)
  candidates = best_devices(catalog, profile, field, language)
  if not candidates:
    if field == "voice":
      raise LocalError(f"No voice model is recommended for {language} on this machine yet")
    raise LocalError("No supported GPU found on this machine")
  failures = []
  for candidate in candidates:
    try:
      return _resolve_class(catalog, profile, candidate, ctx, field, language)
    except LocalError as error:
      failures.append((candidate, error))
  # The most telling failure: the first candidate that has a recommendation for this field (else any).
  classed = [error for candidate, error in failures if match_class(catalog.best, profile, candidate, field, language)]
  if not classed:
    classed = [error for candidate, error in failures if match_class(catalog.best, profile, candidate)]
  raise classed[0] if classed else failures[0][1]


def best_devices(catalog, profile, field, language="en"):
  devices = sorted(profile["gpus"], key=gpu_rank, reverse=True)
  cpu = cpu_device(profile)
  if match_class(catalog.best, profile, cpu, field, language) is not None:
    devices.append(cpu)
  return devices


def _resolve_class(catalog, profile, gpu, ctx=None, field="recipes", language="en"):
  entry = match_class(catalog.best, profile, gpu, field, language)
  if entry is None and field == "voice":
    raise LocalError(f"No voice model is recommended for {language} on {gpu['family']} yet")
  if entry is None and match_class(catalog.best, profile, gpu) is not None:
    kind = next((name for name, listed in BEST_USES.items() if listed == field), field)
    raise LocalError(f"No {kind} model is recommended for this machine yet ({gpu['family']}, {gpu_memory_label(profile, gpu)})")
  if entry is None:
    near = [rid for rid, recipe in catalog.recipes.items() if any(gpu_class(hw.get("gpu")) == gpu_class(gpu["family"]) for hw in recipe.get("hardware", []))]
    raise LocalError(
      f"No recommendation for this machine yet ({gpu['family']}, {gpu_memory_label(profile, gpu)}, {profile['platform']}).\n"
      + (f"Recipes measured on the same GPU family: {', '.join(near)}" if near else "No recipes are measured on this GPU family yet.")
    )
  skipped = []
  for rid, variant, reason in class_variants(catalog, profile, gpu, entry, ctx, field, language):
    if variant:
      return rid, variant, skipped, gpu
    skipped.append((rid, reason))
  details = "; ".join(f"{rid}: {reason}" for rid, reason in skipped)
  raise LocalError(f"No recommended recipe fits this machine: {details}")


def class_variants(catalog, profile, gpu, entry, ctx, field, language="en"):
  for rid in class_recipes(entry, field, language):
    if rid not in catalog.recipes:
      continue
    try:
      variant, reason = compatibility(catalog, rid, profile, gpu, ctx)
    except LocalError as error:
      # A requested context this recipe has no variant for passes to the next recommendation.
      variant, reason = None, str(error)
    yield rid, variant, reason


def voice_brain_recommendations(catalog, profile):
  field = BEST_USES["voice-brain"]
  ordered = {}
  for gpu in best_devices(catalog, profile, field):
    entry = match_class(catalog.best, profile, gpu, field)
    if entry:
      for rid, variant, _ in class_variants(catalog, profile, gpu, entry, None, field):
        if variant:
          ordered[rid] = None
  return list(ordered)


def recipe_listing(catalog, profile, running=(), experimental=False, retired=False):
  """The catalog's recipes for this machine. An experimental or retired one is left out unless
  it's set up here, so it can still be started, stopped and removed, or experimental or retired
  asks for those too."""
  shown = {"experimental": experimental, "retired": retired}
  rows = []
  ranks = {}
  try:
    gpu = choose_gpu(profile)
  except LocalError as error:
    gpu, gpu_error = None, str(error)
  best_ids = set()
  for field in BEST_FIELDS.values():
    try:
      best_ids.add(resolve_best(catalog, profile, field=field)[0])
    except LocalError:
      pass
  for rid in sorted(catalog.recipes):
    recipe = catalog.recipes[rid]
    if any(recipe.get(flag) and not shown[flag] for flag in HIDDEN_FLAGS) and not recipe_installed(rid):
      continue
    runtime = catalog.runtimes.get(recipe.get("runtime"), {})
    if gpu or runtime_is_cpu(runtime):
      own = recipe_gpu(profile, recipe, runtime=runtime)
      variant, reason = compatibility(catalog, rid, profile, own)
    else:
      own, variant, reason = None, None, gpu_error
    review = load_review(catalog, runtime) if runtime.get("tier") == "third-party" else {}
    measured = load_measurement(catalog, recipe, profile, own) if variant else {}
    kind = recipe_kind(recipe)
    field = BEST_FIELDS.get(kind, "recipes")
    cls = match_class(catalog.best, profile, own, field) if own else None
    cls_list = class_recipes(cls, field) if cls else []
    cls_rank = len(cls_list) - cls_list.index(rid) if rid in cls_list else 0
    specific_gpu = own is not None and not runtime_is_cpu(runtime) and gpu_class(own["family"]) in runtime.get("gpus", [])
    ranks[rid] = (
      not recipe.get("experimental") and not recipe.get("retired"),
      not runtime_is_cpu(runtime),
      rid in best_ids,
      cls_rank,
      specific_gpu,
      own is gpu,
      bool(measured),
      (variant.get("ctx") or 0) if variant else 0,
      variant_memory_gib(variant) or 0,
    )
    discrete_vram = bool(variant and own is not None and discrete_gpu(own) and variant["peak_gpu_gib"] > 0)
    rows.append({
      "id": rid,
      "kind": kind,
      **({"voice_languages": recipe.get("voice_languages", ["en"])} if kind == "voice" else {}),
      "edit": bool(recipe.get("edit")),
      **({"vocals": bool(recipe.get("vocals", True))} if kind == "music" else {}),
      "name": recipe.get("name", rid),
      "runtime": recipe.get("runtime", ""),
      "tier": runtime.get("tier", ""),
      "publisher": review.get("publisher", ""),
      "vendor": recipe.get("vendor", ""),
      "architecture": recipe.get("architecture", ""),
      "installed": recipe_installed(rid),
      "experimental": bool(recipe.get("experimental")),
      "retired": bool(recipe.get("retired")),
      "available": variant is not None,
      "reason": "" if variant else reason,
      # The recommendation of its kind: the agents' model, or the image model beside it.
      "best": rid in best_ids,
      "active": rid in running,
      # What the card shows: the measured footprint (VRAM on discrete GPUs, RAM on unified/CPU),
      # host RAM needed, context and speed at a long prompt on this chip.
      "memory_gib": variant["peak_gpu_gib"] if discrete_vram else variant_memory_gib(variant),
      "ram_gib": variant["peak_ram_gib"] if variant else None,
      "memory_kind": ("vram" if discrete_vram else "ram") if variant else None,
      # What its setup downloads, when the recipe says.
      "download_gib": recipe.get("download_gib"),
      "context": variant.get("ctx") if variant else None,
      "decode_tok_s": measured.get("long", {}).get("decode_tok_s"),
      "prefill_tok_s": measured.get("long", {}).get("prefill_tok_s"),
    })
  # Only offer one build of each (kind, name) on a machine: keep the strongest fitting recipe
  # (non-hidden over experimental/retired, GPU over CPU, recommended over not, chip-specific
  # runtime over vendor-wide, the strongest GPU over another, measured on this chip over
  # unmeasured, then larger context and memory footprint) and hide the smaller/fallback builds unless already installed.
  winners = {}
  for row in rows:
    if not row["available"]:
      continue
    key = (row["kind"], row["name"])
    rank = ranks[row["id"]]
    if key not in winners or rank > winners[key][0]:
      winners[key] = (rank, row)
  for row in rows:
    key = (row["kind"], row["name"])
    if row["available"] and not row["installed"] and key in winners and winners[key][1]["id"] != row["id"]:
      winner = winners[key][1]
      row["available"] = False
      if runtime_is_cpu(catalog.runtimes.get(row["runtime"], {})) and not runtime_is_cpu(catalog.runtimes.get(winner["runtime"], {})):
        row["reason"] = "A GPU build runs on this machine"
      else:
        row["reason"] = f"Superseded by {winner['id']} on this machine"
  return rows


def recipe_installed(rid):
  """Installed means the recipe has a current manifest."""
  return os.path.isfile(model_manifest_path(rid))


def load_measurement(catalog, recipe, profile, gpu):
  """The bench numbers the catalog recorded for this recipe on this chip: its own
  family's where it has them, else those of a family sharing the class (a GB10's for an N1x)."""
  matches = [hw for hw in recipe.get("hardware", [])
             if gpu_class(hw.get("gpu")) == gpu_class(gpu["family"])
             and hw.get("platform") in (None, profile["platform"])]
  for hw in sorted(matches, key=lambda hw: hw.get("gpu") != gpu["family"])[:1]:
    try:
      with open(os.path.join(catalog.root, hw["measured"]), "rb") as handle:
        return tomllib.load(handle)
    except (OSError, KeyError, tomllib.TOMLDecodeError):
      return {}
  return {}


def load_review(catalog, runtime):
  path = runtime.get("review")
  if not path:
    return {}
  try:
    with open(os.path.join(catalog.root, path), "rb") as handle:
      return tomllib.load(handle)
  except (OSError, tomllib.TOMLDecodeError):
    return {}


def write_list_cache(rows):
  write_atomic(os.path.join(state_dir(), "list.json"), json.dumps(rows, indent=2) + "\n")


# ---------------------------------------------------------------- Hugging Face artifacts


def hf_token():
  token = os.environ.get("HF_TOKEN", "")
  if not token:
    token = _read(os.path.join(home(), ".cache", "huggingface", "token"))
  return token


WEIGHT_LOCK_SCHEMA = 1
WEIGHT_LOCK_RELPATH = os.path.join("recipes", "weights.lock.json")
WEIGHT_MIRROR_CN = "https://ai.omarchy.cn"
WEIGHT_EXCLUDED_LICENSES = ("minimax",)


def _origin(url):
  parsed = urllib.parse.urlparse(url)
  scheme = (parsed.scheme or "").lower()
  port = parsed.port or (443 if scheme == "https" else 80 if scheme == "http" else None)
  return (scheme, (parsed.hostname or "").lower(), port)


class _SafeAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
  """Drop Authorization header whenever a redirect changes origin so HF_TOKEN never leaks."""

  def redirect_request(self, req, fp, code, msg, headers, newurl):
    new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
    if new_req is not None and _origin(req.full_url) != _origin(new_req.full_url):
      new_req.remove_header("Authorization")
    return new_req


_SAFE_OPENER = urllib.request.build_opener(_SafeAuthRedirectHandler())


def _is_hf_url(url):
  return _origin(url) == ("https", "huggingface.co", 443)


def _hf_headers(url, extra=None):
  headers = {"User-Agent": "omarchy-agent-local"}
  if extra:
    headers.update(extra)
  token = hf_token()
  if token and _is_hf_url(url):
    headers["Authorization"] = f"Bearer {token}"
  return headers


def weight_mirror_excluded(license_name):
  low = (license_name or "").lower()
  return any(tok in low for tok in WEIGHT_EXCLUDED_LICENSES)


def weight_urls(record):
  hf_url = f"https://huggingface.co/{record['repo']}/resolve/{record['revision']}/{urllib.request.quote(record['path'])}"
  if machine_region() == "cn" and record.get("sha256") and not weight_mirror_excluded(record.get("license")):
    return [f"{WEIGHT_MIRROR_CN}/models/sha256/{record['sha256']}", hf_url]
  return [hf_url]


def load_weight_lock(root=None):
  if root is None:
    root = os.environ.get("OMARCHY_LOCAL_AI_CATALOG", os.path.dirname(os.path.realpath(__file__)))
  path = os.path.join(root, WEIGHT_LOCK_RELPATH)
  if not os.path.isfile(path):
    return {}
  try:
    with open(path, encoding="utf-8") as handle:
      data = json.load(handle)
  except (OSError, ValueError) as error:
    raise LocalError(f"Weight lock at {path} can't be read: {error}")
  if not isinstance(data, dict) or data.get("schema") != WEIGHT_LOCK_SCHEMA or not isinstance(data.get("repos"), dict):
    raise LocalError(f"Weight lock at {path} has unsupported schema")
  return data["repos"]


def http_json(url, timeout=60):
  request = urllib.request.Request(url, headers=_hf_headers(url))
  try:
    with _SAFE_OPENER.open(request, timeout=timeout) as response:
      return json.load(response)
  except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException, ValueError) as error:
    raise LocalError(f"Can't read {url}: {error}")


def hf_tree(repo, revision, cache):
  key = f"{repo}@{revision}"
  if key not in cache:
    url = f"https://huggingface.co/api/models/{repo}/tree/{revision}?recursive=1"
    items = []
    while url:
      try:
        with _SAFE_OPENER.open(urllib.request.Request(url, headers=_hf_headers(url)), timeout=60) as response:
          page = json.load(response)
          link = response.headers.get("Link", "")
      except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException, ValueError) as error:
        raise LocalError(f"Can't read {url}: {error}")
      if not isinstance(page, list):
        raise LocalError(f"Unexpected tree response from {url}")
      items.extend(page)
      nxt = re.search(r'<([^>]+)>;\s*rel="next"', link)
      url = urllib.parse.urljoin(url, nxt.group(1)) if nxt else ""
    cache[key] = items
  return cache[key]


def build_artifacts(recipe, tree_cache=None, lock=None, allow_hf=True):
  """Expand a recipe's artifacts from the signed weight lockfile, falling back to HF tree API."""
  tree_cache = {} if tree_cache is None else tree_cache
  if lock is None:
    lock = load_weight_lock()
  files = []
  destinations = {}
  roles = {}
  for artifact in recipe["artifacts"]:
    repo_key = f"{artifact['repo']}@{artifact['revision']}"
    locked = lock.get(repo_key) if repo_key not in tree_cache else None
    if locked is not None:
      tree = [{"type": "file", **entry} for entry in locked]
    elif allow_hf:
      tree = [entry for entry in hf_tree(artifact["repo"], artifact["revision"], tree_cache) if entry.get("type") == "file"]
    else:
      raise LocalError(f"{artifact['repo']}@{artifact['revision'][:12]} is missing from weights.lock.json; run `omarchy-local-ai lock .`")
    for pattern in artifact["files"]:
      matched = [entry for entry in tree if fnmatch.fnmatchcase(entry["path"], pattern)]
      if not matched and locked is not None and allow_hf:
        tree = [entry for entry in hf_tree(artifact["repo"], artifact["revision"], tree_cache) if entry.get("type") == "file"]
        matched = [entry for entry in tree if fnmatch.fnmatchcase(entry["path"], pattern)]
      if not matched:
        raise LocalError(f"{artifact['repo']}@{artifact['revision'][:12]} has no file matching {pattern}")
      for entry in matched:
        path = entry["path"]
        if path.startswith("/") or ".." in path.split("/"):
          raise LocalError(f"{artifact['repo']} lists an unsafe path: {path}")
        dest = f"{artifact['dest']}/{path}" if artifact.get("dest") else path
        if dest in destinations:
          if destinations[dest]["repo"] == artifact["repo"] and destinations[dest]["path"] == path:
            continue
          raise LocalError(f"Two artifacts land at {dest}")
        lfs = entry.get("lfs") or {}
        record = {
          "repo": artifact["repo"],
          "revision": artifact["revision"],
          "path": path,
          "dest": dest,
          "size": int(lfs.get("size", entry.get("size", 0))),
          "license": artifact["license"],
        }
        sha = entry.get("sha256") or lfs.get("oid")
        if sha:
          record["sha256"] = sha
        if entry.get("git_oid") or (not lfs.get("oid") and entry.get("oid")):
          record["git_oid"] = entry.get("git_oid") or entry["oid"]
        destinations[dest] = record
        files.append(record)
    for role in ROLES:
      if role in artifact:
        target = artifact[role]
        if target == ".":
          roles[role] = artifact["dest"]
        else:
          roles[role] = f"{artifact['dest']}/{target}" if artifact.get("dest") else target
  return files, roles


def blob_path(record):
  if "git_oid" in record:
    return os.path.join(data_dir(), "blobs", "git", record["git_oid"])
  return os.path.join(data_dir(), "blobs", "sha256", record["sha256"])


def partial_path(record):
  return os.path.join(data_dir(), "staging", os.path.basename(blob_path(record)) + ".part")


def saved_weight_bytes(path, size):
  try:
    info = os.lstat(path)
  except FileNotFoundError:
    return 0
  if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > size:
    return 0
  # A sparse or compressed prefix can occupy fewer blocks than its resume offset.
  return min(info.st_size, info.st_blocks * 512)


def _hasher(record):
  if "sha256" in record:
    return hashlib.sha256(), record["sha256"]
  digest = hashlib.sha1()
  digest.update(f"blob {record['size']}\0".encode())
  return digest, record["git_oid"]


def verify_file(path, record):
  if os.path.getsize(path) != record["size"]:
    return False
  digest, expected = _hasher(record)
  with open(path, "rb") as handle:
    while chunk := handle.read(16 * 2**20):
      digest.update(chunk)
  return digest.hexdigest() == expected


class _Cancelled(Exception):
  """Internal signal used to stop a sibling download or image pull when the other fails."""


class Progress:
  """Bytes a setup fetches: printed every few seconds and, with a recipe id,
  published to the local models panel through the setup's installing record."""

  def __init__(self, total=0, rid=None):
    self.total = total
    self.done = 0
    self.image = (0, 0)
    self.extract = (0, 0)
    self.skipped = 0
    self.lock = threading.Lock()
    self.last = 0
    self.published = 0
    self.started = time.time()
    self.rid = rid
    # (time, bytes) samples over the last few seconds, for the speed the panel shows
    self.samples = [(self.started, 0)]

  def grow(self, amount):
    with self.lock:
      self.total += amount
    self.publish(force=True)

  def expect_image(self, total):
    """Reserve the runtime image's download and unpack share before weights start,
    so the bar advances straight to 100% instead of jumping back when the pull begins."""
    with self.lock:
      self.image = (0, total)
      self.extract = (0, int(total * IMAGE_EXTRACT_WEIGHT))
    self.publish(force=True)

  def add(self, amount):
    with self.lock:
      self.done += amount
      now = time.time()
      if now - self.last >= 5 or self.done >= self.total:
        self.last = now
        rate = self.done / max(now - self.started, 0.001)
        say(f"  {gib(self.done):6.1f} / {gib(self.total):.1f} GiB  {rate / 2**20:6.0f} MiB/s")
    self.publish()

  def resumed(self, amount):
    """Bytes already on disk from an interrupted download: done, but not part
    of the speed, so every sample moves up with them."""
    with self.lock:
      self.done = max(0, self.done + amount)
      self.samples = [(at, max(0, done + amount)) for at, done in self.samples]
    self.publish()

  def pulled(self, got, total, skipped=0, extract_done=None, extract_total=None):
    """The runtime image's layers so far, which count toward the same bar.
    Skipped layers already in Podman's store advance the bar without counting as speed,
    and unpacking progress advances the bar without inflating the network rate."""
    with self.lock:
      delta_skipped = max(0, skipped - self.skipped)
      if delta_skipped:
        self.skipped = skipped
        self.samples = [(at, done + delta_skipped) for at, done in self.samples]
      self.image = (got, total)
      if extract_done is not None and extract_total is not None:
        self.extract = (extract_done, extract_total)
    self.publish()

  def _snapshot_locked(self, now):
    downloaded = self.done + self.image[0]
    done = downloaded + self.extract[0]
    total = self.total + self.image[1] + self.extract[1]
    self.samples.append((now, downloaded))
    while len(self.samples) > 2 and now - self.samples[1][0] > PROGRESS_WINDOW_SECONDS:
      self.samples.pop(0)
    first_time, first_done = self.samples[0]
    rate = (downloaded - first_done) / (now - first_time) if now - first_time > 0.2 else 0
    return done, total, rate

  def snapshot(self):
    with self.lock:
      return self._snapshot_locked(time.time())

  def publish(self, force=False):
    if not self.rid:
      return
    with self.lock:
      now = time.time()
      if not force and now - self.published < PROGRESS_PUBLISH_SECONDS:
        return
      self.published = now
      done, total, rate = self._snapshot_locked(now)
    update_installing(self.rid, phase="downloading", done_bytes=int(done), total_bytes=int(total), rate_bytes_s=int(rate))


def _valid_content_range(header_val, offset, total_size):
  if not header_val or total_size <= 0:
    return False
  match = re.fullmatch(r"bytes\s+(\d+)-(\d+)/(\d+)", header_val.strip())
  if not match:
    return False
  start, end, size = int(match.group(1)), int(match.group(2)), int(match.group(3))
  return start == offset and end == total_size - 1 and size == total_size


def _promote_part(part, record):
  target = blob_path(record)
  ensure_dir(os.path.dirname(target))
  os.chmod(part, 0o644)
  os.replace(part, target)


def download(record, progress, cancel=None, *, credit=0, reserve_restart=None):
  if cancel and cancel.is_set():
    raise _Cancelled()
  urls = weight_urls(record)
  part = partial_path(record)
  ensure_dir(os.path.dirname(part))
  counted = 0
  restart_cost = credit

  def require_restart_space():
    nonlocal restart_cost
    if reserve_restart and not reserve_restart(restart_cost):
      raise LocalError(f"Could not resume {record['path']}. Free space for a full download and try again")
    restart_cost = 0

  def reset_part():
    nonlocal counted
    require_restart_space()
    if os.path.exists(part):
      os.unlink(part)
    if counted:
      progress.resumed(-counted)
      counted = 0

  if os.path.exists(part):
    part_size = os.path.getsize(part)
    if part_size > record["size"]:
      os.unlink(part)
    elif part_size == record["size"]:
      if verify_file(part, record):
        progress.resumed(part_size)
        _promote_part(part, record)
        return
      reset_part()
    elif part_size > 0:
      progress.resumed(part_size)
      counted = part_size

  last_error = None
  for url_idx, url in enumerate(urls):
    is_last = url_idx + 1 == len(urls)
    max_attempts = 5 if is_last else 3
    source_ok = False
    for attempt in range(max_attempts):
      if cancel and cancel.is_set():
        raise _Cancelled()
      offset = os.path.getsize(part) if os.path.exists(part) else 0
      if offset == record["size"] and record["size"] > 0:
        source_ok = True
        break
      headers = _hf_headers(url, {"Range": f"bytes={offset}-"} if offset else None)
      try:
        with _SAFE_OPENER.open(urllib.request.Request(url, headers=headers), timeout=120) as response:
          if offset:
            valid_range = response.status == 206 and _valid_content_range(response.headers.get("Content-Range"), offset, record["size"])
            if reserve_restart and not is_last and not valid_range:
              break
            if response.status == 206:
              if not valid_range:
                reset_part()
                raise OSError(f"Invalid Content-Range {response.headers.get('Content-Range')!r} for offset {offset}")
              mode = "ab"
            elif response.status == 200:
              require_restart_space()
              if counted:
                progress.resumed(-counted)
                counted = 0
              mode = "wb"
            else:
              reset_part()
              raise OSError(f"Unexpected HTTP {response.status} for Range resume")
          else:
            if response.status != 200:
              raise OSError(f"Unexpected HTTP {response.status} for full download")
            mode = "wb"
          with open(part, mode) as handle:
            while chunk := response.read(2 * 2**20):
              if cancel and cancel.is_set():
                raise _Cancelled()
              if handle.tell() + len(chunk) > record["size"]:
                if not reserve_restart:
                  reset_part()
                raise OSError(f"Response exceeds the published size of {record['size']} bytes")
              restart_cost += len(chunk)
              handle.write(chunk)
              progress.add(len(chunk))
              counted += len(chunk)
        got = os.path.getsize(part) if os.path.exists(part) else 0
        if got < record["size"]:
          raise OSError(f"Short read ({got} of {record['size']} bytes)")
        source_ok = True
        break
      except _Cancelled:
        raise
      except urllib.error.HTTPError as error:
        if cancel and cancel.is_set():
          raise _Cancelled()
        last_error = error
        code = error.code
        error.close()
        if code == 416 and os.path.exists(part):
          if reserve_restart and not is_last:
            break
          reset_part()
          continue
        if not is_last and code in (403, 404, 410):
          break
        if attempt + 1 == max_attempts:
          break
      except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, http.client.HTTPException) as error:
        if cancel and cancel.is_set():
          raise _Cancelled()
        last_error = error
        if attempt + 1 == max_attempts:
          break
      delay = (2 if not is_last else 3) * (attempt + 1)
      if cancel:
        if cancel.wait(delay):
          raise _Cancelled()
      else:
        time.sleep(delay)

    if cancel and cancel.is_set():
      raise _Cancelled()
    if source_ok and os.path.exists(part):
      if verify_file(part, record):
        _promote_part(part, record)
        return
      reset_part()
      last_error = LocalError(f"{record['repo']}/{record['path']} doesn't match its published hash; discarded")
    if not is_last:
      if not reserve_restart:
        reset_part()
      host = urllib.parse.urlparse(url).hostname or url
      next_host = urllib.parse.urlparse(urls[url_idx + 1]).hostname or urls[url_idx + 1]
      say(f"  mirror {host} failed for {record['path']}, retrying via {next_host}")

  if isinstance(last_error, LocalError):
    raise last_error
  raise LocalError(f"Download of {record['repo']}/{record['path']} failed: {last_error}")


def adopt_seed(record, seed_dir):
  if not seed_dir:
    return False
  candidate = os.path.join(seed_dir, record["dest"])
  if not os.path.isfile(candidate) or os.path.getsize(candidate) != record["size"]:
    return False
  say(f"  verifying {record['dest']} from {seed_dir}")
  if not verify_file(candidate, record):
    say(f"  {candidate} doesn't match the published hash; downloading instead")
    return False
  target = blob_path(record)
  ensure_dir(os.path.dirname(target))
  try:
    os.link(candidate, target)
  except OSError:
    shutil.copyfile(candidate, target)
  os.chmod(target, 0o644)
  return True


SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
FILESET_RE = re.compile(r"^[0-9a-f]{16}$")


def validate_files(files, roles):
  """Refuse a file list that could write outside its model directory or name
  a blob by anything but its hash. A replayed manifest is user-editable."""
  errors = []
  if not isinstance(files, list) or not files:
    raise LocalError("Manifest has no files")
  dests = set()
  for index, record in enumerate(files):
    where = f"files[{index}]"
    if not isinstance(record, dict):
      raise LocalError(f"Manifest {where} is not a table")
    _safe_relpath(record.get("dest"), f"{where}.dest", errors)
    if not isinstance(record.get("size"), int) or record["size"] < 0:
      errors.append(f"{where}.size: must be a non-negative integer")
    has_hash = False
    if "sha256" in record:
      has_hash = True
      if not SHA256_RE.match(str(record["sha256"])):
        errors.append(f"{where}.sha256: must be 64 hex characters")
    if "git_oid" in record:
      has_hash = True
      if not SHA_RE.match(str(record["git_oid"])):
        errors.append(f"{where}.git_oid: must be 40 hex characters")
    if not has_hash:
      errors.append(f"{where}: needs sha256 or a 40-hex git_oid")
    dests.add(record.get("dest"))
  if len(dests) != len(files):
    errors.append("files: two records share a destination")
  for role, path in (roles or {}).items():
    if role not in ROLES:
      errors.append(f"roles.{role}: not a role")
    elif not _safe_relpath(path, f"roles.{role}", errors):
      continue
    elif path not in dests and not any(isinstance(dest, str) and dest.startswith(path + "/") for dest in dests):
      errors.append(f"roles.{role}: must name one of the files or a directory holding them")
  if errors:
    raise LocalError("Manifest is invalid:\n  " + "\n  ".join(errors))


def fileset_id(files):
  digest = hashlib.sha256()
  for record in sorted(files, key=lambda r: r["dest"]):
    digest.update(f"{record['dest']}\0{record.get('git_oid') or record.get('sha256')}\n".encode())
  return digest.hexdigest()[:16]


def fileset_dir(rid, fileset):
  """An immutable directory per exact file set."""
  return os.path.join(data_dir(), "models", rid, fileset)


def prune_filesets(rid, keep):
  """After a setup commits, drop this recipe's other file sets."""
  base = os.path.join(data_dir(), "models", rid)
  if not os.path.isdir(base) or not FILESET_RE.match(keep or ""):
    return
  manifest = load_model(rid) or {}
  # A paired recipe's rank folders go with their file set, and only the current generation's stay.
  generation = rank_generation(manifest.get("runtime"))
  current = f"{keep}.{generation}." if generation else f"{keep}."
  for name in os.listdir(base):
    if name != keep and not name.startswith(current):
      shutil.rmtree(os.path.join(base, name), ignore_errors=True)
  # The peer's copies too, once the setup that replaced them is the current one.
  setup = manifest.get("pair")
  if setup:
    q = shlex.quote
    try:
      peer_base = os.path.dirname(peer_fileset_dir(setup, rid, keep))
      pair_ssh(setup["peer"], f"cd {q(peer_base)} && for d in *; do case $d in {q(keep)}|{q(current)}*) ;; *) rm -rf -- \"$d\" ;; esac; done", check=False)
    except LocalError:
      pass


def prune_image(previous):
  """After a setup commits, drop the image it replaced, here and on the peer, unless another
  recipe is set up with it. Podman keeps one that a container still uses."""
  models = [load_model(rid) or {} for rid in known_models()]
  if previous.get("image") not in {model.get("image") for model in models}:
    subprocess.run(["podman", "rmi", previous["image"]], capture_output=True)
  setup = previous.get("pair")
  if setup and setup["image_id"] not in {(model.get("pair") or {}).get("image_id") for model in models}:
    try:
      pair_ssh(setup["peer"], f"podman rmi {shlex.quote(setup['image_id'])}", check=False, timeout=600)
    except LocalError:
      pass


def materialize(rid, files, roles, seed_dir=None, progress=None, cancel=None, after=0):
  """Fetch a run's files and link them into their own file-set directory. after is the bytes the
  setup writes once they're here, which must fit too before anything is downloaded.
  Returns the file set id the unit mounts."""
  validate_files(files, roles)
  # Destinations sharing a digest use the same blob and staging file.
  missing_by_blob = {}
  for record in files:
    target = blob_path(record)
    if os.path.isfile(target) or adopt_seed(record, seed_dir):
      missing_by_blob.pop(target, None)
    else:
      missing_by_blob.setdefault(target, record)
  missing = list(missing_by_blob.values())
  if missing and load_installing(rid) is not None:
    update_installing(rid, partials=[os.path.basename(partial_path(record)) for record in missing])
  need = sum(record["size"] for record in missing)
  if need:
    ensure_dir(data_dir())
    free = shutil.disk_usage(data_dir()).free
    reserve = 2 * 2**30 + after
    credits = {}
    if need + reserve > free:
      partials = {partial_path(record): record["size"] for record in missing}
      if len(partials) == len(missing):
        credits = {path: saved_weight_bytes(path, size) for path, size in partials.items()}
    remaining = need - sum(credits.values())
    restart_room = free - remaining - reserve
    if restart_room < 0:
      raise LocalError(f"Need {gib(remaining):.1f} GiB for downloads plus {f'{gib(after):.1f} GiB to prepare them and ' if after else ''}2 GiB reserve, {gib(free):.1f} GiB available in {data_dir()}")
    restart_lock = threading.Lock()

    def reserve_restart(size):
      # Snapshots can retain discarded blocks, so resets share only the space left over.
      nonlocal restart_room
      with restart_lock:
        if size > restart_room:
          return False
        restart_room -= size
        return True

    say(f"Downloading {len(missing)} file(s), {gib(need):.1f} GiB, from Hugging Face")
    progress = progress or Progress()
    progress.grow(need)
    sibling_failed = threading.Event()
    class _CombinedCancel:
      def is_set(self):
        return sibling_failed.is_set() or (cancel is not None and cancel.is_set())
      def wait(self, timeout):
        deadline = time.monotonic() + timeout
        while not self.is_set():
          remaining = deadline - time.monotonic()
          if remaining <= 0:
            return False
          sibling_failed.wait(min(remaining, 0.25))
        return True
    worker_cancel = _CombinedCancel() if cancel is not None else sibling_failed
    first_error = None
    cancelled_externally = False
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
      futures = [pool.submit(download, record, progress, worker_cancel,
                             credit=credits.get(partial_path(record), 0), reserve_restart=reserve_restart if credits else None)
                 for record in missing]
      for future in concurrent.futures.as_completed(futures):
        try:
          future.result()
        except _Cancelled:
          cancelled_externally = True
        except BaseException as error:
          if first_error is None:
            first_error = error
          sibling_failed.set()
    if first_error is not None:
      raise first_error
    if cancelled_externally or (cancel and cancel.is_set()):
      raise _Cancelled()
  fileset = fileset_id(files)
  target = fileset_dir(rid, fileset)
  if os.path.isdir(target):
    return fileset
  staging = target + ".partial"
  shutil.rmtree(staging, ignore_errors=True)
  ensure_dir(staging)
  # Paths are built from the resolved staging directory, so a model store
  # moved to another disk through a symlink still passes the containment check.
  root = os.path.realpath(staging)
  for record in files:
    dest = os.path.normpath(os.path.join(root, record["dest"]))
    if not dest.startswith(root + os.sep):
      raise LocalError(f"Refusing a file outside the model directory: {record['dest']}")
    ensure_dir(os.path.dirname(dest))
    if not (os.path.realpath(os.path.dirname(dest)) + os.sep).startswith(root + os.sep):
      raise LocalError(f"Refusing a file outside the model directory: {record['dest']}")
    os.link(blob_path(record), dest)
  os.replace(staging, target)
  return fileset


# ---------------------------------------------------------------- unit generation


def _systemd_escape(value):
  if CONTROL_RE.search(value):
    raise LocalError(f"Refusing a value with control characters: {value!r}")
  return value.replace("%", "%%").replace("$", "$$")


def _quote(value):
  escaped = _systemd_escape(value).replace("\\", "\\\\").replace('"', '\\"')
  return f'"{escaped}"'


def server_invocation(runtime, recipe, variant, roles, rid):
  """Returns (entrypoint, argv, env) with the key as KEY_PLACEHOLDER when it's an argument."""
  inputs = runtime["inputs"]
  values = {
    # A paired runtime may serve a folder its prepare step made (the checkpoint linked, beside
    # files the release lacks) instead of the file set itself.
    "model": runtime.get("pair", {}).get("model") or f"/models/{roles['model']}",
    "draft": f"/models/{roles['draft']}" if roles.get("draft") else None,
    "text_encoder": f"/models/{roles['text_encoder']}" if roles.get("text_encoder") else None,
    "vae": f"/models/{roles['vae']}" if roles.get("vae") else None,
    # A video model's sound, decoded beside its frames.
    "audio_vae": f"/models/{roles['audio_vae']}" if roles.get("audio_vae") else None,
    # A LoRA the model is run with, which sd-server finds in the folder holding it.
    "lora": posixpath.dirname(f"/models/{roles['lora']}") if roles.get("lora") else None,
    "ctx": str(variant["ctx"]) if variant.get("ctx") else None,
    "alias": rid,
    "key": KEY_PLACEHOLDER,
  }
  for name, value in recipe.get("sampling", {}).items():
    values[name] = f"{value:g}" if isinstance(value, float) else str(value)
  argv = list(runtime.get("command", []))
  env = {}
  skipped = []
  for name in STANDARD_INPUTS:
    value = values.get(name)
    if value is None:
      continue
    mapping = inputs.get(name)
    if mapping is None:
      if name in ("temperature", "top_p", "top_k"):
        skipped.append(name)
        continue
      if name in ("draft", "text_encoder", "vae", "audio_vae", "lora", "ctx"):
        raise LocalError(f"Runtime has no mapping for {name}")
      continue
    if "file_arg" in mapping:
      argv += [mapping["file_arg"], KEY_FILE]
    elif "arg" in mapping:
      argv += [mapping["arg"], value]
    elif "positional" in mapping:
      argv.insert(len(runtime.get("command", [])), value)
    elif name != "key":
      env[mapping["env"]] = value
  argv += recipe.get("server", {}).get("args", [])
  argv += variant.get("args", [])
  entrypoint = None
  if KEY_PLACEHOLDER in argv:
    script = f'a=(); for x in "$@"; do [[ $x == {KEY_PLACEHOLDER} ]] && x=${KEY_ENV}; a+=("$x"); done; exec "${{a[@]}}"'
    argv = ["-c", script, "omarchy-local"] + argv
    entrypoint = runtime["shell"]
  return entrypoint, argv, env, skipped


def dsp_volume(gpu):
  dsp_dir = gpu.get("dsp_dir") or ""
  if not SAFE_PATH_RE.fullmatch(dsp_dir):
    raise LocalError("No DSP firmware folder for the NPU on this machine")
  return f"Volume={dsp_dir}:/vendor/dsp:ro"


def device_lines(runtime, gpu):
  lines = []
  for device in runtime.get("run", {}).get("devices", []):
    if device == "render":
      lines.append(f"AddDevice={gpu['render_node']}")
    elif device == "kfd":
      lines.append("AddDevice=/dev/kfd")
    elif device == "cdi-nvidia":
      target = gpu.get("nvidia_uuid") or gpu.get("nvidia_index") or "all"
      lines.append(f"AddDevice=nvidia.com/gpu={target}")
    elif device == "infiniband":
      lines.append("AddDevice=/dev/infiniband")
    elif device == "fastrpc":
      lines += [f"AddDevice={FASTRPC_NODE}", f"AddDevice={DMA_HEAP_NODE}", dsp_volume(gpu)]
    elif device == "accel":
      lines.append(f"AddDevice={gpu['accel_node']}")
  return lines


# Quadlet otherwise orders every unit after the system's network-online.target
# through podman-user-wait-network-online.service. These units have no outside
# network to wait for, and where that target never arrives every start would
# sit out the 90s timeout first.
QUADLET_SECTION = ["[Quadlet]", "DefaultDependencies=false"]


def render_network():
  return "\n".join(QUADLET_SECTION + ["", "[Network]", f"NetworkName={NETWORK_NAME}", "Internal=true"]) + "\n"


def render_container(rid, recipe, runtime, variant, roles, gpu, fileset):
  for value in (rid, recipe.get("name", "")):
    if CONTROL_RE.search(value):
      raise LocalError("Refusing a recipe name with control characters")
  if not ID_RE.match(rid) or not IMAGE_RE.match(runtime["image"]) or not isinstance(fileset, str) or not FILESET_RE.fullmatch(fileset):
    raise LocalError("Refusing an invalid recipe id, image reference or file set")
  entrypoint, argv, env, _ = server_invocation(runtime, recipe, variant, roles, rid)
  run = runtime.get("run", {})
  key_mapping = runtime["inputs"]["key"]
  pair = runtime.get("pair")
  port = port_for(rid)
  model_base = os.path.join("%h", os.path.relpath(os.path.join(data_dir(), "models", rid), home()))
  lines = [
    "# Generated by omarchy-models use; changes are overwritten.",
    "[Unit]",
    f"Description=Omarchy local model {rid}",
    # Stop with the graphical session without ordering ahead of it, so container
    # teardown runs in parallel with compositor shutdown.
    "PartOf=graphical-session.target",
    "StartLimitIntervalSec=10m",
    "StartLimitBurst=3",
    "",
    *QUADLET_SECTION,
    "",
    "[Container]",
    f"ContainerName={unit_base(rid)}",
    f"Image={runtime['image']}",
    "Pull=never",
    f"Label=org.omarchy.agent-local.recipe={rid}",
  ]
  if pair:
    # Rank 0 shares the host's network to reach rank 1 over the cable; its API listens on
    # loopback only, on the model's own port.
    lines += [
      "Network=host",
      f"Volume={model_base}/{fileset}:/models:ro",
      "Volume=" + rank_mount(runtime, f"{model_base}/{rank_folder(fileset, 0, runtime)}"),
      f"EnvironmentFile=%h/.local/state/omarchy/agent-local/pair/{rid}.env",
      "Ulimit=stack=67108864:67108864",
      "Tmpfs=/tmp",
    ]
    if runtime["pair"].get("secret"):
      lines.append(f"Secret={pair_secret_name(rid)},type=mount,target={PAIR_SECRET_FILE},mode=0400")
    entrypoint, argv, env, _ = head_argv(runtime, recipe, variant, roles, rid)
  else:
    lines += [
      f"Network={NETWORK_UNIT}",
      f"PublishPort=127.0.0.1:{port}:{runtime['port']}",
      f"Volume={model_base}/{fileset}:/models:ro",
    ]
    if runtime.get("prepare"):
      lines.append(f"Volume={model_base}/{rank_folder(fileset, 0, runtime)}:/prepared:ro")
  if "file_arg" in key_mapping:
    lines.append(f"Secret={SECRET},type=mount,target={KEY_FILE},mode=0600")
  else:
    lines.append(f"Secret={SECRET},type=env,target={KEY_ENV}")
    if "env" in key_mapping:
      lines.append(f"Secret={SECRET},type=env,target={key_mapping['env']}")
  lines += device_lines(runtime, gpu)
  if run.get("group_add") == "keep-groups":
    lines.append("GroupAdd=keep-groups")
  if run.get("memlock") == "unlimited":
    lines.append("Ulimit=memlock=-1:-1")
  if run.get("shm_size_gib"):
    lines.append(f"ShmSize={int(run['shm_size_gib'] * 1024)}m")
  # A paired unit mounts its own.
  if run.get("tmpfs") == "/tmp" and not pair:
    lines.append("Tmpfs=/tmp")
  for name, value in sorted(env.items()):
    lines.append(f"Environment={_quote(f'{name}={value}')}")
  lines += ["ReadOnly=true", "DropCapability=all", "NoNewPrivileges=true"]
  if entrypoint:
    lines.append(f"Entrypoint={_systemd_escape(entrypoint)}")
  if argv:
    lines.append("Exec=" + " ".join(_quote(arg) for arg in argv))
  probe = [part.replace("@PORT@", str(port)) for part in runtime["health"]["probe"]]
  for part in probe:
    _systemd_escape(part)
  probe_json = _systemd_escape(json.dumps(probe))
  start_minutes = 20 if pair else 12
  probe_seconds = 2
  lines += [
    # While loading, probe every 2s so the unit goes active as soon as the model
    # is ready; once it passes, the regular check takes over every 30s.
    "HealthStartupCmd=" + probe_json,
    f"HealthStartupInterval={probe_seconds}s",
    # Even a probe refused immediately must give a pair the full 20 minutes to write its weights.
    f"HealthStartupRetries={start_minutes * 60 // probe_seconds if pair else 300}",
    "HealthStartupSuccess=1",
    "HealthCmd=" + probe_json,
    "HealthInterval=30s",
    "HealthTimeout=5s",
    "HealthRetries=3",
    "HealthStartPeriod=10m",
    "HealthOnFailure=kill",
    "Notify=healthy",
    "",
    "[Service]",
    f"TimeoutStartSec={start_minutes}m",
    f"TimeoutStopSec={STOP_TIMEOUT_SECONDS}s",
    "Restart=on-failure",
    "RestartSec=10s",
  ]
  if run.get("memlock") not in (None, "unlimited"):
    # The container inherits it. Declared on the container, it would also apply to each health check,
    # which systemd runs with the usual 8 MiB, and which then couldn't enter the container.
    lines.append(f"LimitMEMLOCK={NPU_MEMLOCK_GIB}G")
  # The hooks run this engine by its own path: the systemd user manager's PATH needn't hold
  # Omarchy's bin, and the engine that wrote the unit is the one that knows it.
  engine = _quote(ENGINE)
  if pair:
    # Rank 1 starts on the peer first and stops with this unit, however it ends; the start also
    # writes this unit's environment file, the link as it is now.
    lines += [
      f"ExecStartPre={engine} link-worker start {rid}",
      f"ExecStopPost=-{engine} link-worker stop {rid}",
    ]
  lines += [
    # The local models panel watches status.json; every start, stop and crash rewrites it.
    # Each hook says how the transition ended: systemd still reports it as
    # activating or deactivating while its Post commands run.
    f"ExecStartPost=-{engine} status --write --started {rid}",
    f"ExecStopPost=-{engine} status --write --stopped {rid}",
  ]
  return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- systemd and podman


def systemctl(*args, check=False, timeout=None):
  return subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True, check=check, timeout=timeout)


# ---------------------------------------------------------------- one unit per model
#
# Every recipe runs as its own Quadlet unit on its own loopback port, so several
# models can run side by side when memory allows. Names never collide with the
# shared network unit (omarchy-agent-local.network becomes
# omarchy-agent-local-network.service), whatever a recipe is called.


def unit_base(rid):
  return f"{UNIT_PREFIX}{rid}"


def unit_name(rid):
  return f"{unit_base(rid)}.service"


def quadlet_path(rid):
  return os.path.join(quadlet_dir(), f"{unit_base(rid)}.container")


def ports_path():
  return os.path.join(state_dir(), "ports.json")


def load_ports():
  try:
    with open(ports_path()) as handle:
      ports = json.load(handle)
    return {rid: int(port) for rid, port in ports.items() if ID_RE.match(rid)}
  except (OSError, ValueError, AttributeError):
    return {}


def port_for(rid):
  """A stable loopback port per recipe, so a model's endpoint never moves."""
  ports = load_ports()
  if rid not in ports:
    # Nor one an added model's server has, which would leave the recipe unable to start.
    taken = set(ports.values()) | {record["port"] for record in external_models().values()}
    port = BASE_PORT
    while port in taken:
      port += 1
    ports[rid] = port
    write_atomic(ports_path(), json.dumps(ports, indent=2, sort_keys=True) + "\n")
  return ports[rid]


def endpoint(rid):
  return f"http://127.0.0.1:{port_for(rid)}/v1"


def unit_props(rid, *names):
  result = systemctl("show", unit_name(rid), "--timestamp=unix", *(f"--property={name}" for name in names))
  props = {}
  for line in result.stdout.splitlines():
    key, _, value = line.partition("=")
    props[key] = value
  return props


def unit_active(rid):
  return unit_props(rid, "ActiveState").get("ActiveState") in ("active", "activating", "reloading")


def stop_unit(rid):
  """Stop a model's unit, as promptly mid-load as once it's up. systemd runs ExecStop only for a
  unit that went active: one still loading just has conmon sent SIGTERM, which it doesn't pass on,
  so the stop sat out the 90s timeout and then killed. The stop is queued first, so the container
  ending isn't taken for a crash to restart, then the container is removed as ExecStop would, at
  once: a server mid-load doesn't heed SIGTERM, and a half-loaded model has nothing to save. The
  marker tells the stop hook and the start this was asked for, not a crash or a failed start, and
  systemd's own failed state is cleared for the same reason: a server slower to exit than the stop
  timeout is killed, and the unit would otherwise read as stopped unexpectedly."""
  stop_path = stop_requested_path(rid)
  write_atomic(stop_path, "")
  now = time.time()
  os.utime(stop_path, (now, now))
  if unit_props(rid, "ActiveState").get("ActiveState") != "activating":
    result = systemctl("stop", unit_name(rid))
    systemctl("reset-failed", unit_name(rid))
    return result
  systemctl("stop", "--no-block", unit_name(rid))
  # Killed while it holds a Qualcomm NPU, a server can leave it unusable until a reboot.
  devices = (load_model(rid) or {}).get("runtime", {}).get("run", {}).get("devices", [])
  grace = "10" if "fastrpc" in devices else "0"
  subprocess.run(["podman", "rm", "-v", "-f", "-i", "-t", grace, unit_base(rid)], capture_output=True)
  result = systemctl("stop", unit_name(rid))
  systemctl("reset-failed", unit_name(rid))
  return result


def stop_requested_path(rid):
  return os.path.join(state_dir(), "stopping", rid)


def stop_requested(rid, since_ms):
  """Whether a stop was asked for since since_ms, the start it would have cut short."""
  path = stop_requested_path(rid)
  return bool(since_ms) and os.path.exists(path) and os.path.getmtime(path) * 1000 >= since_ms


SERVER_ERROR_RE = re.compile(r"^(error|tensorfold|fatal):\s*(.+)", re.IGNORECASE)


def failure_reason(rid, result):
  """Why a model stopped unexpectedly, for the panel's line: a reason this start already recorded
  (the start hook's, say), else the server's own last error line from this start, not an
  earlier one's, else systemd's result."""
  started = _unix_ms(unit_props(rid, "InactiveExitTimestamp").get("InactiveExitTimestamp"))
  if started:
    path = error_path(rid)
    if os.path.exists(path) and os.path.getmtime(path) * 1000 >= started:
      return _read(path)
    for line in reversed(journal_tail(rid, 60, started).splitlines()):
      match = SERVER_ERROR_RE.match(line.strip())
      if match:
        return match.group(2).strip()[:160]
  # systemd's result ("exit-code", "signal") says nothing to the person reading the panel: the
  # logs the line links to say what happened.
  return "Stopped unexpectedly"


def journal_tail(rid, lines=15, since_ms=None):
  since = ["--since", f"@{since_ms // 1000}"] if since_ms else []
  result = subprocess.run(["journalctl", "--user", "-u", unit_name(rid), *since, "-n", str(lines), "-o", "cat", "--no-pager"], capture_output=True, text=True)
  return result.stdout.strip()


def host_key():
  """This machine's key, made on first use."""
  path = key_path()
  ensure_dir(state_dir())
  # Two first uses at once must agree on it.
  with open(os.path.join(state_dir(), "key.lock"), "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    if not os.path.isfile(path):
      ensure_dir(config_dir(), 0o700)
      import secrets
      write_atomic(path, secrets.token_urlsafe(32), mode=0o600)
    os.chmod(path, 0o600)
    with open(path) as handle:
      return handle.read().strip()


def ensure_key():
  key = host_key()
  # The secret is the bare key: a trailing newline from the file would reach the
  # server through --api-key or its key variable and never match a Bearer header.
  result = subprocess.run(["podman", "secret", "create", "--replace", SECRET, "-"], input=key, capture_output=True, text=True)
  if result.returncode != 0:
    raise LocalError(f"Can't store the API key as a Podman secret: {result.stderr.strip()}")
  return key


# Podman's per-layer bars, as it draws them on a terminal: "Copying blob
# <id> [===>---] 1.2GiB / 3.4GiB | 80 MiB/s", then "Copying blob <id> done".
PULL_BAR_RE = re.compile(r"Copying blob (\w+) .*?([\d.]+)\s*([KMG]?i?B|b) / ([\d.]+)\s*([KMG]?i?B|b)")
PULL_DONE_RE = re.compile(r"Copying blob (\w+) (done|skipped)")
PULL_UNITS = {"b": 1, "B": 1, "KiB": 2**10, "MiB": 2**20, "GiB": 2**30, "KB": 1e3, "MB": 1e6, "GB": 1e9}
OVERLAY_LAYER_RE = re.compile(r"^[0-9a-f]{64}$")


def expected_image_layers(image):
  """Compressed layer sizes of a pinned image not yet in Podman's store, keyed by
  the 12-hex prefix Podman prints on its pull bars. Empty when already present or
  when the registry can't be reached."""
  try:
    if subprocess.run(["podman", "image", "exists", image]).returncode == 0:
      return {}
    layers = image_layers(image)
  except (LocalError, OSError):
    return {}
  return {digest.rpartition(":")[2][:12]: size for digest, size in layers.items() if size > 0}


def _podman_overlay_dir():
  try:
    result = subprocess.run(["podman", "info", "--format", "{{.Store.GraphRoot}}"], capture_output=True, text=True, timeout=5)
    root = result.stdout.strip() if result.returncode == 0 else ""
  except (OSError, subprocess.SubprocessError):
    root = ""
  if not root:
    base = os.environ.get("XDG_DATA_HOME") or os.path.join(home(), ".local", "share")
    root = os.path.join(base, "containers", "storage")
  return os.path.join(root, "overlay")


def _overlay_layer_ids(overlay_dir):
  try:
    return {name for name in os.listdir(overlay_dir) if OVERLAY_LAYER_RE.match(name)}
  except OSError:
    return set()


def _proc_write_bytes(pid):
  # wchar counts write() syscalls immediately without Linux page-cache writeback lag.
  try:
    with open(f"/proc/{pid}/io") as handle:
      for line in handle:
        if line.startswith("wchar:"):
          return int(line.split(":", 1)[1].strip())
  except (OSError, ValueError):
    pass
  return 0


def _track_dir_bytes(path, seen):
  """High-water sum of files written under a pull's temp dir, so exact byte
  progress stays monotonic even if Podman removes blobs as layers commit."""
  for root, _, names in os.walk(path):
    for name in names:
      filepath = os.path.join(root, name)
      try:
        size = os.path.getsize(filepath)
      except OSError:
        continue
      if size > seen.get(filepath, 0):
        seen[filepath] = size
  return sum(seen.values())


def _extract_fraction(extracted_layers, layers_to_extract, unpacked_bytes, compressed_bytes):
  """How far through unpacking Podman's layers are (0..0.98 while running): blends
  committed overlay layers with uncompressed disk writes so multi-GB layers keep moving."""
  if layers_to_extract <= 0 or compressed_bytes <= 0:
    return 1.0
  layer_frac = min(1.0, max(0, extracted_layers) / layers_to_extract)
  est_unpacked = max(1.0, compressed_bytes * IMAGE_UNPACK_RATIO)
  raw_write = max(0, unpacked_bytes) / est_unpacked
  write_frac = raw_write if raw_write <= 0.85 else 0.85 + 0.13 * (1 - math.exp(-(raw_write - 0.85) / 0.5))
  return min(0.98, 0.5 * layer_frac + 0.5 * write_frac)


IMAGE_MIRROR_NAMESPACE = "omacom/omarchy-local-ai"
IMAGE_MIRROR_PREFIX = f"ghcr.io/{IMAGE_MIRROR_NAMESPACE}/"
GLOBAL_IMAGE_MIRRORS = ("registry.omarchy.org",)
CN_IMAGE_MIRRORS = ("ai.omarchy.cn", "registry.omarchy.org")
ALLOWED_MANIFEST_TYPES = frozenset((
  "application/vnd.oci.image.index.v1+json",
  "application/vnd.docker.distribution.manifest.list.v2+json",
  "application/vnd.oci.image.manifest.v1+json",
  "application/vnd.docker.distribution.manifest.v2+json",
))


def machine_region():
  path = os.environ.get("OMARCHY_REGION_FILE") or "/etc/omarchy/region"
  return _read(path).strip() or "global"


def image_mirrors(image):
  if not image.startswith(IMAGE_MIRROR_PREFIX):
    return ()
  return CN_IMAGE_MIRRORS if machine_region() == "cn" else GLOBAL_IMAGE_MIRRORS


def render_registries_override(mirrors):
  lines = [
    "[[registry]]",
    f'prefix = "ghcr.io/{IMAGE_MIRROR_NAMESPACE}"',
    f'location = "ghcr.io/{IMAGE_MIRROR_NAMESPACE}"',
  ]
  for host in mirrors:
    lines += [
      "[[registry.mirror]]",
      f'location = "{host}/{IMAGE_MIRROR_NAMESPACE}"',
      'pull-from-mirror = "digest-only"',
    ]
  return "\n".join(lines) + "\n"

def _pull_image_attempt(image, env, pull_tmp, layers, expected_layers, overlay_dir, existing_overlay, progress, started, cancel):
  master, slave = pty.openpty()
  rows = max(200, len(layers) + 20)
  fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", rows, 400, 0, 0))
  process = subprocess.Popen(["podman", "pull", image], stdin=subprocess.DEVNULL, stdout=slave, stderr=slave, env=env)
  os.close(slave)
  done_blobs = set()
  skipped_blobs = set()
  skipped_bytes = 0.0
  seen_tmp = {}
  best_blob_got = 0.0
  best_extract_frac = 0.0
  shown = started
  pending = ""
  lines = []
  eof = False
  try:
    while not eof:
      if cancel and cancel.is_set():
        break
      ready, _, _ = select.select([master], [], [], 0.25)
      if ready:
        try:
          chunk = os.read(master, 65536)
        except OSError:
          chunk = b""
        if not chunk:
          eof = True
        else:
          pending += re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "\n", chunk.decode("utf-8", "replace"))
          *complete, pending = re.split(r"[\r\n]", pending)
          for line in (line.strip() for line in complete):
            if not line:
              continue
            bar = PULL_BAR_RE.search(line)
            done = PULL_DONE_RE.search(line)
            if bar:
              lid = bar.group(1)
              got = float(bar.group(2)) * PULL_UNITS.get(bar.group(3), 1)
              tot = float(expected_layers[lid]) if lid in expected_layers else float(bar.group(4)) * PULL_UNITS.get(bar.group(5), 1)
              prev_got = layers[lid][0] if lid in layers else 0.0
              layers[lid] = (max(prev_got, min(got, tot)), tot)
            elif done:
              lid, status = done.group(1), done.group(2)
              done_blobs.add(lid)
              if status == "skipped":
                skipped_blobs.add(lid)
              if lid in layers:
                total = layers[lid][1]
                layers[lid] = (total, total)
            elif "Copying blob" not in line:
              lines.append(line)
      now = time.time()
      pty_total = sum(value[1] for value in layers.values())
      pty_got = sum(value[0] for value in layers.values())
      skipped_bytes = sum(layers[lid][1] for lid in skipped_blobs if lid in layers)
      tmp_bytes = _track_dir_bytes(pull_tmp, seen_tmp)
      blob_got = min(pty_total, max(pty_got, skipped_bytes + tmp_bytes)) if pty_total > 0 else float(tmp_bytes)
      best_blob_got = max(best_blob_got, blob_got)
      extract_total = int(pty_total * IMAGE_EXTRACT_WEIGHT)
      layers_to_extract = max(0, len(layers) - len(skipped_blobs))
      compressed_to_extract = max(0.0, pty_total - skipped_bytes)
      extracted_layers = len(_overlay_layer_ids(overlay_dir) - existing_overlay)
      unpacked_bytes = max(0, _proc_write_bytes(process.pid) - tmp_bytes)
      if pty_total > 0:
        if layers_to_extract > 0 and compressed_to_extract > 0:
          extract_frac = max(best_extract_frac, _extract_fraction(extracted_layers, layers_to_extract, unpacked_bytes, compressed_to_extract))
        else:
          extract_frac = 1.0
        best_extract_frac = extract_frac
        extract_got = int(extract_total * extract_frac)
        if progress:
          progress.pulled(best_blob_got, pty_total, skipped=skipped_bytes, extract_done=extract_got, extract_total=extract_total)
        if now - shown >= 5:
          shown = now
          if best_blob_got < pty_total * 0.995:
            say(f"  image {gib(best_blob_got):6.1f} / {gib(pty_total):.1f} GiB  {best_blob_got / max(now - started, 0.001) / 2**20:6.0f} MiB/s")
          else:
            say(f"  image unpacking {min(extracted_layers, layers_to_extract)}/{layers_to_extract} layers ({int(extract_frac * 100)}%)")
  finally:
    os.close(master)
    if cancel and cancel.is_set() and process.poll() is None:
      process.terminate()
      try:
        process.wait(timeout=5)
      except subprocess.TimeoutExpired:
        process.kill()
    rc = process.wait()
  return rc, skipped_bytes, lines


def ensure_image(image, progress=None, expected_layers=None, rid=None, cancel=None):
  if cancel and cancel.is_set():
    raise _Cancelled()
  if subprocess.run(["podman", "image", "exists", image]).returncode == 0:
    if progress:
      progress.pulled(0, 0, extract_done=0, extract_total=0)
    return
  say(f"Pulling the runtime image {image.split('@')[0]}")
  if expected_layers is None:
    expected_layers = expected_image_layers(image)
  # Podman only draws byte progress on a terminal, one redrawn bar per layer,
  # which scrolls into a wall of lines in a narrow window. It draws to a
  # pseudo-terminal here instead, and its bars become the one progress line
  # downloads use. Run from a systemd unit's environment, Podman would also
  # cap the pull at five minutes, too short for a large image. Giving Podman a
  # private TMPDIR lets us read exact blob bytes as they land (Podman rounds
  # GiB bars to 0.1 GiB), and tracking overlay commits + disk writes keeps the
  # bar moving while layers unpack after the network download finishes.
  base_env = {key: value for key, value in os.environ.items() if key not in ("NOTIFY_SOCKET", "INVOCATION_ID", "JOURNAL_STREAM", "SYSTEMD_EXEC_PID")}
  overlay_dir = _podman_overlay_dir()
  staging = ensure_dir(os.path.join(data_dir(), "staging"))
  mirrors = image_mirrors(image)
  # Podman falls back to the next mirror only when the manifest is missing. If a
  # mirror serves the manifest and then fails on a blob, Podman exits 125 without
  # trying the next mirror, so step down the chain explicitly.
  attempts = [mirrors[i:] for i in range(len(mirrors) + 1)]
  started = time.time()
  rc = 1
  skipped_bytes = 0.0
  lines = []
  for idx, attempt_mirrors in enumerate(attempts):
    existing_overlay = _overlay_layer_ids(overlay_dir)
    layers = {lid: (0.0, float(size)) for lid, size in expected_layers.items()}
    env = dict(base_env)
    with tempfile.TemporaryDirectory(prefix="podman-pull-", dir=staging) as pull_tmp:
      blob_tmp = ensure_dir(os.path.join(pull_tmp, "tmp"))
      env["TMPDIR"] = blob_tmp
      if attempt_mirrors:
        override_path = os.path.join(pull_tmp, "registries.conf")
        with open(override_path, "w", encoding="utf-8") as handle:
          handle.write(render_registries_override(attempt_mirrors))
        env["CONTAINERS_REGISTRIES_CONF_OVERRIDE"] = override_path
      elif mirrors:
        env.pop("CONTAINERS_REGISTRIES_CONF_OVERRIDE", None)
      if rid:
        update_installing(rid, pull_tmp=os.path.basename(pull_tmp))
      try:
        rc, skipped_bytes, lines = _pull_image_attempt(
          image, env, blob_tmp, layers, expected_layers, overlay_dir, existing_overlay, progress, started, cancel,
        )
      finally:
        if rid:
          update_installing(rid, pull_tmp="")
    if cancel and cancel.is_set():
      raise _Cancelled()
    if rc == 0:
      break
    if idx + 1 < len(attempts):
      next_src = attempts[idx + 1][0] if attempts[idx + 1] else "ghcr.io"
      say(f"  mirror {attempt_mirrors[0]} failed, retrying via {next_src}")
  if rc != 0:
    raise LocalError(f"Can't pull {image}" + ("\n" + "\n".join(lines[-5:]) if lines else ""))
  total = sum(value[1] for value in layers.values())
  if progress and total > 0:
    extract_total = int(total * IMAGE_EXTRACT_WEIGHT)
    progress.pulled(total, total, skipped=skipped_bytes, extract_done=extract_total, extract_total=extract_total)
    progress.publish(force=True)
  say(f"  image {gib(total):6.1f} / {gib(total):.1f} GiB  in {time.time() - started:.0f}s")


def preflight(runtime, gpu):
  user = os.environ.get("USER") or home().rsplit("/", 1)[-1]
  for path in ("/etc/subuid", "/etc/subgid"):
    if not any(line.split(":", 1)[0] == user for line in _read(path).splitlines()):
      raise LocalError(f"{path} has no range for {user}; rootless Podman needs one (sudo usermod --add-subuids 100000-165535 --add-subgids 100000-165535 {user})")
  if gpu.get("issue"):
    raise LocalError(gpu["issue"])
  if "fastrpc" in runtime.get("run", {}).get("devices", []):
    dsp_dir = gpu.get("dsp_dir") or ""
    if not os.path.isdir(dsp_dir):
      raise LocalError(f"The NPU's DSP firmware folder {dsp_dir} is gone. Reinstall the machine's firmware package.")
  for line in device_lines(runtime, gpu):
    device = line.removeprefix("AddDevice=")
    if device == "/dev/infiniband":
      continue
    # FastRPC opens both nodes read-only.
    mode = os.R_OK if device in (FASTRPC_NODE, DMA_HEAP_NODE) else os.R_OK | os.W_OK
    if device.startswith("/dev/") and not os.access(device, mode):
      raise LocalError(f"{device} isn't accessible to {user}; add the user to its group (ls -l {device}) and log in again")
  if runtime.get("pair"):
    if not os.path.isdir("/dev/infiniband"):
      raise LocalError("/dev/infiniband is missing: the RDMA devices of the ConnectX-7 ports are needed (rdma-core)")
    if not shutil.which("rsync"):
      raise LocalError("rsync is needed to copy the model files to the paired machine: omarchy models link setup")


# Whether this user's services may lock unlimited memory: the manager's default for its units and
# its own limit, which caps theirs.
MEMLOCK_CHECK = r'''[[ "$(systemctl --user show -p DefaultLimitMEMLOCK --value)" == infinity ]] && grep -q '^Max locked memory *unlimited' "/proc/$(pgrep -u "$(id -u)" -x systemd | head -1)/limits"'''


def pair_limits(peer):
  """RDMA registers the ranks' buffers as locked memory. A rootless container can't raise its
  limit past its user's, and systemd's user manager takes that from PAM at login, so a limit
  `link setup` just lifted applies after the next login. Checked at admission: a setup is
  prepared and kept even while it can't start yet."""
  fix = "run: omarchy models link setup"
  if subprocess.run(["bash", "-c", MEMLOCK_CHECK], capture_output=True).returncode != 0:
    raise LocalError(f"Locked memory is limited for services here, which RDMA between the two machines needs unlimited; {fix}", short="Locked memory limited: run link setup")
  if pair_ssh(peer, MEMLOCK_CHECK, check=False).returncode != 0:
    raise LocalError(f"Locked memory is limited for services on the peer {peer}, which RDMA between the two machines needs unlimited; {fix}", short="Locked memory limited on the peer: run link setup")


# No answer we read is near this; a peer's listing that is gets cut off, fails to parse and
# leaves that peer unreachable instead of filling this machine's memory.
HTTP_MAX_BYTES = 1 << 20


def http_status(url, key=None, timeout=10, data=None):
  request = urllib.request.Request(url, data=data, headers={"User-Agent": "omarchy-agent-local"})
  if key:
    # Never sent on to wherever a redirect points.
    request.add_unredirected_header("Authorization", f"Bearer {key}")
  try:
    with urllib.request.urlopen(request, timeout=timeout) as response:
      return response.status, response.read(HTTP_MAX_BYTES)
  except urllib.error.HTTPError as error:
    return error.code, b""
  except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
    return 0, str(error).encode()


# stable-diffusion.cpp's sd-server lists itself as sd-cpp-local, never the recipe, so it is
# checked by the state of the model it loaded instead. acestep.cpp's ace-server, sa3-server and
# voice-server are checked by the models they discovered under /models.
PROPS_PARTS = {
  "acestep": ("lm", "embedding", "dit", "vae"),
  "sa3": ("dit", "decoder", "text_encoder", "tokenizer"),
  "voice": ("stt", "tts", "vad", "turn"),
  "voice-recognition": ("stt", "vad", "turn"),
  "upscale": ("upscaler",),
}
STATUS_PATHS = {"sdcpp": "/sdcpp/v1/models/status", **dict.fromkeys(PROPS_PARTS, "/props")}


def post_start_checks(rid, key, runtime=None):
  """The server just started must refuse a request without the key, accept the key and serve
  this recipe: by its OpenAI model list naming the recipe id, for sd-server by reporting
  a ready model or accepting the startup model for on-demand loading, or for ace-server /
  sa3-server / voice-server by its finding every model its kind requires."""
  api = (runtime or {}).get("api", "openai")
  sdcpp = api == "sdcpp"
  base = f"http://127.0.0.1:{port_for(rid)}{STATUS_PATHS[api]}" if api in STATUS_PATHS else f"{endpoint(rid)}/models"
  status, _ = http_status(base)
  if status not in (401, 403):
    raise LocalError(f"The server answered {status or 'nothing'} without the key; refusing a model that doesn't enforce its key")
  status, body = http_status(base, key)
  if status != 200:
    raise LocalError(f"The server answered {status or 'nothing'} with the key")
  if sdcpp:
    try:
      model_status = json.loads(body)
      state = model_status.get("state")
      configured = state == "configured" and model_status.get("origin") == "command_line"
    except (ValueError, AttributeError):
      state, configured = None, False
    if state != "ready" and not configured:
      raise LocalError(f"Port {port_for(rid)} reports its image model {state or 'in an unknown state'}, not ready")
    return
  if api in PROPS_PARTS:
    try:
      parsed = json.loads(body)
      found = parsed.get("models") if isinstance(parsed, dict) else None
    except ValueError:
      found = None
    if not isinstance(found, dict):
      found = {}
    missing = [part for part in PROPS_PARTS[api] if not found.get(part)]
    if missing:
      if api in ("voice", "voice-recognition"):
        raise LocalError(f"Port {port_for(rid)} found no {', '.join(missing)} model for voice")
      if api == "upscale":
        raise LocalError(f"Port {port_for(rid)} found no {', '.join(missing)} model for upscaling")
      raise LocalError(f"Port {port_for(rid)} found no {', '.join(missing)} model to make music with")
    if api == "voice-recognition":
      if found.get("tts") or parsed.get("tts_languages") != []:
        raise LocalError(f"Port {port_for(rid)} exposed speech for a recognition-only recipe")
      status, _ = http_status(f"{endpoint(rid)}/audio/speech", key, data=b'{"input":"Hello."}')
      if status not in (404, 503):
        raise LocalError(f"Port {port_for(rid)} did not reject speech for a recognition-only recipe")
    return
  try:
    ids = [entry.get("id") for entry in json.loads(body).get("data", [])]
  except ValueError:
    ids = []
  if rid not in ids:
    raise LocalError(f"Port {port_for(rid)} is serving {', '.join(map(str, ids)) or 'an unknown model'}, not {rid}")


def warmup_vocabulary(rid, fileset):
  """The model's own vocabulary, from the tokenizer.json in its file set, as text pieces. Only the
  file set: a rank folder's links into /models resolve inside the container, not here."""
  base = os.path.join(data_dir(), "models", rid, fileset)
  for directory, _, names in sorted(os.walk(base)):
    if "tokenizer.json" not in names or directory.count(os.sep) - base.count(os.sep) > 2:
      continue
    try:
      with open(os.path.join(directory, "tokenizer.json"), encoding="utf-8") as handle:
        vocab = json.load(handle)["model"]["vocab"]
    except (OSError, ValueError, KeyError, TypeError):
      continue
    return [piece.replace("\u0120", " ").replace("\u010a", "\n") for piece in vocab
            if not piece.startswith("<") and "\ufffd" not in piece]
  return []


def warming_path(rid):
  return os.path.join(state_dir(), "warming", rid)


def warming(rid):
  """Whether a warm-up holds the model back from running: its marker names a live process."""
  pid = _read(warming_path(rid))
  if not pid.isdigit():
    return False
  try:
    os.kill(int(pid), 0)
  except ProcessLookupError:
    return False
  except PermissionError:
    pass
  return True


def warm_up(rid, fileset, key, runtime, publish=None):
  """Some servers run their first prompts slowly while they settle in, by what the prompts route
  through: DeepSeek's pair ran a quarter of its speed until it had met most of its experts. A
  runtime naming warmup gets that many prompts of its own vocabulary drawn at random (pieces, which
  tokenize to about four tokens each), each with a fresh start so nothing is cached, before the
  model is reported running. A failed or impossible warm-up only says so: the model itself is up."""
  warmup = runtime.get("warmup")
  if not warmup:
    return
  pieces = warmup_vocabulary(rid, fileset)
  if not pieces:
    say("No tokenizer.json in the model's files to warm it up with")
    return
  say("Warming up")
  started = time.time()
  # Its unit is already active: the marker keeps status showing it loading until this is done.
  ensure_dir(os.path.dirname(warming_path(rid)))
  write_atomic(warming_path(rid), f"{os.getpid()}\n")
  if publish:
    publish()
  try:
    send_warmup(rid, key, warmup, pieces)
  finally:
    with contextlib.suppress(FileNotFoundError):
      os.unlink(warming_path(rid))
  say(f"Warmed up in {time.time() - started:.0f}s")


def send_warmup(rid, key, warmup, pieces):
  for n in range(warmup["prompts"]):
    rng = random.Random(f"{rid}-{n}-{time.time()}")
    text = f"Warm-up {n} {rng.random()}.\n" + "".join(rng.choice(pieces) for _ in range(warmup["pieces"]))
    body = json.dumps({"model": rid, "messages": [{"role": "user", "content": text}], "max_tokens": 1,
                       "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}).encode()
    request = urllib.request.Request(f"{endpoint(rid)}/chat/completions", data=body, headers={
      "Content-Type": "application/json", "Authorization": f"Bearer {key}", "User-Agent": "omarchy-agent-local"})
    try:
      with urllib.request.urlopen(request, timeout=600) as response:
        response.read(HTTP_MAX_BYTES)
    except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
      say(f"  warm-up stopped after {n} prompts: {error}")
      return


def _amd_vram_used_bytes(gpu):
  return int(_read(os.path.join(gpu["sysfs"], "mem_info_vram_used"), "0") or 0)


def _amd_gtt_used_bytes(gpu):
  return int(_read(os.path.join(gpu["sysfs"], "mem_info_gtt_used"), "0") or 0)


def _uma_vram_free_gib(gpu, vram_used=None):
  """Free BIOS-carved UMA VRAM on a unified AMD APU, in GiB (0 for all other GPUs)."""
  uma = _uma_vram_gib(gpu)
  if not uma or not gpu.get("sysfs"):
    return 0.0
  total = int(_read(os.path.join(gpu["sysfs"], "mem_info_vram_total"), "0") or 0)
  used = _amd_vram_used_bytes(gpu) if vram_used is None else vram_used
  return max(0.0, gib(total - used) if total > 0 else uma - gib(used))


def _host_ram_need_gib(variant, uma_free_gib):
  """Linux host RAM needed to start `variant`, given `uma_free_gib` of free BIOS UMA VRAM.
  At most min(peak_gpu_gib, uma_free_gib) can land in UMA VRAM; host-only allocations plus
  any GPU spillover into GTT must come from Linux host RAM."""
  gpu_in_uma = min(max(0.0, variant["peak_gpu_gib"]), max(0.0, uma_free_gib))
  return max(0.0, start_needs_gib(variant) - gpu_in_uma)


def _has_headroom(variant, available, gpu_free, uma_free=0.0):
  if available < start_needs_gib(variant):
    return False
  if uma_free > 0 and available - uma_free < _host_ram_need_gib(variant, uma_free):
    return False
  return variant["peak_gpu_gib"] <= 0 or gpu_free >= variant["peak_gpu_gib"]


def free_memory(gpu):
  mem = meminfo()
  # Pages a GPU driver has freed wait in its pool (GPUReclaim), which MemAvailable leaves out:
  # the kernel gives them back under pressure, and the next model loads into them.
  available = gib(mem.get("MemAvailable", 0) + gpu_reclaim(mem, mem.get("MemAvailable", 0)))
  gpu_free = gpu["memory_gib"]
  if gpu.get("sysfs"):
    vram_used = _amd_vram_used_bytes(gpu)
    if gpu.get("unified"):
      used = vram_used + _amd_gtt_used_bytes(gpu)
      gpu_free = max(0.0, gpu["memory_gib"] - gib(used))
      available += _uma_vram_free_gib(gpu, vram_used=vram_used)
    else:
      gpu_free = max(0.0, gpu["memory_gib"] - gib(vram_used))
  elif gpu["vendor"] == "intel" and discrete_gpu(gpu):
    vram = xe_vram(gpu["render_node"])
    if vram:
      gpu_free = gib(vram[0] - vram[1])
  elif gpu["vendor"] == "intel":
    gpu_free = gpu["memory_gib"] - gib(mem.get("GPUActive", 0))
  elif gpu["vendor"] == "nvidia" and not gpu.get("unified"):
    lines = _nvidia_smi("memory.free", gpu.get("nvidia_uuid") or gpu.get("nvidia_index"))
    if lines:
      with contextlib.suppress(ValueError):
        gpu_free = round(float(lines[0]) / 1024, 2)
  return available, gpu_free


def top_memory_users(count=3):
  result = subprocess.run(["ps", "-eo", "rss=,comm=", "--sort=-rss"], capture_output=True, text=True)
  users = []
  for line in result.stdout.splitlines()[:count]:
    rss, _, name = line.strip().partition(" ")
    if rss.isdigit():
      users.append(f"{name.strip()} ({int(rss) / 2**20:.1f} GiB)")
  return ", ".join(users)


def evict_idle_weights(keep=()):
  """Drop the page cache of weights no running model needs.

  A model that just stopped leaves its weights in the page cache. The kernel
  would reclaim them on demand, but only page by page, so a runtime pinning
  tens of GiB in large contiguous blocks (halogen's KV pool) stalls on memory
  that is free in total but fragmented. POSIX_FADV_DONTNEED on files we own
  frees those pages at once, unprivileged, and the freed runs coalesce: on a
  128 GB Strix Halo, reading a 29 GiB model left 165 free 2 MiB blocks and
  evicting it brought back 5,301. Weights of `keep` recipes and of models
  still running are left alone; their runtimes may be reading them."""
  keep = set(keep) | running_models()
  wanted = set()
  for rid in keep:
    manifest = load_model(rid)
    if manifest:
      wanted.update(blob_path(record) for record in manifest["files"])
  for directory, _, names in os.walk(os.path.join(data_dir(), "blobs")):
    for name in names:
      path = os.path.join(directory, name)
      if path in wanted:
        continue
      try:
        fd = os.open(path, os.O_RDONLY)
      except OSError:
        continue
      try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
      finally:
        os.close(fd)
  # A paired recipe's per-rank inputs (a weight file the size of the rank's share) are copied
  # into GPU memory as it loads; on unified memory a cached copy only competes with the model.
  # Prepare leaves them cached right after writing them.
  running = running_models()
  scope = {}
  exec(FABRIC_SIDE, scope)
  for rid in os.listdir(os.path.join(data_dir(), "models")) if os.path.isdir(os.path.join(data_dir(), "models")) else []:
    if rid not in running:
      scope["drop_cache"](os.path.join(data_dir(), "models", rid), ".rank")


def start_needs_gib(variant):
  """The RAM free a model needs to start. Fit already keeps RESERVE_GIB of the machine's RAM for
  the desktop, and what the desktop holds now is not free, so start counts the reserve no second
  time: a 64 GB Strix Halo whose desktop holds 13 GiB has 48.6 free, short of 42 + 8 but with room
  for the model's 42."""
  return variant["peak_ram_gib"]


def reclaim_page_cache(need_gib):
  """Reclaims the page cache a start needs: the shortfall of what's free outside it, if any.

  MemAvailable counts clean cache as free, so fit already treats it as room, but the kernel hands
  it back only under pressure, page by page. With Omarchy's zram swap (vm.swappiness 150) that
  pressure compresses apps into zram before it drops the cache, and on unified NVIDIA memory
  (GB10, N1x) CUDA doesn't count it as reclaimable at all, so a model that fits can fail to load.
  Reclaiming it first hands the model that memory whole. Where the kernel can't, the start goes
  ahead as before."""
  if need_gib <= 0:
    return
  mem = meminfo()
  short = need_gib + RECLAIM_MARGIN_GIB - gib(mem.get("MemFree", 0) + gpu_reclaim(mem, mem.get("MemFree", 0)))
  if short <= 0:
    return
  scope = {}
  exec(FABRIC_SIDE, scope)
  if scope["reclaim_files"](short * 2**30):
    say(f"Reclaimed {short:.1f} GiB of file cache for the model")


def _pick_to_stop(holders, gap):
  """Pick the smallest single holder that covers gap, else largest holders until gap is met."""
  eligible = sorted(((rid, size) for rid, size in holders.items() if size > 0), key=lambda item: item[1], reverse=True)
  if sum(size for _, size in eligible) < gap:
    return []
  for rid, size in reversed(eligible):
    if size >= gap:
      return [rid]
  chosen, freed = [], 0.0
  for rid, size in eligible:
    chosen.append(rid)
    freed += size
    if freed >= gap:
      break
  return chosen


def make_room(variant, gpu, profile, keep):
  """Stop running models as needed so `variant` has enough free RAM and GPU memory to start."""
  if variant["peak_gpu_gib"] > 0 and variant["peak_gpu_gib"] > gpu["memory_gib"]:
    raise gpu_short_error(variant, gpu)
  peer_gap = 0.0
  if gpu.get("nodes") == 2:
    pair_limits(gpu["peer"])
    node = pair_python(gpu["peer"], "node()", timeout=10)
    peer_gap = max(0.0, variant["peak_ram_gib"] + desktop_reserve_gib(node.get("tiny")) - gib(node["ram_available"]))
  available, gpu_free = free_memory(gpu)
  uma_free = _uma_vram_free_gib(gpu)
  ram_gap = max(0.0, start_needs_gib(variant) - available)
  if uma_free > 0:
    ram_gap = max(ram_gap, _host_ram_need_gib(variant, uma_free) - (available - uma_free))
  gpu_gap = max(0.0, variant["peak_gpu_gib"] - gpu_free) if variant["peak_gpu_gib"] > 0 else 0.0
  if ram_gap <= 0 and gpu_gap <= 0 and peer_gap <= 0:
    return False
  discrete_vram = discrete_gpu(gpu)
  has_discrete_nv = any(card.get("vendor") == "nvidia" and not card.get("unified") for card in profile.get("gpus", []))
  held = {}
  for rid in known_models():
    if rid == keep:
      continue
    props = unit_props(rid, "ActiveState", "ControlGroup")
    if props.get("ActiveState") not in ("active", "activating", "reloading") or not props.get("ControlGroup"):
      continue
    cgroup = props["ControlGroup"]
    manifest = load_model(rid) or {}
    try:
      model_gpu = manifest_gpu(profile, manifest)
    except LocalError:
      model_gpu = {}
    need_ram_measure = ram_gap > 0 or peer_gap > 0 or (not discrete_vram and gpu_gap > 0)
    if need_ram_measure:
      raw_ram = held_bytes(cgroup)
      if has_discrete_nv:
        raw_ram = max(0, raw_ram - held_vram_bytes(cgroup))
      r = gib(raw_ram)
    else:
      r = 0.0
    if discrete_vram:
      g = gib(gpu_held_vram_bytes(cgroup, gpu))
    elif (gpu.get("vendor") != "cpu"
          and model_gpu.get("vendor") == gpu.get("vendor")
          and model_gpu.get("render_node") == gpu.get("render_node")
          and manifest.get("variant", {}).get("peak_gpu_gib", 0) > 0):
      g = r
    else:
      g = 0.0
    pair_setup = (pair_manifest(rid) if os.path.exists(pair_setup_path(rid)) else manifest).get("pair") or {}
    p = r if (peer_gap > 0 and pair_setup.get("peer") == gpu.get("peer")) else 0.0
    held[rid] = (r, g, p)
  single = [(rid, r + g) for rid, (r, g, p) in held.items()
            if r >= ram_gap and g >= gpu_gap and p >= peer_gap and (r > 0 or g > 0 or p > 0)]
  if single:
    to_stop = [min(single, key=lambda item: item[1])[0]]
  else:
    to_stop = []
    for idx, gap in ((2, peer_gap), (1, gpu_gap), (0, ram_gap)):
      remaining_gap = gap - sum(held[rid][idx] for rid in to_stop)
      if remaining_gap > 0:
        more = _pick_to_stop({rid: sizes[idx] for rid, sizes in held.items() if rid not in to_stop}, remaining_gap)
        if not more:
          return False
        to_stop += more
  for rid in to_stop:
    say(f"Stopping {rid} to make room")
    stop_unit(rid)
  if to_stop:
    evict_idle_weights(keep=[keep])
  return bool(to_stop)


def check_headroom(variant, gpu):
  if variant["peak_gpu_gib"] > 0 and variant["peak_gpu_gib"] > gpu["memory_gib"]:
    raise gpu_short_error(variant, gpu)
  if gpu.get("nodes") == 2:
    pair_limits(gpu["peer"])
    peer_headroom(gpu["peer"], variant)
  for _ in range(15):
    available, gpu_free = free_memory(gpu)
    uma_free = _uma_vram_free_gib(gpu)
    if _has_headroom(variant, available, gpu_free, uma_free):
      reclaim_page_cache(_host_ram_need_gib(variant, uma_free))
      return free_memory(gpu)
    time.sleep(1)
  running = [rid for rid in known_models() if unit_active(rid)]
  names = [(load_model(rid) or {}).get("recipe", {}).get("name", rid) for rid in running]
  need = start_needs_gib(variant)
  host_need = _host_ram_need_gib(variant, uma_free)
  host_available = available - uma_free
  if uma_free > 0 and available >= need and host_available < host_need:
    short = f"{NOT_ENOUGH_MEMORY} (needs {host_need:g} GiB host RAM)"
    headline = (f"Not enough free host RAM right now: the model needs {host_need:g} GiB host RAM "
                f"outside UMA VRAM; {floor_gib(host_available)} GiB host RAM is free.\n")
  else:
    short = f"{NOT_ENOUGH_MEMORY} (needs {need:g} GiB)"
    ram_free = floor_gib(available)
    gpu_detail = (f" and {variant['peak_gpu_gib']:g} GiB GPU-addressable; {ram_free} GiB RAM and {floor_gib(gpu_free)} GiB GPU are free.\n"
                  if variant["peak_gpu_gib"] > 0 else f"; {ram_free} GiB RAM is free.\n")
    headline = f"Not enough free memory right now: the model needs {need:g} GiB RAM{gpu_detail}"
  raise LocalError(
    headline
    + (f"Local models running: {', '.join(running)} (stop one with: omarchy models stop <recipe>)\n" if running else "")
    + f"Largest memory users: {top_memory_users()}",
    short=short,
  )


def voice_variant(recipe, variant, profile, gpu, ctx):
  """Choose the largest setup that fits beside existing workloads."""
  available, gpu_free = free_memory(gpu)
  uma_free = _uma_vram_free_gib(gpu)
  skipped = opt_in_ctx(recipe, gpu)
  for candidate in ordered_variants(recipe, gpu):
    if ((candidate.get("ctx") == ctx if ctx else candidate.get("ctx") != skipped) and fits(candidate, profile, gpu)[0]
        and candidate["peak_gpu_gib"] <= gpu["memory_gib"]
        and _has_headroom(candidate, available, gpu_free, uma_free)):
      return candidate
  return variant


def admit_voice_variant(recipe, variant, profile, gpu, ctx):
  choice = voice_variant(recipe, variant, profile, gpu, ctx)
  try:
    return choice, check_headroom(choice, gpu)
  except LocalError:
    ready = voice_variant(recipe, variant, profile, gpu, ctx)
    if ready is choice:
      raise
    return ready, check_headroom(ready, gpu)


# ---------------------------------------------------------------- ranks on two machines
#
# A paired recipe's file set is materialized here as any other, then copied to the peer over the
# cable. Each rank's own inputs (a weight file cut for that rank, tables made from the
# checkpoint) are made next to the file set, in <fileset>.rank<N>, by the runtime's prepare
# command in a container without network. Rank 1 runs on the peer as a plain Podman container
# the head unit's hooks start and stop, with the same boundary as the head's: read-only root and
# model mounts, no capabilities, no new privileges, the GPU and RDMA devices only.

RANK_CONTAINER = ["--read-only", "--tmpfs", "/tmp", "--cap-drop", "all", "--security-opt", "no-new-privileges"]


def rank_mount(runtime, folder):
  """A rank's own folder: its prepared inputs read-only at /prepared, or, for a runtime naming a
  state path, writable there for the server's caches."""
  state = runtime["pair"].get("state")
  return f"{folder}:{state}" if state else f"{folder}:/prepared:ro"


def head_argv(runtime, recipe, variant, roles, rid):
  """The head's server command, bound to loopback on the model's port; also rank 1's when the
  runtime names no worker command."""
  entrypoint, argv, env, skipped = server_invocation(runtime, recipe, variant, roles, rid)
  return entrypoint, argv + [runtime["listen"]["host"], "127.0.0.1", runtime["listen"]["port"], str(port_for(rid))], env, skipped


# On each rank's own tmpfs: Podman 4.9 can't make a mountpoint in /run/secrets on a read-only root.
PAIR_SECRET_FILE = "/tmp/omarchy-pair-key"


def pair_secret_name(rid):
  return f"{SECRET}-pair-{rid}"


def renew_pair_secret(rid, peer):
  """A new key for this start, which both ranks prove to each other: in each machine's Podman
  secret store, passed on stdin, so it's in no command line, unit or environment file."""
  key = secrets.token_hex(32)
  # Not --replace: Podman 4.9 fails it when there's no secret of that name yet.
  name = pair_secret_name(rid)
  create = ["podman", "secret", "create", name, "-"]
  subprocess.run(["podman", "secret", "rm", name], capture_output=True)
  result = subprocess.run(create, input=key, capture_output=True, text=True)
  if result.returncode != 0:
    raise LocalError(f"Couldn't store the pair's key: {result.stderr.strip()}")
  pair_ssh(peer, f"podman secret rm {shlex.quote(name)} >/dev/null 2>&1; {shlex.join(create)}", input=key)


def worker_name(rid):
  return f"{UNIT_PREFIX}{rid}-rank1"


def rank_generation(runtime):
  """A runtime with a prepare step keeps each rank's prepared files per image and prepare command:
  an update prepares a new generation while the running setup keeps reading its own, and the old
  one goes only once the new setup has started (prune_filesets)."""
  runtime = runtime or {}
  prepare = runtime.get("pair", {}).get("prepare") or runtime.get("prepare", {}).get("command")
  if not prepare:
    return ""
  return hashlib.sha256(json.dumps([runtime["image"], prepare]).encode()).hexdigest()[:12]


def rank_folder(fileset, rank, runtime):
  generation = rank_generation(runtime)
  return f"{fileset}.{generation}.rank{rank}" if generation else f"{fileset}.rank{rank}"


def rank_dir(rid, fileset, rank, data_root=None, runtime=None):
  return os.path.join(data_root or data_dir(), "models", rid, rank_folder(fileset, rank, runtime))


def peer_data_dir(pair):
  """The peer's weight directory, which falls back beside its state when its share is protected."""
  return pair_python(pair["peer"], "data_dir()")


def peer_fileset_dir(pair, rid, fileset, data_root=None):
  return os.path.join(data_root or peer_data_dir(pair), "models", rid, fileset)


def pair_env_path(rid):
  return os.path.join(state_dir(), "pair", f"{rid}.env")


def pair_setup_path(rid):
  """The setup the paired unit runs: written with the unit, before its first start, since
  the current manifest is only saved once a setup has started."""
  return os.path.join(state_dir(), "pair", f"{rid}.json")


def write_pair_setup(manifest):
  if manifest and manifest.get("pair"):
    write_atomic(pair_setup_path(manifest["recipe_id"]), json.dumps(manifest, indent=2) + "\n")


def pair_manifest(rid):
  try:
    with open(pair_setup_path(rid)) as handle:
      return json.load(handle)
  except (OSError, ValueError):
    return resolve_model(rid)


def peer_headroom(peer, variant):
  # Fit counts the reserve against this machine's RAM only, so the peer's is kept here.
  node = pair_python(peer, "node()", timeout=10)
  available = gib(node["ram_available"])
  reserve = desktop_reserve_gib(node.get("tiny"))
  need = variant["peak_ram_gib"] + reserve
  if available < need:
    raise LocalError(
      f"Not enough free memory on the peer {node['host']}: rank 1 needs {variant['peak_ram_gib']:g} GiB plus {reserve} GiB, {floor_gib(available)} GiB are free there.",
      short=f"{NOT_ENOUGH_MEMORY} on {node['host']} (needs {need:g} GiB)",
    )
  # Rank 1 loads through CUDA too, so the peer's cache goes the same way, as best it can.
  short = variant["peak_ram_gib"] + RECLAIM_MARGIN_GIB - gib(node.get("ram_free", 0))
  if short > 0:
    with contextlib.suppress(LocalError, ValueError):
      pair_python(peer, f"reclaim_files({int(short * 2**30)})", timeout=60)
  return available


def prepare_command(runtime, rank):
  return [part.replace("@RANK@", str(rank)).replace("@WORLD@", str(runtime["pair"]["nodes"])) for part in runtime["pair"]["prepare"]]


def stream(argv, what):
  """Runs a long step with its output on this terminal."""
  if subprocess.run(argv, stdin=subprocess.DEVNULL).returncode != 0:
    raise LocalError(f"{what} failed", short=f"{what} failed")


def prepare_name(rid, rank):
  """A prepare container's name, so remove can stop one a cancelled setup left running."""
  # No recipe ID holds a double dash, so this is never another recipe's server.
  return f"{UNIT_PREFIX}{rid}--prepare{rank}"


def need_disk(where, free, need):
  if free < need:
    raise LocalError(f"{where} has {gib(free):.0f} GiB free, and this setup needs {gib(need):.0f} GiB more there", short=f"Not enough disk on {where}")


def peer_free_gib(manifest):
  """Free memory on a paired setup's other machine; None when the setup isn't paired or the
  peer doesn't answer."""
  setup = manifest.get("pair")
  if not setup:
    return None
  try:
    return gib(pair_python(setup["peer"], "node()", timeout=10)["ram_available"])
  except (LocalError, ValueError, KeyError):
    return None


def variant_memory_gib(variant):
  """The memory footprint a variant needs: on unified GPUs peak_ram_gib already holds GPU memory
  (so peak_ram_gib >= peak_gpu_gib); on discrete GPUs VRAM lives apart from host RAM, so the
  larger of peak_gpu_gib and peak_ram_gib reflects the model's real footprint."""
  if not variant:
    return None
  return max(variant.get("peak_ram_gib", 0), variant.get("peak_gpu_gib", 0))


def manifest_discrete_gpu(manifest):
  gpu_family = (manifest or {}).get("gpu")
  for gpu in ((manifest or {}).get("profile") or {}).get("gpus") or []:
    if gpu.get("family") == gpu_family:
      return not gpu.get("unified", True)
  return False


def memory_used_gib(manifest):
  """The memory a running model holds. An image model's server maps its weights at
  start and reads them in with the first image, so what its start took says
  nothing: its measured peak does. On a discrete GPU, weights live in VRAM rather
  than host RAM, so GPU memory leads when larger."""
  observed = manifest.get("observed") or {}
  if manifest_kind(manifest) != "text":
    variant = manifest.get("variant")
    if variant:
      return variant_memory_gib(variant)
    return observed.get("ram_used_gib")
  ram = observed.get("ram_used_gib")
  if manifest_discrete_gpu(manifest):
    gpu = observed.get("gpu_used_gib")
    if gpu is not None:
      return gpu if ram is None else max(ram, gpu)
  return ram


def gpu_used_gib(manifest):
  """The VRAM a running model holds on a discrete GPU. A media model's server maps
  weights at start and loads them on demand, so its measured GPU peak stands in."""
  observed = manifest.get("observed") or {}
  if manifest_kind(manifest) != "text":
    return (manifest.get("variant") or {}).get("peak_gpu_gib", observed.get("gpu_used_gib"))
  return observed.get("gpu_used_gib")


def ram_used_gib(manifest, before, after, peer_before, peer_after):
  """What a start took, on every machine the model runs on: a pair's figure is both ranks'.
  A peer that didn't answer counts as holding what this rank holds."""
  used = before - after
  if manifest.get("pair"):
    used += peer_before - peer_after if None not in (peer_before, peer_after) else used
  return round(used, 1)


def nodes_ram_gib(manifest, profile):
  """Total memory of the machines a model runs on, which its memory use is shown against."""
  total = profile.get("ram_gib") or gib(meminfo().get("MemTotal", 0))
  if manifest.get("pair"):
    # The peer the model was set up with, which is the one it starts on: a link made to another
    # machine since doesn't change it.
    linked, saved = profile.get("pair") or {}, (manifest.get("profile") or {}).get("pair") or {}
    peer = linked if linked.get("peer") == manifest["pair"].get("peer") else saved
    total += peer.get("ram_gib") or total
  return round(total, 1)


def prepared_shortfall(folder, size_gib):
  """The bytes a prepare step still has to write into folder."""
  # lstat: the served model folder links into /models, which only resolves inside the container.
  have = sum(os.lstat(os.path.join(d, f)).st_size for d, _, names in os.walk(folder) for f in names)
  return size_gib * 2**30 - have


def run_prepare(rid, models, folder, runtime, command, what, devices=()):
  """Runs a prepare command here: the file set read-only, its own folder writable, no network. An
  NPU's compiler needs the NPU."""
  stream(["podman", "run", "--rm", "--name", prepare_name(rid, 0), "--network", "none", *RANK_CONTAINER, *devices,
          "-v", f"{models}:/models:ro", "-v", f"{folder}:/prepared", runtime["image"], *command], what)


def prepare_setup(rid, fileset, runtime, gpu):
  """What a single-machine runtime reads besides the file set, made before the first start and kept
  like a pair's rank 0 folder: per image and command, dropped with its file set (prune_filesets)."""
  prepare = runtime["prepare"]
  folder = rank_dir(rid, fileset, 0, runtime=runtime)
  ensure_dir(folder)
  need_disk("this machine", shutil.disk_usage(folder).free, prepared_shortfall(folder, prepare["gib"]))
  # One a cancelled setup left running would write the same files.
  subprocess.run(["podman", "rm", "-f", prepare_name(rid, 0)], capture_output=True)
  say(f"Preparing the model's files (up to {prepare['gib']:g} GiB, minutes the first time)")
  run_prepare(rid, fileset_dir(rid, fileset), folder, runtime, prepare["command"], "Preparing the model's files",
              ["--device", gpu["accel_node"]] if "accel" in runtime.get("run", {}).get("devices", []) else [])


def check_pair_disk(rid, manifest, runtime, pair, peer_data):
  fileset = manifest["fileset"]
  local_rank = rank_dir(rid, fileset, 0, runtime=runtime)
  ensure_dir(local_rank)
  peer = pair["peer"]
  q = shlex.quote
  prepared_gib = runtime["pair"].get("prepared_gib", 0)
  need_disk("this machine", shutil.disk_usage(local_rank).free, prepared_shortfall(local_rank, prepared_gib))
  # Only what this setup reuses counts as already there: its file set and its generation's rank
  # folder, not an older generation that stays until the new setup has started.
  target, peer_rank = peer_fileset_dir(pair, rid, fileset, peer_data), rank_dir(rid, fileset, 1, peer_data, runtime)
  base = os.path.dirname(target)
  free, present = (pair_ssh(peer, f"mkdir -p {q(base)} && df -B1 --output=avail {q(base)} | tail -1 && du -sbc {q(target)} {q(peer_rank)} 2>/dev/null | tail -1 | cut -f1").stdout.split() + ["0", "0"])[:2]
  need_disk(pair["host"], int(free), sum(record["size"] for record in manifest.get("files", [])) + prepared_gib * 2**30 - int(present))
  return local_rank, target, peer_rank


def carry_pair(rid, fileset, runtime, peer, peer_data):
  """An update's first setup starts from what the setup before it prepared, on both machines."""
  keep = runtime["pair"].get("keep")
  if not keep:
    return
  here = carry_prepared(os.path.join(data_dir(), "models", rid), fileset, rank_folder(fileset, 0, runtime), 0, keep)
  there = pair_python(peer, f"carry_prepared({os.path.join(peer_data, 'models', rid)!r}, {fileset!r}, {rank_folder(fileset, 1, runtime)!r}, 1, {list(keep)!r})", timeout=120)
  if here or there:
    say("Keeping what the current setup already prepared")


def pair_setup(rid, manifest, runtime, pair):
  """Everything both ranks read before the first start: the image and the file set on the peer, and
  each rank's prepared inputs, made on both machines at once."""
  fileset = manifest["fileset"]
  models = fileset_dir(rid, fileset)
  inspect = subprocess.run(["podman", "image", "inspect", "--format", "{{.Id}}", runtime["image"]], capture_output=True, text=True)
  ident = inspect.stdout.strip()
  if inspect.returncode != 0 or not re.match(r"^[0-9a-f]{64}$", ident):
    raise LocalError(f"Can't read the ID of {runtime['image']}: {inspect.stderr.strip()}")
  manifest["pair"] = {"peer": pair["peer"], "host": pair["host"], "home": pair["home"], "image_id": ident}
  # A first setup cancelled from here on still knows where its copies went.
  if load_installing(rid) is not None:
    update_installing(rid, pair=manifest["pair"])
  peer = pair["peer"]
  peer_data = peer_data_dir(pair)
  carry_pair(rid, fileset, runtime, peer, peer_data)
  local_rank, target, peer_rank = check_pair_disk(rid, manifest, runtime, pair, peer_data)
  if not runtime["pair"].get("prepare"):
    pair_copy(runtime, pair, ident, models, target, peer_rank)
    return
  say("Preparing rank 0's inputs here, while the peer gets its files (minutes the first time)")
  with concurrent.futures.ThreadPoolExecutor(1) as pool:
    head = pool.submit(run_prepare, rid, models, local_rank, runtime, prepare_command(runtime, 0), "Preparing rank 0")
    try:
      pair_copy(runtime, pair, ident, models, target, peer_rank)
      say(f"Preparing rank 1's inputs on {pair['host']}")
      command = shlex.join(["podman", "run", "--rm", "--name", prepare_name(rid, 1), "--network", "none", *RANK_CONTAINER,
                            "-v", f"{target}:/models:ro", "-v", f"{peer_rank}:/prepared", ident, *prepare_command(runtime, 1)])
      stream(pair_ssh_argv() + [peer, command], f"Preparing rank 1 on {pair['host']}")
    except BaseException:
      subprocess.run(["podman", "rm", "-f", prepare_name(rid, 0)], capture_output=True)
      raise
    head.result()


def pair_copy(runtime, pair, ident, models, target, peer_rank):
  """The image and the file set on the peer, over the link, and an empty folder for its rank."""
  peer = pair["peer"]
  q = shlex.quote
  if pair_ssh(peer, f"podman image exists {q(ident)}", check=False).returncode != 0:
    say(f"Copying the runtime image to {pair['host']} over the link")
    save = subprocess.Popen(["podman", "save", runtime["image"]], stdout=subprocess.PIPE)
    load = subprocess.run(pair_ssh_argv() + [peer, "podman load -q"], stdin=save.stdout, capture_output=True, text=True)
    save.stdout.close()
    if save.wait() != 0 or load.returncode != 0:
      raise LocalError(f"Copying the image to {pair['host']} failed: {load.stderr.strip()[-400:]}", short="Image copy to the peer failed")
    pair_ssh(peer, f"podman image exists {q(ident)}")
  say(f"Copying the model files to {pair['host']} over the link (only what it lacks)")
  pair_ssh(peer, f"mkdir -p {q(target)}")
  ssh = shlex.join(pair_ssh_argv() + ["-o", "Compression=no", "-c", "aes128-gcm@openssh.com"])
  # The large files eight at a time, as one SSH stream encrypts only about 1 GB/s. The rsync after it copies the
  # rest, anything that failed here, and removes what the file set doesn't hold.
  subprocess.run(["bash", "-c", """cd "$1" && find . -type f -size +256M -print0 |
    xargs -0 -P 8 -I{} rsync -a --partial --relative --omit-dir-times --out-format="  sending %n" -e "$2" {} "$3" """,
                  "copy", models, ssh, f"{peer}:{target}/"], stdin=subprocess.DEVNULL)
  stream(["rsync", "-a", "--partial", "--delete", "--info=progress2", "--no-inc-recursive", "-e", ssh,
          f"{models}/", f"{peer}:{target}/"], f"Copying the model files to {pair['host']}")
  pair_ssh(peer, f"mkdir -p {q(peer_rank)}")


def _placeholders(text, values):
  for name, value in values.items():
    text = text.replace(name, value)
  return text


def pair_worker_start(rid):
  """From the head unit's ExecStartPre: the link as it is now into the head's environment file,
  then rank 1 on the peer."""
  manifest = pair_manifest(rid)
  runtime, setup, variant = manifest["runtime"], manifest.get("pair"), manifest["variant"]
  if not runtime.get("pair") or not setup:
    raise LocalError(f"{rid} isn't a paired setup")
  pair = {"peer": setup["peer"], "host": setup["host"], "home": setup["home"]}
  here, there = pair_link(pair)
  # Also here: systemd's restarts after a failure don't pass admission.
  pair_limits(pair["peer"])
  peer_data = peer_data_dir(pair)
  spec = runtime["pair"]
  # A writable rank may first fill its cache long after setup, including on a systemd restart.
  if spec.get("state") and spec.get("prepared_gib"):
    check_pair_disk(rid, manifest, runtime, pair, peer_data)
  peer_models = os.path.join(peer_data, "models", rid)
  # The copied file set as well as rank 1's inputs: the SSH sessions that wrote them are charged
  # outside the user manager's cgroup, so peer_headroom's reclaim doesn't reach their cache.
  pair_python(pair["peer"], f"drop_cache({peer_models!r}, '')", timeout=60)
  peer_headroom(pair["peer"], variant)
  def values(rank, side):
    return {"@RANK@": str(rank), "@WORLD@": str(spec["nodes"]), "@MASTER_ADDR@": here["addr"], "@MASTER_PORT@": str(spec["master_port"]),
            "@CTX@": str(variant["ctx"]), "@RDMA_DEVICES@": ",".join(side["hcas"]), "@GID_INDEX@": str(side["gid"]), "@SOCKET_IFNAME@": side["dev"]}
  def environment(rank, side, own):
    env = {**spec.get("env", {}), **spec.get(own, {})}
    env = {name: _placeholders(value, values(rank, side)) for name, value in env.items()}
    if spec.get("secret"):
      env[spec["secret"]] = PAIR_SECRET_FILE
    env.update(NCCL_SOCKET_IFNAME=side["dev"], NCCL_IB_HCA=",".join(side["hcas"]), NCCL_IB_GID_INDEX=str(side["gid"]))
    return env
  head = environment(0, here, "head_env")
  write_atomic(pair_env_path(rid), "".join(f"{name}={value}\n" for name, value in sorted(head.items())))
  fileset = manifest["fileset"]
  worker = environment(1, there, "worker_env")
  if spec.get("worker"):
    argv = [_placeholders(part, values(1, there)) for part in spec["worker"]]
  else:
    _, argv, server_env, _ = head_argv(runtime, manifest["recipe"], variant, manifest["roles"], rid)
    worker.update(server_env)
  run = runtime.get("run", {})
  command = ["podman", "run", "-d", "--replace", "--name", worker_name(rid), "--label", f"org.omarchy.agent-local.recipe={rid}",
             "--network", "host", "--read-only", "--tmpfs", "/tmp", "--cap-drop", "all", "--security-opt", "no-new-privileges", "--device", "nvidia.com/gpu=all", "--device", "/dev/infiniband",
             "--ulimit", "memlock=-1:-1", "--ulimit", "stack=67108864:67108864",
             "-v", f"{peer_fileset_dir(pair, rid, fileset, peer_data)}:/models:ro", "-v", rank_mount(runtime, rank_dir(rid, fileset, 1, peer_data, runtime))]
  if spec.get("secret"):
    renew_pair_secret(rid, pair["peer"])
    command += ["--secret", f"{pair_secret_name(rid)},type=mount,target={PAIR_SECRET_FILE},mode=0400"]
  if run.get("shm_size_gib"):
    command += ["--shm-size", f"{int(run['shm_size_gib'] * 1024)}m"]
  for name, value in sorted(worker.items()):
    command += ["-e", f"{name}={value}"]
  command += [setup["image_id"], *argv]
  pair_ssh(pair["peer"], shlex.join(command), timeout=120)
  say(f"Rank 1 started on {pair['host']} ({there['addr']}, RoCE {','.join(there['hcas'])}); rank 0 rendezvous {here['addr']}:{spec['master_port']}")


def pair_worker_stop(rid):
  manifest = pair_manifest(rid) if os.path.exists(pair_setup_path(rid)) else (load_model(rid) or {})
  setup = manifest.get("pair")
  if not setup:
    return
  # Rank 0 is gone by now, so there's nothing to finish, and a rank that's still waiting for it can ignore the
  # signal: well within the unit's own TimeoutStopSec, or systemd calls the stop failed.
  pair_ssh(setup["peer"], f"podman stop -t {STOP_TIMEOUT_SECONDS // 3} {shlex.quote(worker_name(rid))}", timeout=90, check=False)


def pair_remove(manifest, local_only=False):
  """Removes a paired recipe's rank 1 container, files and (when unused) image from the peer.
  Fails while the peer can't be reached, before anything here is deleted, so remove can run
  again; local_only skips the peer, for one that's gone for good."""
  setup = manifest.get("pair")
  if not setup:
    return
  rid = manifest["recipe_id"]
  q = shlex.quote
  others = {(load_model(other) or {}).get("pair", {}).get("image_id") for other in known_models() if other != rid}
  # A prepare a cancelled setup left running goes first, here and there, then its files.
  subprocess.run(["podman", "rm", "-f", prepare_name(rid, 0)], capture_output=True)
  try:
    base = os.path.join(peer_data_dir(setup), "models", rid)
    # One at a time: given a name that's gone, Podman 4.9 removes none of them.
    command = f"podman rm -f {q(worker_name(rid))} >/dev/null 2>&1; podman rm -f {q(prepare_name(rid, 1))} >/dev/null 2>&1; podman secret rm {q(pair_secret_name(rid))} >/dev/null 2>&1; rm -rf -- {q(base)}"
    if setup["image_id"] not in others:
      command += f"; podman rmi {q(setup['image_id'])} >/dev/null 2>&1"
    pair_ssh(setup["peer"], command + "; true", timeout=600)
  except LocalError as error:
    if not local_only:
      raise LocalError(f"Can't reach {setup['host']} to remove {rid}'s copies there ({error.short}). Run remove again once it's back, "
                       f"or with --local-only if it's gone for good", short=f"{setup['host']} unreachable")
    say(f"Leaving {rid}'s copies on {setup['host']}, which can't be reached: {error.short}")
  subprocess.run(["podman", "secret", "rm", pair_secret_name(rid)], capture_output=True)
  for path in (pair_env_path(rid), pair_setup_path(rid)):
    if os.path.exists(path):
      os.unlink(path)


def cmd_link_worker(argv):
  parser = argparse.ArgumentParser(prog="omarchy models link-worker")
  parser.add_argument("action", choices=("start", "stop"))
  parser.add_argument("recipe")
  args = parser.parse_args(argv)
  if not ID_RE.match(args.recipe):
    raise LocalError("Not a recipe id")
  if args.action == "start":
    try:
      pair_worker_start(args.recipe)
    except LocalError as error:
      record_error(args.recipe, error.short)
      raise
  else:
    pair_worker_stop(args.recipe)
  return 0


# What `link setup` makes true on each machine, as one root shell script per machine: every step
# checks first, so it can run again at any time. RDMA needs unlimited locked memory (DGX OS ships
# it in 99-nv-spark-limits.conf, Arch doesn't); the worker runs rootless Podman with the NVIDIA CDI
# GPU and rsync; its user lingers, so rank 1 outlives the SSH session that started it.
HOST_SETUP = r'''
set -euo pipefail
user=$1
# Logins (PAM) and the user's systemd manager, whose units the models run in; a running manager
# gets it now: re-executed to read the default, then its own limit raised to match.
if ! grep -qs '^\*[[:space:]]*hard[[:space:]]*memlock[[:space:]]*unlimited' /etc/security/limits.d/*.conf; then
  mkdir -p /etc/security/limits.d
  printf '# RDMA between paired DGX Sparks registers large buffers as locked memory.\n*   soft    memlock   unlimited\n*   hard    memlock   unlimited\n' > /etc/security/limits.d/99-rdma-memlock.conf
  echo "  unlimited locked memory for logins"
fi
if [[ ! -f /etc/systemd/user.conf.d/99-rdma-memlock.conf ]]; then
  mkdir -p /etc/systemd/user.conf.d
  printf '# RDMA between paired DGX Sparks registers large buffers as locked memory.\n[Manager]\nDefaultLimitMEMLOCK=infinity\n' > /etc/systemd/user.conf.d/99-rdma-memlock.conf
  echo "  unlimited locked memory for user services"
fi
manager=$(pgrep -u "$user" -x systemd | head -1 || true)
if [[ -n "$manager" ]]; then
  # The default its services get, then its own limit, which caps theirs (a re-exec resets it).
  if [[ "$(systemctl --user -M "$user@" show -p DefaultLimitMEMLOCK --value)" != infinity ]]; then
    systemctl --user -M "$user@" daemon-reexec
    echo "  applied to $user's running services"
  fi
  if ! grep -q '^Max locked memory *unlimited' "/proc/$manager/limits"; then
    prlimit --pid "$manager" --memlock=unlimited:unlimited
  fi
fi
missing=()
for tool in podman rsync python3; do command -v "$tool" >/dev/null || missing+=("$tool"); done
if (( ${#missing[@]} )); then
  echo "  installing ${missing[*]}"
  if command -v pacman >/dev/null; then pacman -S --needed --noconfirm "${missing[@]}" >/dev/null
  elif command -v apt-get >/dev/null; then DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${missing[@]}" >/dev/null
  else echo "  no pacman or apt-get: install ${missing[*]} yourself" >&2; exit 1; fi
fi
# Podman before 5 can't read the CDI 0.7 spec nvidia-ctk 1.18+ writes (Ubuntu 24.04 ships 4.9): keep a 0.6 copy in
# /etc/cdi, rewritten after every nvidia-cdi-refresh.
major=$(podman version --format '{{.Client.Version}}' 2>/dev/null | cut -d. -f1)
if [[ -n "$major" ]] && (( major < 5 )) && grep -qs additionalGids /var/run/cdi/nvidia.yaml; then
  cat > /usr/local/sbin/nvidia-cdi-podman-compat <<'PYEOF'
@CDI_COMPAT@
PYEOF
  chmod 755 /usr/local/sbin/nvidia-cdi-podman-compat
  mkdir -p /etc/systemd/system/nvidia-cdi-refresh.service.d
  printf '[Service]\nExecStartPost=/usr/local/sbin/nvidia-cdi-podman-compat\n' > /etc/systemd/system/nvidia-cdi-refresh.service.d/podman-compat.conf
  systemctl daemon-reload
  /usr/local/sbin/nvidia-cdi-podman-compat
  echo "  NVIDIA CDI spec for Podman $major"
fi
if [[ "$(loginctl show-user "$user" -p Linger --value 2>/dev/null)" != yes ]]; then
  loginctl enable-linger "$user"
  echo "  lingering user $user"
fi
'''
CDI_COMPAT = r'''#!/usr/bin/python3 -I
# Written by omarchy-local-ai link setup. Podman before 5 predates CDI spec 0.7.0 and rejects the additionalGids
# field nvidia-ctk 1.18+ writes. This writes /etc/cdi/nvidia.yaml as the same spec without it, at 0.6.0, after every
# nvidia-cdi-refresh (a drop-in runs it), so rootless Podman keeps the GPU across driver updates.
import os, re
src = open("/var/run/cdi/nvidia.yaml").read()
out, skip, indent = [], False, 0
for line in src.splitlines():
    if skip:
        if line.lstrip().startswith("- ") and len(line) - len(line.lstrip()) >= indent:
            continue
        skip = False
    match = re.match(r"^(\s*)additionalGids:\s*$", line)
    if match:
        skip, indent = True, len(match.group(1))
        continue
    out.append(line)
text = re.sub(r"^cdiVersion: 0\.7\.0$", "cdiVersion: 0.6.0", "\n".join(out) + "\n", count=1, flags=re.M)
os.makedirs("/etc/cdi", exist_ok=True)
tmp = "/etc/cdi/.nvidia.yaml.tmp"
with open(tmp, "w") as handle:
    handle.write(text)
os.chmod(tmp, 0o644)
os.replace(tmp, "/etc/cdi/nvidia.yaml")'''

# Addresses for cable ports, as dev=address/prefix (plan_link chooses them), through NetworkManager.
LINK_SETUP = r'''
set -euo pipefail
command -v nmcli >/dev/null || { echo "  NetworkManager (nmcli) is needed to address the cable" >&2; exit 1; }
for spec in "$@"; do
  dev=${spec%%=*}; address=${spec#*=}
  name="omarchy-pair-$dev"
  for old in $(nmcli -t -f NAME,DEVICE connection show --active | awk -F: -v d="$dev" -v n="$name" '$2 == d && $1 != n {print $1}'); do
    nmcli connection modify "$old" connection.autoconnect no
  done
  if nmcli -t -f NAME connection show | grep -qx "$name"; then
    nmcli connection modify "$name" ipv4.method manual ipv4.addresses "$address"
  else
    nmcli connection add type ethernet ifname "$dev" con-name "$name" ipv4.method manual ipv4.addresses "$address" \
      ipv6.method link-local 802-3-ethernet.mtu 9000 connection.autoconnect yes >/dev/null
  fi
  nmcli connection up "$name" >/dev/null
  echo "  $dev: $address, MTU 9000"
done
'''


# The ranks' rendezvous, NCCL's sockets and the engine's SSH cross the cable. Where ufw guards a
# machine (Omarchy turns it on), what the peer's own address sends to a cable port is let in, ahead
# of the SSH rate limit, as dev=address pairs (link_rules); nothing else on that port. A broader
# rule an earlier setup inserted for the port goes.
FIREWALL_SETUP = r'''
set -euo pipefail
command -v ufw >/dev/null || exit 0
ufw status | grep -q '^Status: active' || exit 0
for spec in "$@"; do
  dev=${spec%%=*}; from=${spec#*=}
  if ufw status | grep -qE "^Anywhere on $dev +ALLOW +Anywhere +# omarchy-local-ai"; then
    ufw delete allow in on "$dev" >/dev/null || true
  fi
  if ! ufw status | grep -qE "^Anywhere on $dev +ALLOW +${from//./\\.}( |$)"; then
    ufw insert 1 allow in on "$dev" from "$from" comment "omarchy-local-ai pair link" >/dev/null
    echo "  firewall: allowing $from on $dev"
  fi
done
'''


def local_ports():
  scope = {}
  exec(FABRIC_SIDE, scope)
  return scope["ports"]()


def plan_link(here, there):
  """Addresses for the cable ports both machines share by name (dev=address/prefix, for each
  end). A port addressed on one end only gets the other host of that /24 on the other end, so
  an interrupted setup finishes; a port addressed on neither gets a fresh 10.99.N.0/24, .1 here
  and .2 there. Ports on only one machine aren't the cable and are left alone."""
  taken = {ipaddress.ip_interface(c).network for side in (here, there) for cidrs in side.values() for c in cidrs}
  mine, theirs, subnet = [], [], 0
  def other_end(cidr):
    iface = ipaddress.ip_interface(cidr)
    host = next(h for h in itertools.islice(iface.network.hosts(), 2) if h != iface.ip)
    return f"{host}/{iface.network.prefixlen}"
  for dev in sorted(set(here) & set(there)):
    a = [ipaddress.ip_interface(c) for c in here[dev]]
    b = [ipaddress.ip_interface(c) for c in there[dev]]
    if any(x.network == y.network for x in a for y in b):
      continue
    if a and not b:
      theirs.append(f"{dev}={other_end(here[dev][0])}")
    elif b and not a:
      mine.append(f"{dev}={other_end(there[dev][0])}")
    elif not a and not b:
      while ipaddress.ip_network(f"10.99.{subnet}.0/24") in taken:
        subnet += 1
      taken.add(ipaddress.ip_network(f"10.99.{subnet}.0/24"))
      mine.append(f"{dev}=10.99.{subnet}.1/24")
      theirs.append(f"{dev}=10.99.{subnet}.2/24")
  return mine, theirs


def link_rules(here, there, rails):
  """Firewall rules for the cable, as dev=address for each end: each rail port the ranks use (on
  both ends) lets in the other end's address on the same network, and only that. Other RDMA
  ports, on a shared network say, are left to the firewall as they were."""
  mine, theirs = [], []
  for dev in sorted(set(here) & set(there) & set(rails)):
    for x in here[dev]:
      for y in there[dev]:
        x_iface, y_iface = ipaddress.ip_interface(x), ipaddress.ip_interface(y)
        if x_iface.network == y_iface.network:
          mine.append(f"{dev}={y_iface.ip}")
          theirs.append(f"{dev}={x_iface.ip}")
  return mine, theirs


def root_script(script, *args, peer=None):
  """Runs a setup script as root here or on the peer; sudo asks for a password on this terminal when it needs one."""
  argv = ["sudo", "bash", "-c", script, "omarchy-local-pair", *args]
  if peer:
    argv = pair_ssh_argv(tty=True) + [peer, shlex.join(argv)]
  if subprocess.run(argv).returncode != 0:
    raise LocalError(f"Setting up {'the peer ' + peer if peer else 'this machine'} failed (see above)")


def cmd_link_setup(argv):
  parser = argparse.ArgumentParser(prog="omarchy models link setup",
                                   description="Prepare this Spark and the one cabled to it to run models across both. Safe to run again.")
  parser.add_argument("peer", nargs="?", help="the other Spark as SSH reaches it now, e.g. user@spark-1234.local (default: the linked one)")
  args = parser.parse_args(argv)
  profile = machine_profile()
  if NVIDIA_UNIFIED_FAMILIES.get(profile["platform"]) not in PAIR_FAMILIES:
    raise LocalError("Pairs are supported between DGX Sparks (GB10) only")
  available = link_probe(profile) if not args.peer and not cached_pair(profile) else {}
  peer = args.peer or (cached_pair(profile) or {}).get("peer") or available.get("address")
  if not peer or not PEER_RE.match(peer):
    raise LocalError("Name the other Spark as SSH reaches it, e.g.: omarchy models link setup spark-1234.local")
  if not local_ports():
    raise LocalError("No ConnectX-7 port has a link: connect the two Sparks' QSFP ports with a direct cable")

  say("SSH key to the peer")
  key = pair_key()
  if not os.path.exists(key):
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", f"{os.environ.get('USER', 'user')}@{os.uname().nodename}", "-f", key], check=True)
  if subprocess.run(pair_ssh_argv() + [peer, "true"], capture_output=True).returncode != 0:
    say(f"  copying {key}.pub to {peer} (asks for its password once)")
    if subprocess.run(["ssh-copy-id", "-i", key + ".pub", "-o", "StrictHostKeyChecking=accept-new", "-o", "PubkeyAuthentication=no", peer]).returncode != 0:
      raise LocalError(f"Can't log in to {peer} with a key: check the name and password")
  node = pair_python(peer, "node()")
  if "GB10" not in node.get("gpu", ""):
    raise LocalError(f"{peer} doesn't report a GB10 GPU ({node.get('gpu') or 'nvidia-smi found none'})")

  say("This machine")
  root_script(HOST_SETUP.replace("@CDI_COMPAT@", CDI_COMPAT), os.environ.get("USER") or os.path.basename(home()))
  say(f"The peer, {node['host']}")
  root_script(HOST_SETUP.replace("@CDI_COMPAT@", CDI_COMPAT), pair_ssh(peer, "id -un").stdout.strip(), peer=peer)

  say("Addresses on the cable")
  here, there = local_ports(), pair_python(peer, "ports()")
  if not set(here) & set(there):
    raise LocalError("The two Sparks share no linked ConnectX-7 port name: are they cabled port to port?")
  mine, theirs = plan_link(here, there)
  if mine:
    root_script(LINK_SETUP, *mine)
  if theirs:
    root_script(LINK_SETUP, *theirs, peer=peer)
  if not mine and not theirs:
    say(f"  {', '.join(sorted(set(here) & set(there)))} already addressed")

  pair = record_pair(profile, cable_peer(peer))

  say("Firewalls")
  near, far = pair_link(pair)
  mine, theirs = link_rules(local_ports(), pair_python(pair["peer"], "ports()"), set(near["devs"]) & set(far["devs"]))
  root_script(FIREWALL_SETUP, *mine)
  root_script(FIREWALL_SETUP, *theirs, peer=pair["peer"])
  say(f"Linked to {pair['host']} at {pair['peer']}")
  pair_limits(pair["peer"])
  return 0


def cmd_link(argv):
  if argv[:1] == ["setup"]:
    return cmd_link_setup(argv[1:])
  if argv[:1] == ["notify"]:
    link_notify(machine_profile())
    return 0
  parser = argparse.ArgumentParser(prog="omarchy models link")
  parser.add_argument("--json", action="store_true")
  args = parser.parse_args(argv)
  profile = machine_profile()
  pair = profile.get("pair")
  state = link_probe(profile)
  if args.json:
    print(json.dumps(pair or state, indent=2))
    return 0
  if state["state"] == "available":
    say(f"Another Spark is on the cable: {state['host'] or state['address']}. Set both up with: omarchy models link setup")
    return 0
  if not pair:
    say("No Spark is linked to this one yet: cable them, then run omarchy models link setup <the other Spark>")
    return 0
  here, there = pair_link(pair)
  say(f"Linked to {pair['host']} at {pair['peer']} ({pair['ram_gib']:.0f} GiB)")
  say(f"  here  {here['addr']} on {here['dev']}, RoCE {','.join(here['hcas'])} (GID {here['gid']})")
  say(f"  there {there['addr']} on {there['dev']}, RoCE {','.join(there['hcas'])} (GID {there['gid']})")
  return 0


# ---------------------------------------------------------------- noticing a newly cabled Spark
#
# Before link setup there is no IPv4 on the cable and no key, but IPv6 link-local always works:
# every host on a cable port answers the all-nodes address. Answers from addresses that aren't
# this machine's are the other end. The local models panel offers setup when status.json's `link`
# says one is available.

def link_path():
  return os.path.join(state_dir(), "link.json")


def _output(argv):
  try:
    return subprocess.run(argv, capture_output=True, text=True, timeout=5).stdout
  except (OSError, subprocess.SubprocessError):
    return ""


def own_link_local(ip_json):
  """This machine's own link-local addresses, from `ip -6 -j addr`."""
  try:
    return {a["local"] for link in json.loads(ip_json or "[]") for a in link.get("addr_info", []) if a.get("scope") == "link"}
  except (ValueError, TypeError, KeyError, AttributeError):
    return set()


def ping_answers(ping_output, own):
  """The link-local addresses answering an all-nodes ping, other than this machine's own."""
  return [address for address in dict.fromkeys(re.findall(r"from (fe80:[0-9a-f:]+)%", ping_output)) if address not in own]


def mdns_ssh_hosts(avahi_output):
  """Host names by link-local address, from `avahi-browse -rpt _ssh._tcp`."""
  names = {}
  for line in avahi_output.splitlines():
    fields = line.split(";")
    if len(fields) > 7 and fields[0] == "=" and fields[2] == "IPv6" and fields[7].startswith("fe80:"):
      names[fields[7]] = fields[6].removesuffix(".local")
  return names


def cable_neighbors():
  """Link-local addresses answering on this machine's cable ports, other than its own, as
  address%port, in the order they answered."""
  own = own_link_local(_output(["ip", "-6", "-j", "addr"]))
  if not own:
    return []
  return [f"{address}%{dev}" for dev in local_ports() for address in ping_answers(_output(["ping", "-6", "-n", "-w", "1", f"ff02::1%{dev}"]), own)]


def mdns_names():
  return mdns_ssh_hosts(_output(["avahi-browse", "-rpt", "_ssh._tcp"]))


def link_probe(profile):
  """What the cable shows now: a linked peer, another Spark waiting to be set up, or none.
  Recorded in link.json for status.json."""
  if NVIDIA_UNIFIED_FAMILIES.get(profile["platform"]) not in PAIR_FAMILIES:
    state = {"state": "none"}
  elif profile.get("pair"):
    state = {"state": "linked", "host": profile["pair"]["host"]}
  else:
    neighbors = cable_neighbors()
    if neighbors:
      names = mdns_names()
      # One machine answers from each of its cable addresses; the one mDNS names reads best.
      address = next((n for n in neighbors if n.split("%")[0] in names), neighbors[0])
      state = {"state": "available", "address": address, "host": names.get(address.split("%")[0])}
    else:
      state = {"state": "none"}
  write_atomic(link_path(), json.dumps(state, indent=2) + "\n")
  return state


def link_notify(profile):
  """Probes the cable and, the first time another Spark shows up waiting for setup, says so on
  the desktop with an action that opens link setup in a terminal. From the NetworkManager
  dispatcher hook (system/90-omarchy-local-ai-link) when a cable port comes up."""
  ensure_dir(state_dir())
  # Both cable ports come up together, each running this: one at a time, against its own record
  # of what it announced, whichever probe found the Spark first.
  with open(os.path.join(state_dir(), "link-notified"), "a+") as record:
    fcntl.flock(record, fcntl.LOCK_EX)
    record.seek(0)
    announced = record.read().strip()
    state = link_probe(profile)
    if state["state"] != "available" or announced == state["address"]:
      return state
    name = state["host"] or "another DGX Spark"
    sent = subprocess.run(["omarchy-notification-send", "-g", "󰌘", "--app-name", "Local AI", f"{name} is connected to this Spark",
                           "Set both up to run models across them",
                           "--exec", "omarchy-launch-floating-terminal-with-presentation", "omarchy-models link setup"],
                          capture_output=True)
    # Only what reached the desktop counts as announced; a failed send is tried again next time.
    if sent.returncode != 0:
      return state
    record.seek(0)
    record.truncate()
    record.write(state["address"] + "\n")
  return state


def link_state():
  try:
    with open(link_path()) as handle:
      return json.load(handle)
  except (OSError, ValueError):
    return {"state": "none"}


# ---------------------------------------------------------------- current manifests


def models_dir():
  return os.path.join(state_dir(), "models")


def model_manifest_path(rid):
  return os.path.join(models_dir(), f"{rid}.json")


def load_model(rid):
  """The manifest a recipe currently runs from, or None if it isn't set up."""
  try:
    with open(model_manifest_path(rid)) as handle:
      return json.load(handle)
  except (OSError, ValueError):
    return None


def known_models():
  """Every recipe set up on this machine, in no particular order."""
  if not os.path.isdir(models_dir()):
    return []
  return sorted(name[:-5] for name in os.listdir(models_dir()) if name.endswith(".json") and ID_RE.match(name[:-5]))


def last_model_id():
  """The last text model started: the agents' default. Image models never become it."""
  rid = _read(os.path.join(state_dir(), "last"))
  manifest = load_model(rid) if rid else None
  return rid if manifest and manifest_kind(manifest) == "text" else None


def remember_last(manifest):
  if manifest_kind(manifest) == "text":
    write_atomic(os.path.join(state_dir(), "last"), manifest["recipe_id"] + "\n")


def default_model(running_only=False):
  """The text model a launch means when none is named: the last one
  started, if it qualifies, else any running one."""
  last = last_model_id()
  if last and (not running_only or unit_active(last)):
    return load_model(last)
  for rid in known_models():
    if manifest_kind(load_model(rid)) == "text" and (not running_only or unit_active(rid)):
      return load_model(rid)
  return None


def resolve_model(rid=None, running_only=False):
  if rid:
    if not ID_RE.match(rid):
      raise LocalError("Not a recipe id")
    manifest = load_model(rid)
    if not manifest:
      refuse_external(rid)
      raise LocalError(f"{rid} isn't set up. Run: omarchy models use {rid}")
    if running_only and not unit_active(rid):
      raise LocalError(f"{rid} isn't running. Start it with: omarchy models start {rid}")
    return manifest
  manifest = default_model(running_only)
  if not manifest:
    raise LocalError("No local model is running. Run: omarchy models use best text" if running_only else "No local model set up. Run: omarchy models use best text")
  return manifest


def save_model(manifest, started=True, keep_default=False):
  rid = manifest["recipe_id"]
  path = model_manifest_path(rid)
  text = json.dumps(manifest, indent=2) + "\n"
  write_atomic(path, text)
  if started and not keep_default:
    remember_last(manifest)
  return path


def stop_seconds_path(rid):
  return os.path.join(state_dir(), "stops", rid)


def expected_stop_seconds(rid):
  try:
    return float(_read(stop_seconds_path(rid)))
  except ValueError:
    return None


def load_seconds_path(rid):
  return os.path.join(state_dir(), "loads", rid)


def expected_load_seconds(rid, manifest):
  """How long this model's last start took, which the panel's loading bar
  runs against. Every start reads weights cold (stops evict them), so the
  last start predicts the next far better than the setup run did."""
  try:
    return float(_read(load_seconds_path(rid)))
  except ValueError:
    # A first start has no history yet: the catalog's measurement stands in.
    return (manifest.get("observed") or {}).get("load_seconds") or manifest.get("measured_load_seconds")


def error_path(rid):
  return os.path.join(state_dir(), "errors", rid)


def record_error(rid, reason):
  """Keep why a model couldn't start, for the panel to show on its line."""
  write_atomic(error_path(rid), " ".join(str(reason).split()) + "\n")


def clear_error(rid):
  if os.path.exists(error_path(rid)):
    os.unlink(error_path(rid))


class LockBusy(Exception):
  """Another command holds the lock, and the caller said not to wait for it."""


class Lock:
  # A command that holds the lock can run another that takes it (update runs use): only the
  # outermost one locks and unlocks the file.
  held = 0

  def __init__(self, wait=True):
    self.wait = wait

  def __enter__(self):
    Lock.held += 1
    if Lock.held > 1:
      return self
    ensure_dir(state_dir())
    Lock.handle = open(os.path.join(state_dir(), "lock"), "w")
    try:
      fcntl.flock(Lock.handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
      if not self.wait:
        Lock.held -= 1
        Lock.handle.close()
        raise LockBusy() from None
      say("Another omarchy models command is running; waiting for it")
      fcntl.flock(Lock.handle, fcntl.LOCK_EX)
    return self

  def __exit__(self, *exc):
    Lock.held -= 1
    if Lock.held == 0:
      fcntl.flock(Lock.handle, fcntl.LOCK_UN)
      Lock.handle.close()


# A model unit's hooks: the command each runs the engine by, then the engine's subcommand. Units
# an older engine wrote run it through Omarchy's wrapper on the user manager's PATH, which needn't
# hold Omarchy's bin; others name the path of whichever engine wrote them.
UNIT_HOOK_RE = re.compile(r'^(Exec(?:StartPre|StartPost|StopPost)=-?)(?:"(?:[^"\\]|\\.)*"|/usr/bin/env \S+|\S+) (link-worker|status) ', re.M)
# Older engines also ordered model units after graphical-session.target, which forced compositor
# teardown to wait for container stop/removal on logout and shutdown.
LEGACY_SESSION_ORDER_RE = re.compile(r'^After=graphical-session\.target\n?', re.M)
# Older engines set no stop timeout either, see STOP_TIMEOUT_SECONDS. One goes in where render
# writes it, after the start timeout that opens [Service]; a unit that sets its own keeps it,
# whatever its value.
STOP_TIMEOUT_SET_RE = re.compile(r'^TimeoutStopSec\s*=', re.M)
SERVICE_HEAD_RE = re.compile(r'^(\[Service\][ \t]*\n(?:TimeoutStartSec=[^\n]*\n)?)', re.M)


def repair_unit_hooks(wait=True):
  """Points the hooks of every model unit at this engine, drops legacy session ordering that
  serialized shutdown ahead of the compositor, and gives a unit without a stop timeout one. A
  running model keeps its unit as it started; the repaired unit applies from its next start or
  stop. Under the lock, so a unit that use, update or remove is replacing is never written back;
  without wait it raises LockBusy rather than waiting. Returns the models changed."""
  repaired = []
  with Lock(wait=wait):
    for rid in known_models():
      path = quadlet_path(rid)
      text = _read(path)
      if not text:
        continue
      fixed = UNIT_HOOK_RE.sub(lambda match: f"{match[1]}{_quote(ENGINE)} {match[2]} ", text)
      fixed = LEGACY_SESSION_ORDER_RE.sub("", fixed)
      if "\nPull=" not in fixed and "\nImage=" in fixed:
        fixed = re.sub(r"(\nImage=[^\n]+\n)", r"\1Pull=never\n", fixed, count=1)
      service_head = SERVICE_HEAD_RE.search(fixed)
      if service_head:
        service_tail = fixed[service_head.end():].split("\n[", 1)[0]
        if not STOP_TIMEOUT_SET_RE.search(service_tail):
          fixed = (
            fixed[:service_head.end()]
            + f"TimeoutStopSec={STOP_TIMEOUT_SECONDS}s\n"
            + fixed[service_head.end():]
          )
      if fixed != text:
        write_atomic(path, fixed if fixed.endswith("\n") else fixed + "\n")
        repaired.append(rid)
    if repaired:
      systemctl("daemon-reload")
  return repaired


def write_unit_files(rid, container_text):
  ensure_dir(quadlet_dir())
  write_atomic(os.path.join(quadlet_dir(), NETWORK_UNIT), render_network())
  if container_text is None:
    if os.path.exists(quadlet_path(rid)):
      os.unlink(quadlet_path(rid))
  else:
    write_atomic(quadlet_path(rid), container_text)
  systemctl("daemon-reload", check=True)


def start_unit(rid):
  say("Starting the model (waiting until it's loaded and healthy)")
  process = subprocess.Popen(["systemctl", "--user", "start", unit_name(rid)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
  started = time.time()
  while process.poll() is None:
    time.sleep(1)
    elapsed = int(time.time() - started)
    if elapsed and elapsed % 15 == 0:
      say(f"  still loading ({elapsed}s)")
  if process.returncode != 0:
    raise LocalError(f"The model didn't start: {process.stderr.read().strip()}\n{journal_tail(rid)}")
  return time.time() - started


def require_idle_unit(rid):
  if unit_props(rid, "ActiveState").get("ActiveState", "") not in ("", "inactive", "failed"):
    raise LocalError(f"{rid} already has a live unit")


def activate(manifest, recipe, runtime, gpu, key, catalog, profile, replace_running=True):
  """Start a recipe from a resolved manifest. Other models keep running; a
  failure restores this recipe's previous unit, and restarts it if it ran."""
  rid = manifest["recipe_id"]
  previous_text = open(quadlet_path(rid)).read() if os.path.isfile(quadlet_path(rid)) else None
  was_running = unit_active(rid)
  container_text = render_container(rid, recipe, runtime, manifest["variant"], manifest["roles"], gpu, manifest["fileset"])
  if not replace_running:
    require_idle_unit(rid)
  elif was_running:
    say(f"Restarting {rid} with the new setup (its in-flight requests are interrupted)")
    write_status(catalog, profile, {rid: "deactivating"})
    stop_unit(rid)
  clear_error(rid)
  setting_up = replace_running
  try:
    evict_idle_weights(keep=[rid])
    before_ram, before_gpu = check_headroom(manifest["variant"], gpu)
    before_peer = peer_free_gib(manifest)
    if not replace_running:
      require_idle_unit(rid)
    setting_up = True
    write_unit_files(rid, container_text)
    write_pair_setup(manifest)
    systemctl("reset-failed", unit_name(rid))
    write_status(catalog, profile, {rid: "activating"}, pending={rid: manifest})
    load_seconds = start_unit(rid)
    post_start_checks(rid, key, runtime)
  except (LocalError, subprocess.CalledProcessError) as error:
    if not setting_up:
      raise
    stop_unit(rid)
    write_unit_files(rid, previous_text)
    if os.path.exists(pair_setup_path(rid)):
      os.unlink(pair_setup_path(rid))
    write_pair_setup(load_model(rid))
    if replace_running and previous_text is not None and was_running:
      say(f"Restoring the previous setup of {rid}")
      systemctl("start", unit_name(rid))
    short = getattr(error, "short", None) or str(error).splitlines()[0]
    record_error(rid, short)
    write_status(catalog, profile)
    raise LocalError(str(error), short=short)
  after_ram, after_gpu = free_memory(gpu)
  manifest["observed"] = {
    "load_seconds": round(load_seconds, 1),
    "ram_used_gib": ram_used_gib(manifest, before_ram, after_ram, before_peer, peer_free_gib(manifest)),
    "gpu_used_gib": round(before_gpu - after_gpu, 1),
  }
  warm_up(rid, manifest["fileset"], key, runtime, publish=lambda: write_status(catalog, profile))


# ---------------------------------------------------------------- commands


def _lookup_recipe(catalog, target):
  if target not in catalog.recipes:
    refuse_external(target)
    known = ", ".join(sorted(catalog.recipes)) or "none"
    raise LocalError(f"No recipe '{target}' (known: {known})")
  return catalog.recipes[target]


def cmd_use(argv):
  parser = argparse.ArgumentParser(prog="omarchy models use")
  parser.add_argument("target", help="best, or a recipe id")
  parser.add_argument("kind", nargs="?", choices=BEST_USES, help="with best: which recommendation to use")
  parser.add_argument("--ctx", type=int)
  parser.add_argument("--gpu")
  parser.add_argument("--language", help="speech language with use best voice (default: en)")
  parser.add_argument("--seed", help="reuse matching files from this directory before downloading")
  parser.add_argument("--detach", action="store_true", help="set it up in the background; the local models panel shows its progress")
  parser.add_argument("--for-voice", action="store_true", help="reuse an existing setup and keep the agents' default text model selected")
  parser.add_argument("--voice-requested-ms", type=int, help=argparse.SUPPRESS)
  args = parser.parse_args(argv)
  if args.language is not None and (
      args.target != "best" or args.kind != "voice" or not VOICE_LANGUAGE_RE.fullmatch(args.language)):
    parser.error("--language takes a language code and goes with use best voice")
  now_ms = time.time_ns() // 1_000_000
  args.voice_requested_ms = min(args.voice_requested_ms or now_ms, now_ms)
  if args.kind == "voice-brain":
    args.for_voice = True
  catalog = load_catalog()
  profile = machine_profile()
  gpu = choose_gpu(profile, args.gpu) if args.gpu else None
  if args.target == "best" and args.kind is None:
    # Every kind has a best of its own, so best alone asks which.
    say(f"Name the kind of model: omarchy models use best <{'|'.join(BEST_USES)}>")
    for kind, field in BEST_USES.items():
      try:
        say(f"  {kind}: {resolve_best(catalog, profile, gpu, field=field)[0]}")
      except LocalError:
        say(f"  {kind}: none for this machine yet")
    return 2
  if args.kind is not None and args.target != "best":
    raise LocalError(f"A kind goes with best: omarchy models use best {args.kind}")
  if args.target == "best":
    best_ctx = args.ctx if args.kind in ("text", "voice-brain") else None
    rid, variant, skipped, gpu = resolve_best(
      catalog, profile, gpu, best_ctx, field=BEST_USES[args.kind], language=args.language or "en")
    for skipped_id, reason in skipped:
      say(f"Skipping {skipped_id}: {reason}")
    say(f"Best {args.kind} model for this machine ({gpu['family']}, {gpu_memory_label(profile, gpu)}): {rid}")
  else:
    rid = args.target
    recipe = _lookup_recipe(catalog, rid)
    gpu = recipe_gpu(profile, recipe, args.gpu, catalog.runtimes.get(recipe.get("runtime")), args.ctx)
    variant, reason = compatibility(catalog, rid, profile, gpu, args.ctx)
    if variant is None:
      raise LocalError(f"{rid} can't run on this machine: {reason}")
    if recipe.get("experimental"):
      say(f"{rid} is experimental: kept for trying, and not recommended for any machine")
    elif recipe.get("retired"):
      say(f"{rid} is retired: no longer offered or recommended, and kept so a setup of it keeps working")
  if not args.gpu:
    ctx = variant.get("ctx") if args.ctx else None
    gpu = roomiest_card(catalog, rid, profile, gpu, ctx)
    variant, _ = compatibility(catalog, rid, profile, gpu, ctx)
  roomy = variant if args.for_voice else roomy_variant(catalog.recipes[rid], variant, profile, gpu, allow_shorter=args.ctx is None)
  if roomy is not variant:
    context = f" with a {roomy['ctx']:,}-token context" if roomy.get("ctx") != variant.get("ctx") else ""
    say(f"Its largest setup needs {variant['peak_gpu_gib']:g} GiB of GPU memory. "
        f"Using the variant sized for {roomy['peak_gpu_gib']:g} GiB{context}.")
    variant = roomy
  if not args.for_voice and discrete_gpu(gpu) and load_model(rid) is None and variant["peak_gpu_gib"] > (room := vram_room_gib(gpu)):
    # Before the download: a first setup that couldn't start even with every local model stopped.
    raise LocalError(f"{rid} needs {variant['peak_gpu_gib']:g} GiB of GPU memory, and other apps leave {floor_gib(room)} GiB. "
                     "Close the ones using the GPU and try again.", short="Not enough GPU memory")
  measured_load = load_measurement(catalog, catalog.recipes[rid], profile, gpu).get("load_seconds")
  # Before a detached setup leaves this process, so polkit can still ask in the user's session.
  if not args.for_voice:
    raise_gpu_memory(variant, gpu, args.detach)
  if args.detach:
    return detach_use(rid, args, catalog.recipes[rid], measured_load, gpu=gpu, variant=variant)
  # A first setup shows in the panel from now on: waiting for the lock, then
  # downloading, then loading once activate() writes its pending row.
  fresh = load_model(rid) is None
  if fresh and not args.for_voice:
    if installing_idle(rid):
      begin_installing(rid, catalog.recipes[rid], measured_load)
    # The process carrying the setup is the one remove signals, from now on,
    # so a setup waiting for another's lock can be cancelled too. A second use
    # of the same recipe leaves a live owner in place; a detached unit takes
    # over the record its caller wrote.
    owner = (load_installing(rid) or {}).get("pid")
    if not setup_process(owner):
      update_installing(rid, pid=os.getpid())
  try:
    with Lock():
      if args.for_voice:
        if load_model(rid) is not None:
          return _start(argparse.Namespace(recipe=rid, voice_requested_ms=args.voice_requested_ms), catalog, profile)
        require_idle_unit(rid)
        variant, _ = admit_voice_variant(catalog.recipes[rid], variant, profile, gpu, args.ctx)
        require_idle_unit(rid)
        owner = (load_installing(rid) or {}).get("pid")
        if owner != os.getpid() and setup_process(owner):
          raise LocalError(f"{rid} is already being set up")
        begin_installing(rid, catalog.recipes[rid], measured_load)
        fresh = True
      elif fresh and load_model(rid) is None and load_installing(rid) is None:
        # remove cleared its record while it waited: nothing to fetch.
        raise LocalError(f"The setup of {rid} was cancelled")
      if fresh:
        # Whoever holds the lock does the work, so it is the one remove signals:
        # a queued retry takes over from the attempt that failed before it.
        update_installing(rid, pid=os.getpid())
      return _use_setup(rid, variant, args, catalog, profile, gpu, fresh, measured_load)
  except KeyboardInterrupt:
    # A caller still waiting on another's setup leaves that setup's record alone.
    if fresh and load_model(rid) is None and owns_installing(rid):
      clear_installing(rid)
      write_status(catalog, profile)
    raise
  except Exception as error:
    if fresh and load_model(rid) is None and owns_installing(rid):
      fail_installing(rid, getattr(error, "short", None) or (str(error).splitlines() or ["Setup failed"])[0])
    raise


def detach_use(rid, args, recipe, measured_load=None, gpu=None, variant=None):
  """Run the setup as a transient user unit, so it outlives the panel or
  terminal that asked for it; its output goes to the journal."""
  unit = install_unit(rid)
  for_voice = getattr(args, "for_voice", False)
  if systemctl("is-active", "--quiet", unit).returncode == 0:
    say(f"{rid} is already being set up; follow it with: journalctl --user -u {unit} -f")
    return 0
  systemctl("reset-failed", unit)
  if not for_voice and load_model(rid) is None and installing_idle(rid):
    begin_installing(rid, recipe, measured_load)
  entry = ENGINE
  command = ["systemd-run", "--user", "--collect", "--quiet", f"--unit={unit}", f"--description=Set up local model {rid}"]
  # The unit takes these from systemd-run's own environment by name, so the
  # token's value never appears in a process's arguments. The catalog is made
  # absolute: the unit doesn't run from this directory.
  env = dict(os.environ)
  if env.get("OMARCHY_LOCAL_AI_CATALOG"):
    env["OMARCHY_LOCAL_AI_CATALOG"] = os.path.abspath(env["OMARCHY_LOCAL_AI_CATALOG"])
  for name in ("OMARCHY_LOCAL_AI_CATALOG", "HF_TOKEN"):
    if env.get(name):
      command.append(f"--setenv={name}")
  command += [entry, "use", rid]
  if for_voice:
    command.extend(["--for-voice", "--voice-requested-ms", str(args.voice_requested_ms)])
  ctx = args.ctx or (variant.get("ctx") if variant and not for_voice else None)
  if ctx:
    command += ["--ctx", str(ctx)]
  selector = args.gpu or (gpu_selector(gpu) if gpu and gpu.get("family") != "cpu" else None)
  if selector:
    command += ["--gpu", selector]
  if args.seed:
    command += ["--seed", os.path.abspath(args.seed)]
  result = subprocess.run(command, capture_output=True, text=True, env=env)
  if result.returncode != 0:
    reason = (result.stderr.strip().splitlines() or ["systemd-run failed"])[-1]
    if not for_voice and load_model(rid) is None:
      fail_installing(rid, reason)
    raise LocalError(f"Can't start the setup of {rid}: {reason}")
  say(f"Setting up {rid} in the background; the local models panel shows its progress, or follow it with: journalctl --user -u {unit} -f")
  return 0


def _use_setup(rid, variant, args, catalog, profile, gpu, fresh, measured_load=None):
  recipe = catalog.recipes[rid]
  for_voice = getattr(args, "for_voice", False)
  runtime = catalog.runtimes[recipe["runtime"]]
  if runtime.get("tier") == "third-party":
    review = load_review(catalog, runtime)
    say(f"Runtime {recipe['runtime']} is third-party: {review.get('publisher', 'unknown publisher')}, license {review.get('license_url', 'unknown')}")
  if runtime.get("key_on_cmdline"):
    say(f"Warning: runtime {recipe['runtime']} takes its key as a command-line argument, visible in the process list to other local users")
  preflight(runtime, gpu)
  files, roles = build_artifacts(recipe)
  context = f", context {variant['ctx']}" if variant.get("ctx") else ""
  say(f"Recipe {rid}: {len(files)} file(s), {gib(sum(f['size'] for f in files)):.1f} GiB{context}")
  for license_name in sorted({f"{f['repo']} ({f['license']})" for f in files}):
    say(f"  weights: {license_name}")
  # A first setup's download shows on its own row, an update's on the model's (update_progress).
  progress = Progress(rid=rid)
  image_plan = None
  after = 0
  if runtime.get("prepare"):
    after = max(0, prepared_shortfall(rank_dir(rid, fileset_id(files), 0, runtime=runtime), runtime["prepare"]["gib"]))
  has_missing = any(not os.path.isfile(blob_path(record)) for record in files)
  if has_missing:
    image_plan = expected_image_layers(runtime["image"])
    if image_plan:
      progress.expect_image(sum(image_plan.values()))
  if has_missing and image_plan:
    if fresh:
      # Until the manifest exists, removal knows the image from the record.
      update_installing(rid, image=runtime["image"])
    stop_image = threading.Event()
    stop_weights = threading.Event()
    def _pull_image():
      try:
        ensure_image(runtime["image"], progress, expected_layers=image_plan, rid=rid, cancel=stop_image)
      except BaseException:
        stop_weights.set()
        raise
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as image_pool:
      image_future = image_pool.submit(_pull_image)
      try:
        fileset = materialize(rid, files, roles, args.seed, progress, cancel=stop_weights, after=after)
      except _Cancelled:
        # The image pull failed and cancelled the weights download; surface the pull's error.
        image_future.result()
        raise
      except BaseException:
        stop_image.set()
        try:
          image_future.result()
        except BaseException:
          pass
        raise
      image_future.result()
  else:
    fileset = materialize(rid, files, roles, args.seed, progress, after=after)
    if fresh:
      # Until the manifest exists, removal knows the image from the record.
      update_installing(rid, image=runtime["image"])
    ensure_image(runtime["image"], progress, expected_layers=image_plan, rid=rid)
  if fresh:
    # Something else may have taken memory during the download: choose again from the setups that fit now.
    chosen = variant
    variant = voice_variant(recipe, chosen, profile, gpu, args.ctx) if for_voice else roomy_variant(recipe, chosen, profile, gpu)
    if variant is not chosen:
      say(f"Free memory changed during the download: using the variant sized for {variant['peak_gpu_gib'] or variant['peak_ram_gib']:g} GiB")
  key = ensure_key()
  if runtime.get("pair"):
    if not profile.get("pair"):
      raise LocalError(f"{rid} runs across two machines, and no paired machine was found on a ConnectX-7 link")
    say(f"Linked to {profile['pair']['host']} at {profile['pair']['peer']}")
  manifest = {
    "schema": SCHEMA,
    "recipe_id": rid,
    "runtime_id": recipe["runtime"],
    "profile": profile,
    "gpu": gpu["family"],
    "gpu_device": gpu_selector(gpu),
    "variant": variant,
    "recipe": recipe,
    "runtime": runtime,
    "image": runtime["image"],
    "files": files,
    "roles": roles,
    "fileset": fileset,
    "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "measured_load_seconds": measured_load,
  }
  if variant != compatibility(catalog, rid, profile, gpu, variant.get("ctx"))[0]:
    # Set up for the room the card had: kept, so the larger variant isn't offered as an update.
    manifest["variant_for_room"] = True
  if runtime.get("pair"):
    pair_setup(rid, manifest, runtime, profile["pair"])
  elif runtime.get("prepare"):
    prepare_setup(rid, fileset, runtime, gpu)
  _, _, _, skipped = server_invocation(runtime, recipe, variant, roles, rid)
  if skipped:
    say(f"Note: runtime {recipe['runtime']} takes no {', '.join(skipped)} default; clients choose their own")
  # Downloaded is installed: when other models hold the memory it needs,
  # the setup is kept, stopped, and starts later from the panel's play.
  if not unit_active(rid) and load_model(rid) is None:
    try:
      check_headroom(variant, gpu)
    except LocalError as error:
      if for_voice:
        require_idle_unit(rid)
      write_unit_files(rid, render_container(rid, recipe, runtime, variant, roles, gpu, fileset))
      write_pair_setup(manifest)
      clear_error(rid)
      # Its first start runs the checks activate() would have.
      manifest["unchecked"] = True
      path = save_model(manifest, started=False)
      clear_installing(rid)
      prune_filesets(rid, fileset)
      refresh_list_cache(catalog, profile)
      write_status(catalog, profile)
      say("")
      say(f"Installed {rid}, but it can't start now: {error}")
      if error.short == REBOOT_FOR_GPU_MEMORY:
        first = "Reboot, then press"
      elif error.short.startswith(NOT_ENOUGH_MEMORY):
        first = "Stop another model, then press"
      else:
        first = "Then press"
      say(f"{first} play in the local models panel or run: omarchy models start {rid}")
      say(f"Manifest: {path}")
      return 0
  activate(manifest, recipe, runtime, gpu, key, catalog, profile, replace_running=not for_voice)
  previous = load_model(rid)
  path = save_model(manifest, keep_default=for_voice)
  clear_installing(rid)
  prune_filesets(rid, fileset)
  if previous:
    # The model runs by now: weights that can't be deleted wait for the next remove.
    with contextlib.suppress(OSError):
      prune_blobs({blob_path(record) for record in previous["files"]})
    prune_image(previous)
  refresh_list_cache(catalog, profile)
  write_status(catalog, profile)
  say("")
  say(f"Running {rid} at {endpoint(rid)} (model id {rid}, key in {key_path()})")
  say(f"Loaded in {manifest['observed']['load_seconds']:.0f}s, using about {memory_used_gib(manifest):.0f} GiB")
  say(f"Manifest: {path}")
  if manifest_kind(manifest) == "text":
    say(f"Launch an agent against it with: omarchy agent --local-model {rid}")
  return 0


def running_models():
  return {rid for rid in known_models() if unit_active(rid)}


def refresh_list_cache(catalog, profile):
  rows = recipe_listing(catalog, profile, running_models())
  write_list_cache(rows)
  return rows


def cmd_list(argv):
  parser = argparse.ArgumentParser(prog="omarchy models list")
  parser.add_argument("--json", action="store_true")
  parser.add_argument("--experimental", action="store_true", help="also list the experimental models, which are kept for trying by name")
  parser.add_argument("--retired", action="store_true", help="also list the retired models, which are no longer offered")
  args = parser.parse_args(argv)
  profile = machine_profile()
  catalog = load_catalog()
  running = running_models()
  rows = recipe_listing(catalog, profile, running)
  # The panel's cache stays the default listing, whatever this one shows.
  write_list_cache(rows)
  if args.experimental or args.retired:
    rows = recipe_listing(catalog, profile, running, experimental=args.experimental, retired=args.retired)
  if args.json:
    print(json.dumps(rows, indent=2))
    return 0
  try:
    primary = choose_gpu(profile)
  except LocalError:
    primary = profile["gpus"][0] if profile["gpus"] else None
  gpu = primary["family"] if primary else "no GPU"
  # Measured sizes, not the classes recommendations are looked up by, which round up.
  mem_desc = (f"{primary['vram_gib']:.0f} GB VRAM, {profile['ram_gib']:.0f} GB RAM"
              if primary and not primary.get("unified") and primary.get("vram_class") is not None
              else f"{profile['ram_gib'] + _uma_vram_gib(primary):.0f} GB")
  paired = f" · linked to {profile['pair']['host']}" if profile.get("pair") else ""
  say(f"This machine: {gpu}, {mem_desc}, {profile['platform']}{paired}")
  for row in rows:
    marks = [mark for mark, on in (("best", row["best"]), ("experimental", row["experimental"]), ("retired", row["retired"]), ("running", row["active"]), ("installed", row["installed"])) if on]
    tier = f" · third-party ({row['publisher']})" if row["tier"] == "third-party" else ""
    say(f"{'●' if row['available'] else '○'} {row['id']}{' [' + ', '.join(marks) + ']' if marks else ''}")
    say(f"    {row['name']} on {row['runtime']}{tier}")
    if not row["available"]:
      say(f"    unavailable: {row['reason']}")
  return 0


def _unix_ms(value):
  value = (value or "").lstrip("@")
  return int(value) * 1000 if value.isdigit() else None


def start_fit(manifest, profile):
  """Whether a stopped model fits in the memory free right now: (fits, reason).
  Rewritten with every start and stop, the moments free memory changes."""
  variant = manifest["variant"]
  try:
    gpu = manifest_gpu(profile, manifest)
  except LocalError as error:
    return False, error.short
  if gpu.get("issue"):
    return False, gpu["issue"]
  if variant["peak_gpu_gib"] > 0 and variant["peak_gpu_gib"] > gpu["memory_gib"]:
    return False, gpu_short_error(variant, gpu).short
  try:
    check_tiny_only(variant, profile, gpu)
  except LocalError as error:
    return False, error.short
  available, gpu_free = free_memory(gpu)
  uma_free = _uma_vram_free_gib(gpu)
  if _has_headroom(variant, available, gpu_free, uma_free):
    return True, ""
  need = start_needs_gib(variant)
  if available < need:
    return False, f"Needs {need:g} GiB memory (only {available:.1f} GiB free)"
  if gpu_free < variant["peak_gpu_gib"]:
    return False, f"Needs {variant['peak_gpu_gib']:g} GiB GPU memory (only {gpu_free:.1f} GiB free)"
  return False, f"Needs {_host_ram_need_gib(variant, uma_free):g} GiB host RAM (only {available - uma_free:.1f} GiB free)"


def clip_seconds(video, peak_gpu_gib, room_gib):
  """The longest clip in whole seconds, up to the model's own limit, whose peak fits in room_gib of
  GPU memory: the variant's peak is at video.reference_frames, and each frame past it costs
  video.gib_per_frame more. 0 when not even a second fits."""
  fps = video.get("fps", 24)
  longest = 0
  for seconds in range(1, int(video["max_seconds"]) + 1):
    if peak_gpu_gib + (seconds * fps - video["reference_frames"]) * video["gib_per_frame"] <= room_gib:
      longest = seconds
  return longest


def add_clip_lengths(record, catalog, profile, pending=None):
  """Gives each video model the longest clip it can make here now: its GPU's memory less the
  peaks of the other models on that GPU, any of which may be making something at the same time.
  A model on its way down still holds its memory until its unit is gone, and one being set up
  holds it from the start, before its setup is saved. A GPU that shares the machine's RAM is
  bounded by that too: the RAM left once the desktop's reserve and the other models' peaks are
  taken."""
  pending = pending or {}
  manifest_of = lambda rid: pending.get(rid) or load_model(rid)
  def gpu_of(manifest):
    try:
      gpu = manifest_gpu(profile, manifest)
    except LocalError:
      return None
    # A pair's entry is this machine's own GPU, with its memory per node: the same card.
    family = next((single for single, pair in PAIR_FAMILIES.items() if pair == gpu["family"]), gpu["family"])
    return gpu, (family, gpu.get("render_node", ""), gpu.get("sysfs", ""), gpu.get("nvidia_uuid", ""))
  holding = {}
  for rid, model in record["models"].items():
    loaded = rid in pending or model["unit"] in ("active", "activating", "deactivating", "removing")
    manifest = manifest_of(rid) if loaded else None
    found = gpu_of(manifest) if manifest else None
    if found:
      holding[rid] = (found[1], manifest["variant"]["peak_gpu_gib"], manifest["variant"]["peak_ram_gib"])
  for rid, model in record["models"].items():
    recipe = catalog.recipes.get(rid) or {}
    manifest = manifest_of(rid)
    found = gpu_of(manifest) if model.get("kind") == "video" and recipe.get("video") and manifest else None
    if not found:
      continue
    gpu, card = found
    others = {other_id: held for other_id, held in holding.items() if other_id != rid}
    room = gpu["memory_gib"] - sum(peak_gpu for other_card, peak_gpu, _ in others.values() if other_card == card)
    if gpu.get("unified"):
      room = min(room, profile["ram_gib"] + _uma_vram_gib(gpu) - desktop_reserve_gib(profile.get("tiny")) - sum(peak_ram for _, _, peak_ram in others.values()))
    elif gpu.get("vendor") == "nvidia":
      _, gpu_free = free_memory(gpu)
      managed_used = sum(
        gib(held_vram_bytes(cg))
        for mid, (other_card, _, _) in holding.items()
        if other_card == card and (cg := unit_props(mid, "ControlGroup").get("ControlGroup"))
      )
      overhead = max(0.0, gpu["memory_gib"] - gpu_free - managed_used)
      room = max(0.0, room - overhead)
    model["max_seconds"] = clip_seconds(recipe["video"], manifest["variant"]["peak_gpu_gib"], room)


def model_record(rid, manifest, profile):
  props = unit_props(rid, "ActiveState", "SubState", "Result", "InactiveExitTimestamp", "ActiveExitTimestamp", "StateChangeTimestamp")
  unit = props.get("ActiveState", "inactive") or "inactive"
  # A removal in progress outranks the unit's own state, which passes
  # through stopping and stopped on the way.
  removing = _read(removing_path(rid))
  if removing:
    unit = "removing"
  elif unit == "active" and warming(rid):
    unit = "activating"
  recipe = manifest["recipe"]
  vendor = recipe.get("vendor", "")
  observed = manifest.get("observed") or {}
  if observed:
    gpu_used = gpu_used_gib(manifest)
    observed = {
      **observed,
      "ram_used_gib": memory_used_gib(manifest),
      **({"gpu_used_gib": gpu_used} if gpu_used is not None else {}),
    }
  fits, fit_reason = (True, "") if unit in ("active", "activating", "deactivating", "removing") else start_fit(manifest, profile)
  error = _read(error_path(rid))
  # A memory refusal isn't a failure to show: play is greyed out with its
  # reason before a start is even tried.
  if error.startswith(NOT_ENOUGH_MEMORY):
    error = ""
  if not error and unit == "failed":
    error = "Stopped unexpectedly"
  try:
    model_gpu = manifest_gpu(profile, manifest)
  except LocalError:
    model_gpu = {}
  memory_kind = "vram" if (discrete_gpu(model_gpu) and manifest["variant"]["peak_gpu_gib"] > 0) else "ram"
  return {
    # Why the last start failed, shown where the progress bar was.
    "error": error,
    # Whether play can start it now; the panel greys play out when it can't.
    "fits": fits,
    "fit_reason": fit_reason,
    # Whether the other machines on the tailnet can use it.
    "shared": rid in shared_recipes(),
    "recipe": rid,
    # text, image, video or music: rows without it are text models.
    "kind": recipe_kind(recipe),
    **({"voice_languages": recipe.get("voice_languages", ["en"])} if recipe_kind(recipe) == "voice" else {}),
    "memory_kind": memory_kind,
    # An image model that edits by instruction.
    "edit": bool(recipe.get("edit")),
    **({"vocals": bool(recipe.get("vocals", True))} if recipe_kind(recipe) == "music" else {}),
    "name": recipe.get("name", rid),
    "vendor": vendor,
    "runtime": manifest["runtime_id"],
    "image": manifest["image"],
    # Null for an image model, which has no context.
    "ctx": manifest["variant"].get("ctx"),
    "unit": unit,
    "sub_state": props.get("SubState", ""),
    "result": props.get("Result", ""),
    "port": port_for(rid),
    "endpoint": endpoint(rid),
    "observed": observed or None,
    # What the panel's memory bar is a share of: a paired model's machines together.
    "ram_total_gib": nodes_ram_gib(manifest, profile),
    # When the current start or stop began, and how long the last load took:
    # the panel's progress bar measures the one against the other.
    "since_ms": int(os.path.getmtime(removing_path(rid)) * 1000) if removing else _unix_ms(props.get("InactiveExitTimestamp") if unit == "activating" else (props.get("ActiveExitTimestamp") or props.get("StateChangeTimestamp")) if unit == "deactivating" else ""),
    "expected_load_seconds": expected_load_seconds(rid, manifest),
    "expected_stop_seconds": expected_stop_seconds(rid),
    "expected_remove_seconds": float(removing) if removing else None,
  }


def pending_update(manifest, catalog, profile):
  """What setting a model up again would change, now that the catalog has moved on from the one
  it was set up from: its runtime image, its weights, or how its server is run. None when it
  would change nothing, or when the catalog no longer has the recipe or a variant for it here.
  Read from the catalog and the manifest alone, so every status write can afford it."""
  try:
    rid = manifest["recipe_id"]
    recipe = catalog.recipes.get(rid)
    runtime = catalog.runtimes.get((recipe or {}).get("runtime"))
    if not recipe or not runtime:
      return None
    gpu = manifest_gpu(profile, manifest)
    # The context it was set up with stays the user's choice.
    variant, _ = compatibility(catalog, rid, profile, gpu, manifest["variant"].get("ctx"))
    if variant is None:
      return None
    # A variant set up for the room the card had stays while the recipe still lists it.
    if manifest.get("variant_for_room") and manifest["variant"] in recipe.get("variant", []):
      variant = manifest["variant"]
    change = {
      # By digest: an image that only moved to another name is the same image.
      "image": runtime["image"].rpartition("@")[2] != manifest["image"].rpartition("@")[2],
      "weights": recipe.get("artifacts") != manifest["recipe"].get("artifacts"),
      "settings": False,
    }
    if not change["weights"]:
      # The same files in the same roles: the units differ only by how the server is run.
      setup = (manifest["roles"], gpu, manifest["fileset"])
      # A pair's workers are started from its manifest's own pair table, not the unit.
      change["settings"] = (runtime.get("pair") != manifest["runtime"].get("pair")
                            # What starting it asks of the machine's memory.
                            or variant != manifest["variant"]
                            or runtime.get("warmup") != manifest["runtime"].get("warmup")
                            # What the agent overlays are written from, beside the server's own settings.
                            or recipe.get("reasoning_efforts") != manifest["recipe"].get("reasoning_efforts")
                            or render_container(rid, recipe, dict(runtime, image=manifest["image"]), variant, *setup)
                            != render_container(rid, manifest["recipe"], dict(manifest["runtime"], image=manifest["image"]), manifest["variant"], *setup))
  except (LocalError, KeyError, TypeError):
    return None
  if not any(change.values()):
    return None
  # How much it would fetch, once refresh has asked the registry and Hugging Face; null until then.
  sized = update_sizes().get(rid) or {}
  change["download_bytes"] = sized.get("bytes") if sized.get("for") == update_key(manifest, recipe, runtime) else None
  return change


def update_key(manifest, recipe, runtime):
  """What a measured download was measured for: this setup moving to this image and these pins."""
  return hashlib.sha256(json.dumps([manifest["image"], manifest["fileset"], runtime["image"], recipe.get("artifacts")], sort_keys=True).encode()).hexdigest()[:16]


def update_sizes_path():
  return os.path.join(state_dir(), "update-sizes.json")


def update_sizes():
  try:
    with open(update_sizes_path()) as handle:
      sizes = json.load(handle)
    return sizes if isinstance(sizes, dict) else {}
  except (OSError, ValueError):
    return {}


def registry_json(url, accept, timeout=15):
  """A registry's answer, with the anonymous pull token its 401 asks for."""
  headers = {"User-Agent": "omarchy-agent-local", "Accept": accept}
  for _ in range(2):
    try:
      with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as response:
        return json.load(response)
    except urllib.error.HTTPError as error:
      challenge = dict(re.findall(r'(\w+)="([^"]*)"', error.headers.get("WWW-Authenticate", "")))
      if error.code != 401 or "Authorization" in headers or not challenge.get("realm", "").startswith("https://"):
        raise LocalError(f"Can't read {url}: {error}")
      query = urllib.parse.urlencode({key: challenge[key] for key in ("service", "scope") if key in challenge})
      token = http_json(f"{challenge['realm']}?{query}", timeout)
      headers["Authorization"] = f"Bearer {token.get('token') or token.get('access_token')}"
    except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException, ValueError) as error:
      raise LocalError(f"Can't read {url}: {error}")
  raise LocalError(f"Can't read {url}")


IMAGE_MANIFESTS = "application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json, application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json"


def _fetch_image_layers_from(host, repo, digest, image):
  manifest = registry_json(f"https://{host}/v2/{repo}/manifests/{digest}", IMAGE_MANIFESTS)
  if "manifests" in manifest:
    arch = {"x86_64": "amd64", "aarch64": "arm64"}.get(os.uname().machine, os.uname().machine)
    entry = next((m for m in manifest["manifests"] if (m.get("platform") or {}).get("architecture") == arch), None)
    if entry is None:
      raise LocalError(f"{image} has no build for {arch}")
    manifest = registry_json(f"https://{host}/v2/{repo}/manifests/{entry['digest']}", IMAGE_MANIFESTS)
  return {layer["digest"]: int(layer["size"]) for layer in manifest.get("layers", [])}


def image_layers(image):
  """The compressed layers of a pinned image, by digest, trying mirrors before ghcr.io."""
  name, _, digest = image.rpartition("@")
  registry, _, repo = name.partition("/")
  hosts = [*image_mirrors(image), registry]
  last_error = None
  for host in hosts:
    try:
      return _fetch_image_layers_from(host, repo, digest, image)
    except LocalError as error:
      if "has no build for" in str(error):
        raise
      last_error = error
  raise last_error


def update_download_bytes(manifest, recipe, runtime):
  """What an update would fetch: the new image's layers the current one lacks, and the weights
  not in the store yet. Asks the registry and Hugging Face, so only refresh runs it."""
  need = 0
  if runtime["image"].rpartition("@")[2] != manifest["image"].rpartition("@")[2] and subprocess.run(["podman", "image", "exists", runtime["image"]]).returncode != 0:
    layers = image_layers(runtime["image"])
    try:
      have = image_layers(manifest["image"])
    except LocalError:
      have = {}
    need += sum(size for digest, size in layers.items() if digest not in have)
  if recipe.get("artifacts") != manifest["recipe"].get("artifacts"):
    files, _ = build_artifacts(recipe)
    # Destinations sharing a digest share one blob.
    need += sum({blob_path(r): r["size"] for r in files if not os.path.isfile(blob_path(r))}.values())
  return need


def measure_updates(catalog, profile):
  """Size every pending update, for the panel to say before one is started. Each refresh measures
  again, since what an update fetches also depends on what is in the store and among the images
  now: removing another model can take the weights or layers it would have shared. A registry or
  Hugging Face that can't be reached keeps the last size measured for the same update, or none."""
  sizes = update_sizes()
  kept = {}
  for rid in known_models():
    manifest = load_model(rid)
    if not pending_update(manifest, catalog, profile):
      continue
    recipe = catalog.recipes[rid]
    runtime = catalog.runtimes[recipe["runtime"]]
    key = update_key(manifest, recipe, runtime)
    try:
      kept[rid] = {"for": key, "bytes": update_download_bytes(manifest, recipe, runtime)}
    except (LocalError, KeyError, TypeError, ValueError):
      if (sizes.get(rid) or {}).get("for") == key:
        kept[rid] = sizes[rid]
  if kept != sizes:
    write_atomic(update_sizes_path(), json.dumps(kept, indent=2) + "\n")


def update_fields(rid, manifest, catalog, profile):
  """What an update would change (image, weights, settings, and its download once sized), or
  null when the model is current, and whether one is under way."""
  return {"update": pending_update(manifest, catalog, profile), "updating": updating(rid)}


def updating_path(rid):
  return os.path.join(state_dir(), "updating", rid)


def updating(rid):
  """Whether an update of this model is under way: its marker names the process doing it, or
  was left by the caller of a detached update whose unit is doing it."""
  pid = _read(updating_path(rid)).strip()
  if not pid:
    return False
  if pid.isdigit() and setup_process(int(pid)):
    return True
  return systemctl("is-active", "--quiet", install_unit(rid)).returncode == 0


def status_record(catalog, profile):
  models = {rid: model_record(rid, load_model(rid), profile) for rid in known_models()}
  # A model runs as the recipe it was set up from, but its maker's mark
  # follows the catalog, so a recipe that gains a vendor marks the models
  # already set up from it.
  for rid, row in models.items():
    cat = catalog.recipes.get(rid) or {}
    vendor = cat.get("vendor", "")
    if vendor:
      row["vendor"] = vendor
    if recipe_kind(cat) == "music" and "vocals" in cat:
      row["vocals"] = bool(cat["vocals"])
    row.update(update_fields(rid, load_model(rid), catalog, profile))
    # An update under way: how far its download has got, until it's done.
    record = load_installing(rid)
    if record is not None and row["updating"]:
      row["update_progress"] = install_row(rid, record)["install"]
  for rid in installing_models():
    record = load_installing(rid)
    if record is not None and rid not in models:
      row = install_row(rid, record)
      cat = catalog.recipes.get(rid) or {}
      if recipe_kind(cat) == "music" and "vocals" in cat:
        row["vocals"] = bool(cat["vocals"])
      models[rid] = row
  models.update(external_rows())
  vram_fields = {}
  try:
    primary_gpu = choose_gpu(profile)
    if discrete_gpu(primary_gpu) and primary_gpu.get("memory_gib", 0) > 0:
      _, vram_free = free_memory(primary_gpu)
      vram_device = primary_gpu.get("nvidia_uuid") or primary_gpu.get("nvidia_index") or primary_gpu.get("pdev")
      vram_fields = {
        "vram_total_gib": round(primary_gpu["memory_gib"], 1),
        "vram_free_gib": round(vram_free, 1),
        **({"vram_device": str(vram_device)} if vram_device is not None else {}),
      }
  except LocalError:
    pass
  record = {
    "models": models,
    # Why sharing on the tailnet isn't working, for the panel to show.
    "share_error": _read(share_error_path()),
    "last": last_model_id(),
    "ram_total_gib": round(gib(meminfo().get("MemTotal", 0)), 1),
    **vram_fields,
    "best": None,
    "voice_brains": voice_brain_recommendations(catalog, profile),
    # A Spark on the cable: none, available (not set up yet: address, host) or linked (host).
    "link": {"state": "linked", "host": profile["pair"]["host"]} if profile.get("pair") else link_state(),
  }
  try:
    record["best"] = resolve_best(catalog, profile)[0]
  except LocalError:
    pass
  return record


def write_status(catalog, profile, transitions=None, pending=None, publish=True):
  """Rewrite status.json, which the local models panel watches. `transitions` reports
  a start or stop before systemd reaches it, so a click shows at once;
  `pending` describes a model being set up before its manifest is saved.

  Collecting and replacing happen under one lock, so a writer that started
  earlier can't land its older snapshot over a newer one."""
  ensure_dir(state_dir())
  with open(os.path.join(state_dir(), "status.lock"), "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    record = status_record(catalog, profile)
    now = int(time.time() * 1000)
    for rid, manifest in (pending or {}).items():
      previous = load_model(rid) or {}
      record["models"][rid] = model_record(rid, {**manifest, "observed": previous.get("observed")}, profile)
      # The setup being started is the catalog's, and an update stays one while it loads.
      record["models"][rid].update(update_fields(rid, manifest, catalog, profile))
    for rid, unit in (transitions or {}).items():
      if rid in record["models"] and record["models"][rid]["unit"] != "removing":
        record["models"][rid]["unit"] = unit
        record["models"][rid]["since_ms"] = now if unit in ("activating", "deactivating") else None
        if unit == "active":
          record["models"][rid]["error"] = ""
    add_clip_lengths(record, catalog, profile, pending)
    write_atomic(os.path.join(state_dir(), "status.json"), json.dumps(record, indent=2) + "\n")
    # The tailnet sees the same transitions: a shared model's listing is
    # republished with every status write that changes it.
    if publish:
      publish_shares(record, catalog, profile)
      error = _read(share_error_path())
      if error != record["share_error"]:
        record["share_error"] = error
        write_atomic(os.path.join(state_dir(), "status.json"), json.dumps(record, indent=2) + "\n")
    # Every setup, removal, start and refresh passes through here, so pi's
    # extension follows them, under the same lock so an older writer can't put
    # back a model a newer one removed. A failure to write it never fails theirs.
    try:
      sync_pi_extension()
    except OSError:
      pass
    return record


def _nvidia_compute_vram_bytes(pids, device=None):
  if not pids:
    return 0
  wanted = set(pids)
  argv = ["nvidia-smi"]
  if device is not None:
    argv += ["-i", str(device)]
  argv += ["--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"]
  try:
    result = subprocess.run(argv, capture_output=True, text=True, timeout=10)
  except (OSError, subprocess.SubprocessError):
    return 0
  if result.returncode != 0:
    return 0
  total = 0
  for line in result.stdout.splitlines():
    parts = [part.strip() for part in line.split(",")]
    if len(parts) < 2 or parts[0] not in wanted:
      continue
    with contextlib.suppress(ValueError):
      total += int(float(parts[1]) * 2**20)
  return total


def held_bytes(cgroup, cgroup_root="/sys/fs/cgroup", proc="/proc"):
  """What the processes of one cgroup hold now that the machine can't take back: their anonymous
  memory, the GPU memory mapped from system RAM (GTT) that the driver charges to no cgroup,
  counted once per GPU client however many descriptors, or processes forked after opening the
  GPU, share it, and any discrete NVIDIA VRAM held by those processes (a discrete AMD card's VRAM
  is charged as drm-memory-vram, which this leaves out like any VRAM), and the buffers they
  allocated from the system DMA heap, where FastRPC puts an NPU model's weights and caches: pinned
  pages charged to no cgroup, counted once per buffer however many descriptors share it. The file
  cache they read weights through isn't held: the kernel counts it as available, and frees it
  under pressure."""
  base = os.path.join(cgroup_root, cgroup.lstrip("/"))
  held = 0
  for line in _read(os.path.join(base, "memory.stat")).splitlines():
    key, _, value = line.partition(" ")
    if key == "anon" and value.strip().isdigit():
      held += int(value)
  pids = []
  for folder, _, files in os.walk(base):
    if "cgroup.procs" in files:
      pids += [pid for pid in _read(os.path.join(folder, "cgroup.procs")).split() if pid.isdigit()]
  clients = {}
  dma_bufs = {}
  for pid in pids:
    try:
      names = os.listdir(os.path.join(proc, pid, "fdinfo"))
    except OSError:
      continue
    for name in names:
      fields = {}
      for line in _read(os.path.join(proc, pid, "fdinfo", name)).splitlines():
        key, _, value = line.partition(":")
        fields[key] = value.strip()
      if fields.get("exp_name") == "system" and fields.get("size", "").isdigit():
        dma_bufs[fields.get("ino") or (pid, name)] = int(fields["size"])
      client = fields.get("drm-client-id")
      gtt = fields.get("drm-memory-gtt", "").split()
      if client and gtt and gtt[0].isdigit():
        clients[(fields.get("drm-pdev", ""), client)] = int(gtt[0]) * (1024 if gtt[1:] == ["KiB"] else 2**20 if gtt[1:] == ["MiB"] else 1)
  return held + sum(clients.values()) + sum(dma_bufs.values()) + _nvidia_compute_vram_bytes(pids)


def held_vram_bytes(cgroup, cgroup_root="/sys/fs/cgroup", device=None):
  """Discrete NVIDIA VRAM held by the processes of one cgroup."""
  base = os.path.join(cgroup_root, cgroup.lstrip("/"))
  pids = []
  for folder, _, files in os.walk(base):
    if "cgroup.procs" in files:
      pids += [pid for pid in _read(os.path.join(folder, "cgroup.procs")).split() if pid.isdigit()]
  return _nvidia_compute_vram_bytes(pids, device=device)


# What each driver calls a client's VRAM in fdinfo: amdgpu's drm-memory-vram, xe's resident vram0.
FDINFO_VRAM_KEYS = ("drm-memory-vram", "drm-resident-vram0")


def drm_held_vram_bytes(cgroup, pdev, cgroup_root="/sys/fs/cgroup", proc="/proc"):
  """Discrete AMD or Intel VRAM held by the processes of one cgroup on the card at PCI address
  `pdev`, from each GPU client's VRAM in fdinfo, counted once per client however many descriptors
  share it."""
  base = os.path.join(cgroup_root, cgroup.lstrip("/"))
  clients = {}
  for folder, _, files in os.walk(base):
    if "cgroup.procs" not in files:
      continue
    for pid in _read(os.path.join(folder, "cgroup.procs")).split():
      try:
        names = os.listdir(os.path.join(proc, pid, "fdinfo")) if pid.isdigit() else []
      except OSError:
        continue
      for name in names:
        fields = {}
        for line in _read(os.path.join(proc, pid, "fdinfo", name)).splitlines():
          key, _, value = line.partition(":")
          fields[key] = value.strip()
        client = fields.get("drm-client-id")
        vram = next((fields[key] for key in FDINFO_VRAM_KEYS if key in fields), "").split()
        if client and fields.get("drm-pdev") == pdev and vram and vram[0].isdigit():
          clients[client] = int(vram[0]) * (1024 if vram[1:] == ["KiB"] else 2**20 if vram[1:] == ["MiB"] else 1)
  return sum(clients.values())


def gpu_held_vram_bytes(cgroup, gpu):
  """The VRAM one cgroup holds on a discrete GPU, from the driver of its vendor."""
  if gpu.get("vendor") in ("amd", "intel"):
    return drm_held_vram_bytes(cgroup, gpu.get("pdev", ""))
  return held_vram_bytes(cgroup, device=gpu.get("nvidia_uuid") or gpu.get("nvidia_index"))


def cmd_memory(argv):
  """What each running model holds now, in GiB, for the panel's memory bar: observed.ram_used_gib
  is what it took to load, and an idle model may since have let much of that go. On a discrete
  GPU, reports VRAM held so the figure matches the card's VRAM pool."""
  parser = argparse.ArgumentParser(prog="omarchy models memory")
  parser.add_argument("--json", action="store_true")
  args = parser.parse_args(argv)
  profile = machine_profile()
  held = {}
  for rid in known_models():
    props = unit_props(rid, "ActiveState", "ControlGroup")
    if props.get("ActiveState") in ("active", "activating", "reloading") and props.get("ControlGroup"):
      manifest = load_model(rid) or {}
      try:
        gpu = manifest_gpu(profile, manifest)
      except LocalError:
        gpu = {}
      if discrete_gpu(gpu):
        held[rid] = round(gib(gpu_held_vram_bytes(props["ControlGroup"], gpu)), 1)
      else:
        held[rid] = round(gib(held_bytes(props["ControlGroup"])), 1)
  if args.json:
    print(json.dumps(held))
  else:
    for rid, value in held.items():
      say(f"{rid}: {value:.1f} GiB")
  return 0


def cmd_status(argv):
  parser = argparse.ArgumentParser(prog="omarchy models status")
  parser.add_argument("--json", action="store_true")
  parser.add_argument("--write", action="store_true", help=argparse.SUPPRESS)
  parser.add_argument("--started", metavar="RECIPE", help=argparse.SUPPRESS)
  parser.add_argument("--stopped", metavar="RECIPE", help=argparse.SUPPRESS)
  args = parser.parse_args(argv)
  catalog = load_catalog()
  profile = machine_profile()
  if args.write:
    # From the units' hooks, which run before systemd finishes the transition
    # they report, so the outcome is passed in rather than read back.
    transitions = {}
    if args.started and ID_RE.match(args.started):
      clear_error(args.started)
      transitions[args.started] = "active"
    if args.stopped and ID_RE.match(args.stopped):
      result = os.environ.get("SERVICE_RESULT", "success")
      started = _unix_ms(unit_props(args.stopped, "InactiveExitTimestamp").get("InactiveExitTimestamp"))
      if result == "success" or stop_requested(args.stopped, started):
        transitions[args.stopped] = "inactive"
      else:
        record_error(args.stopped, failure_reason(args.stopped, result))
        transitions[args.stopped] = "failed"
    write_status(catalog, profile, transitions)
    return 0
  record = status_record(catalog, profile)
  if args.json:
    print(json.dumps(record, indent=2))
    return 0
  if not record["models"]:
    say("No local model has been set up. Run: omarchy models use best text")
    return 0
  for rid, model in record["models"].items():
    if (model.get("install") or {}).get("phase") == "failed":
      say(f"{rid} ({model['name']}): setup failed: {model['error']}")
      continue
    state = {"active": "running", "activating": "loading", "deactivating": "stopping"}.get(model["unit"], model["unit"])
    say(f"{rid} ({model['name']}) on {model['runtime']}: {state}")
    say(f"  endpoint {model['endpoint']} · model id {rid}" + (f" · context {model['ctx']}" if model["ctx"] else f" · {model['kind']}"))
    if model.get("update"):
      size = f", {gib(model['update']['download_bytes']):.1f} GiB to download" if model["update"].get("download_bytes") else ""
      say(f"  update available ({update_summary(model['update'])}{size}): omarchy models update {rid}")
    if model["unit"] == "failed":
      say(f"  last failure: {model['result']}")
      tail = journal_tail(rid, 5)
      if tail:
        say("  " + tail.replace("\n", "\n  "))
  if record["best"] and record["best"] not in record["models"]:
    say(f"The recommendation for this machine is {record['best']}: omarchy models use best text")
  return 0


def update_summary(change):
  names = {"image": "a new runtime", "weights": "new weights", "settings": "new settings"}
  return ", ".join(text for key, text in names.items() if change.get(key))


def cmd_update(argv):
  """Set a model up again from the catalog, when the catalog has moved on from the one it was set
  up from. The setup is use's: the old one keeps running until the new one has started, files
  that didn't change aren't fetched again, and a model that was stopped is stopped again after."""
  parser = argparse.ArgumentParser(prog="omarchy models update")
  parser.add_argument("recipe", nargs="?", help="the model to update (default: every one with an update)")
  parser.add_argument("--detach", action="store_true", help="update in the background; the local models panel shows it")
  args = parser.parse_args(argv)
  catalog = load_catalog()
  profile = machine_profile()
  targets = [resolve_model(args.recipe)["recipe_id"]] if args.recipe else sorted(known_models())
  pending = {rid: change for rid in targets if (change := pending_update(load_model(rid), catalog, profile))}
  if not pending:
    say(f"{args.recipe} is up to date" if args.recipe else "Every model is up to date")
    return 0
  status = 0
  for rid, change in pending.items():
    say(f"Updating {rid}: {update_summary(change)}")
    if args.detach:
      detach_update(rid, catalog, profile)
      continue
    # Shown as updating from now on, while it waits for another setup too, with
    # its progress from the first moment: waiting, then the download, which
    # use publishes, then the reload, which activate reports as the model's own.
    marker = f"{os.getpid()}\n"
    write_atomic(updating_path(rid), marker)
    if installing_idle(rid):
      begin_installing(rid, (load_model(rid) or {}).get("recipe") or {})
    write_status(catalog, profile)
    try:
      # One locked step with use's own: whether it runs and which model is the default are read
      # once nothing else can start it or set another up, and put back before anything can.
      with Lock():
        manifest = load_model(rid)
        if manifest is None or not pending_update(manifest, catalog, profile):
          say(f"{rid} is up to date")
          continue
        update_installing(rid, pid=os.getpid())
        was_running = unit_active(rid)
        default = _read(os.path.join(state_dir(), "last"))
        ctx = manifest["variant"].get("ctx")
        code = cmd_use([rid, "--gpu", gpu_selector(manifest_gpu(profile, manifest))] + (["--ctx", str(ctx)] if ctx else []))
        if code == 0 and not was_running and unit_active(rid):
          code = cmd_stop([rid])
        # An update is upkeep: the agents' default stays the model the user last started.
        if default and _read(os.path.join(state_dir(), "last")) != default:
          write_atomic(os.path.join(state_dir(), "last"), default + "\n")
        status = status or code
    except LocalError as error:
      # One that can't be updated doesn't keep the others from theirs.
      if args.recipe:
        raise
      say(f"Couldn't update {rid}: {error}")
      status = 1
    finally:
      # Another update of the same model that took the marker over keeps it.
      if _read(updating_path(rid)) == marker.strip():
        os.unlink(updating_path(rid))
        clear_installing(rid)
      write_status(catalog, profile)
  return status


def detach_update(rid, catalog, profile):
  """Run one model's update as the transient user unit a detached setup uses, so it outlives the
  panel that asked for it; its output goes to the journal."""
  unit = install_unit(rid)
  if systemctl("is-active", "--quiet", unit).returncode == 0:
    say(f"{rid} is already being set up; follow it with: journalctl --user -u {unit} -f")
    return
  systemctl("reset-failed", unit)
  # The panel shows it from now on; the unit's own process takes the marker over.
  write_atomic(updating_path(rid), "detached\n")
  if installing_idle(rid):
    begin_installing(rid, (load_model(rid) or {}).get("recipe") or {})
  entry = ENGINE
  command = ["systemd-run", "--user", "--collect", "--quiet", f"--unit={unit}", f"--description=Update local model {rid}"]
  env = dict(os.environ)
  if env.get("OMARCHY_LOCAL_AI_CATALOG"):
    env["OMARCHY_LOCAL_AI_CATALOG"] = os.path.abspath(env["OMARCHY_LOCAL_AI_CATALOG"])
  for name in ("OMARCHY_LOCAL_AI_CATALOG", "HF_TOKEN"):
    if env.get(name):
      command.append(f"--setenv={name}")
  result = subprocess.run(command + [entry, "update", rid], capture_output=True, text=True, env=env)
  if result.returncode != 0:
    try:
      os.unlink(updating_path(rid))
    except OSError:
      pass
    clear_installing(rid)
    raise LocalError(f"Can't start the update of {rid}: {(result.stderr.strip().splitlines() or ['systemd-run failed'])[-1]}")
  write_status(catalog, profile)
  say(f"Updating {rid} in the background; the local models panel shows it, or follow it with: journalctl --user -u {unit} -f")


def cmd_stop(argv):
  parser = argparse.ArgumentParser(prog="omarchy models stop")
  parser.add_argument("recipes", nargs="*", metavar="recipe", help="the models to stop (default: every running one)")
  parser.add_argument("--unless-used", action="store_true", help="leave running a model an app holds or a tailnet machine uses")
  args = parser.parse_args(argv)
  catalog = load_catalog()
  profile = machine_profile()
  targets = list(dict.fromkeys(resolve_model(rid)["recipe_id"] for rid in args.recipes)) if args.recipes else sorted(running_models())
  # A model held stays held through the stop: an app taking a hold meanwhile waits for it.
  held = []
  if args.unless_used:
    kept = [rid for rid in targets if not hold_exclusively(rid, held)]
    targets = [rid for rid in targets if rid not in kept]
    for rid in kept:
      say(f"{rid} is in use; leaving it running")
  if not targets:
    if not args.unless_used:
      say("No local model is running")
    return 0
  # A model takes seconds to let go of its memory; the panel says so meanwhile.
  write_status(catalog, profile, {rid: "deactivating" for rid in targets})
  for rid in targets:
    started = time.time()
    stop_unit(rid)
    # How long this model takes to let go; the panel's stopping bar measures
    # the next stop against it.
    write_atomic(stop_seconds_path(rid), f"{time.time() - started:.1f}\n")
  # Give the memory back whole, not as cached weights the next model has to
  # fight the kernel for.
  evict_idle_weights()
  write_status(catalog, profile)
  say(f"Stopped {', '.join(targets)}")
  return 0


# ---------------------------------------------------------------- holds
#
# An app using a model holds it: `hold` keeps a shared lock on the model's hold file until its
# standard input closes, which it does when the app quits or dies, so a crashed app never keeps
# a model running. The share proxy holds a model the same way for each tailnet request it relays.
# `stop --unless-used` stops only what it can lock exclusively, and what no tailnet machine has
# used lately.


def hold_path(rid):
  return os.path.join(state_dir(), "holds", rid)


def hold_exclusively(rid, handles):
  """Whether nothing uses the model: no app holds it, nor did a tailnet machine lately. The
  exclusive lock that says so is kept in handles until the caller is done."""
  try:
    with open(clients_path()) as file:
      if json.load(file).get("models", {}).get(rid, 0) > 0:
        return False
  except (OSError, ValueError):
    pass
  ensure_dir(os.path.dirname(hold_path(rid)))
  handle = open(hold_path(rid), "a")
  try:
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
  except BlockingIOError:
    handle.close()
    return False
  handles.append(handle)
  return True


@contextlib.contextmanager
def holding(rids):
  ensure_dir(os.path.join(state_dir(), "holds"))
  handles = [open(hold_path(rid), "a") for rid in rids]
  try:
    for handle in handles:
      fcntl.flock(handle, fcntl.LOCK_SH)
    yield
  finally:
    for handle in handles:
      handle.close()


def cmd_hold(argv):
  parser = argparse.ArgumentParser(prog="omarchy models hold", description="Hold models as in use until standard input closes, so stop --unless-used leaves them running")
  parser.add_argument("recipes", nargs="+", metavar="recipe", help="the models to hold")
  args = parser.parse_args(argv)
  with holding([resolve_model(rid)["recipe_id"] for rid in args.recipes]):
    sys.stdin.buffer.read()
  return 0


def cmd_start(argv):
  parser = argparse.ArgumentParser(prog="omarchy models start")
  parser.add_argument("recipe", nargs="?", help="the model to start (default: the last one started)")
  parser.add_argument("--make-room", action="store_true", help="stop running models if needed to free memory")
  args = parser.parse_args(argv)
  catalog = load_catalog()
  profile = machine_profile()
  # Admission is serialized with use and remove: two starts checking the same
  # free memory at once would both pass and together overcommit it.
  with Lock():
    return _start(args, catalog, profile)


def _start(args, catalog, profile):
  manifest = resolve_model(args.recipe)
  rid = manifest["recipe_id"]
  voice_requested_ms = getattr(args, "voice_requested_ms", None)
  if unit_active(rid):
    say(f"{rid} is already running at {endpoint(rid)}")
    return 0
  if voice_requested_ms is not None:
    if unit_props(rid, "ActiveState").get("ActiveState") == "deactivating" or stop_requested(rid, voice_requested_ms):
      raise LocalError(f"{rid} is stopping")
  # Here too, not only at refresh: refresh may be what the old hooks failed to run.
  repair_unit_hooks()
  gpu = manifest_gpu(profile, manifest)
  # Shown as loading from the click on; the memory checks below take seconds.
  clear_error(rid)
  if voice_requested_ms is None:
    with contextlib.suppress(FileNotFoundError):
      os.unlink(stop_requested_path(rid))
  started = time.time()
  requested_ms = voice_requested_ms if voice_requested_ms is not None else started * 1000
  write_status(catalog, profile, {rid: "activating"})
  evict_idle_weights(keep=[rid])
  runtime = manifest.get("runtime") or {}
  variant = manifest["variant"]
  try:
    # Firmware or device access may have changed since setup.
    if gpu.get("issue"):
      raise LocalError(gpu["issue"])
    if voice_requested_ms is not None:
      variant, (before_ram, before_gpu) = admit_voice_variant(manifest["recipe"], variant, profile, gpu, variant.get("ctx"))
      check_tiny_only(variant, profile, gpu)
    else:
      check_tiny_only(variant, profile, gpu)
      if getattr(args, "make_room", False) and make_room(variant, gpu, profile, keep=rid):
        write_status(catalog, profile, {rid: "activating"})
      before_ram, before_gpu = check_headroom(variant, gpu)
    if manifest.get("image"):
      ensure_image(manifest["image"])
    saved_unit = _read(quadlet_path(rid))
    # A firmware update can move the DSP folder without changing the model's setup.
    devices = runtime.get("run", {}).get("devices", [])
    dsp_moved = "fastrpc" in devices and dsp_volume(gpu) not in saved_unit.splitlines()
    voice_setup = "# Running a Voice memory variant\n"
    variant_changed = variant != manifest["variant"]
    if variant_changed or saved_unit.startswith(voice_setup) or dsp_moved:
      require_idle_unit(rid)
      container = render_container(rid, manifest["recipe"], runtime, variant, manifest["roles"], gpu, manifest["fileset"])
      # Keep the live unit's variant for systemd restarts. The next text start restores the saved setup.
      write_unit_files(rid, (voice_setup if variant_changed else "") + container)
    write_pair_setup(dict(manifest, variant=variant))
  except LocalError as error:
    record_error(rid, error.short)
    write_status(catalog, profile)
    raise
  if stop_requested(rid, requested_ms):
    write_status(catalog, profile)
    say(f"{rid} was stopped before it finished loading")
    return 1
  before_peer = peer_free_gib(manifest)
  systemctl("reset-failed", unit_name(rid))
  if voice_requested_ms is not None and stop_requested(rid, requested_ms):
    write_status(catalog, profile)
    say(f"{rid} was stopped before it finished loading")
    return 1
  start_args = ["--job-mode=fail"] if voice_requested_ms is not None else []
  result = systemctl("start", *start_args, unit_name(rid))
  if voice_requested_ms is None:
    remember_last(manifest)
  elif result.returncode == 0 and stop_requested(rid, requested_ms):
    stop_unit(rid)
    write_status(catalog, profile)
    say(f"{rid} was stopped before it finished loading")
    return 1
  if result.returncode != 0 and stop_requested(rid, requested_ms):
    write_status(catalog, profile)
    say(f"{rid} was stopped before it finished loading")
    return 1
  if result.returncode != 0:
    record_error(rid, "Didn't start: omarchy models status shows why")
  else:
    # Timed from the same moment the panel's bar starts from, the click.
    write_atomic(load_seconds_path(rid), f"{time.time() - started:.1f}\n")
    # Still shown as starting while it warms up.
    warm_up(rid, manifest["fileset"], ensure_key(), runtime, publish=lambda: write_status(catalog, profile))
  write_status(catalog, profile)
  if result.returncode != 0:
    raise LocalError(f"{rid} didn't start: {result.stderr.strip()}\n{journal_tail(rid)}")
  if manifest.get("unchecked"):
    try:
      post_start_checks(rid, ensure_key(), runtime)
    except LocalError as error:
      stop_unit(rid)
      record_error(rid, error.short)
      write_status(catalog, profile)
      raise
    manifest.pop("unchecked")
  # The unit only reports started once the model is loaded and healthy, so
  # what memory went since the check is what it holds. A setup saved while
  # memory was busy gets its first measurement here; later starts refresh it.
  after_ram, after_gpu = free_memory(gpu)
  manifest["observed"] = {
    "load_seconds": round(time.time() - started, 1),
    "ram_used_gib": ram_used_gib(manifest, before_ram, after_ram, before_peer, peer_free_gib(manifest)),
    "gpu_used_gib": round(before_gpu - after_gpu, 1),
  }
  write_atomic(model_manifest_path(rid), json.dumps(manifest, indent=2) + "\n")
  write_status(catalog, profile)
  say(f"Started {rid} at {endpoint(rid)}")
  return 0


def _remove_pull_tmp(setting_up):
  pull_tmp = (setting_up or {}).get("pull_tmp")
  if not isinstance(pull_tmp, str) or not re.fullmatch(r"podman-pull-[^/]+", pull_tmp):
    return 0
  path = os.path.join(data_dir(), "staging", pull_tmp)
  if not os.path.isdir(path):
    return 0
  freed = sum(os.path.getsize(os.path.join(r, n)) for r, _, ns in os.walk(path) for n in ns if os.path.isfile(os.path.join(r, n)))
  shutil.rmtree(path, ignore_errors=True)
  return freed


def cmd_remove(argv):
  parser = argparse.ArgumentParser(prog="omarchy models remove")
  target = parser.add_mutually_exclusive_group(required=True)
  target.add_argument("recipe", nargs="?")
  target.add_argument("--switch-voice-language", nargs=2, metavar=("FROM", "TO"),
                      help="remove the old language's voice setups, preserving the new language's assets")
  parser.add_argument("--local-only", action="store_true", help="for a model across two machines: remove it here even if the other can't be reached")
  args = parser.parse_args(argv)
  catalog = load_catalog()
  profile = machine_profile()
  if args.switch_voice_language:
    if args.local_only or not all(VOICE_LANGUAGE_RE.fullmatch(code) for code in args.switch_voice_language):
      parser.error("--switch-voice-language requires two language codes")
    return remove_old_voices(catalog, profile, *args.switch_voice_language)
  rid = args.recipe
  if not ID_RE.match(rid):
    raise LocalError("Not a recipe id")
  if rid in external_models():
    return remove_external(rid)
  setting_up = load_installing(rid)
  if setting_up is not None:
    # Cancel first: the setup holds the lock this removal waits for.
    systemctl("stop", install_unit(rid))
    stop_setup_process(setting_up.get("pid"))
  with Lock():
    manifest = load_model(rid)
    if manifest is None and setting_up is not None:
      # Cancelled while its model loaded: activation starts the unit before
      # the manifest exists, so stop it before its files go.
      stop_unit(rid)
      # Read again: the setup may have reached its image since the first look.
      setting_up = load_installing(rid) or setting_up
      if setting_up.get("pair"):
        pair_remove({"recipe_id": rid, "pair": setting_up["pair"]}, args.local_only)
      else:
        # A prepare step outlives the setup that ran it, and writes into the folder removed next.
        subprocess.run(["podman", "rm", "-f", prepare_name(rid, 0)], capture_output=True)
      clear_installing(rid)
      freed, _ = _remove_files(rid, setting_up.get("image"))
      # Only this setup's half-downloaded files: others resume from theirs.
      for name in setting_up.get("partials") or []:
        if isinstance(name, str) and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", name.removesuffix(".part")):
          path = os.path.join(data_dir(), "staging", name)
          if os.path.exists(path):
            freed += os.path.getsize(path)
            os.unlink(path)
      freed += _remove_pull_tmp(setting_up)
      write_status(catalog, profile)
      refresh_list_cache(catalog, profile)
      say(f"Cancelled the setup of {rid}" + (f", freeing {gib(freed):.1f} GiB" if freed else ""))
      return 0
    remove_model(catalog, profile, rid, manifest, setting_up, args.local_only)
  refresh_list_cache(catalog, profile)
  write_status(catalog, profile)
  return 0


def _voice_matches(recipe, language):
  base, _, region = language.partition("-")
  codes = recipe.get("voice_languages", ["en"])
  return (language in codes or base in codes
          or (not region and any(code.startswith(base + "-") for code in codes)))


def remove_old_voices(catalog, profile, previous, language):
  with Lock(), contextlib.ExitStack() as stack:
    targets = {}
    shared = shared_recipes()
    handles = []
    voices = {rid: manifest for rid in known_models()
              if manifest_kind(manifest := load_model(rid)) == "voice"}
    has_replacement = any(_voice_matches(manifest["recipe"], language) for manifest in voices.values())
    for rid, manifest in voices.items():
      recipe = manifest["recipe"]
      if not _voice_matches(recipe, previous) or _voice_matches(recipe, language):
        continue
      if _voice_matches(recipe, "en") and not has_replacement:
        say(f"Keeping {rid} as an English fallback until a voice for {language} is installed")
        continue
      if unit_active(rid):
        raise LocalError(f"{rid} is running. Stop it with 'omarchy models stop {rid}' before switching the Voice language.")
      if rid in shared or not hold_exclusively(rid, handles):
        raise LocalError(f"{rid} is shared or in use. Stop using or sharing it before switching the Voice language.")
      stack.callback(handles[-1].close)
      targets[rid] = manifest
    if not targets:
      return 0

    keep_blobs, keep_images = set(), set()
    try:
      next_rid, _, _, _ = resolve_best(catalog, profile, field="voice", language=language)
    except LocalError:
      next_rid = None
    if next_rid:
      # Use the installed catalog's pins even when the next voice has not been set up.
      recipe = catalog.recipes[next_rid]
      files, _ = build_artifacts(recipe, lock=load_weight_lock(catalog.root), allow_hf=False)
      keep_blobs = {blob_path(record) for record in files}
      keep_images.add(catalog.runtimes[recipe["runtime"]]["image"])
    for rid, manifest in targets.items():
      remove_model(catalog, profile, rid, manifest, keep_blobs=keep_blobs, keep_images=keep_images)
  refresh_list_cache(catalog, profile)
  write_status(catalog, profile)
  return 0


def remove_model(catalog, profile, rid, manifest, setting_up=None, local_only=False, *,
                 keep_blobs=None, keep_images=()):
  running = unit_active(rid)
  size_gib = gib(sum(record.get("size", 0) for record in (manifest or {}).get("files", [])))
  # The marker outlasts the stop hook, which would otherwise report the model as stopped.
  expected = (expected_stop_seconds(rid) or 10 if running else 0) + size_gib * removal_rate()
  if manifest:
    write_atomic(removing_path(rid), f"{expected:.1f}\n")
    write_status(catalog, profile)
  started = time.time()
  try:
    if running:
      say(f"Stopping {rid}")
      stopped = stop_unit(rid)
      if stopped.returncode != 0:
        raise LocalError(f"Couldn't stop {rid}: {stopped.stderr.strip()}")
    deleting = time.time()
    if manifest:
      pair_remove(manifest, local_only)
    result = _remove_files(rid, keep_blobs=keep_blobs, keep_images=keep_images)
    # Clear setup state before unlinking the manifest so status cannot show a ghost install.
    _remove_pull_tmp(load_installing(rid) or setting_up)
    clear_installing(rid)
    if size_gib > 1:
      write_atomic(os.path.join(state_dir(), "removal_rate"), f"{(time.time() - deleting) / size_gib:.4f}\n")
    if os.path.exists(model_manifest_path(rid)):
      os.unlink(model_manifest_path(rid))
    if rid in shared_recipes():
      save_shares(set(shared_recipes()) - {rid})
  finally:
    if os.path.exists(removing_path(rid)):
      os.unlink(removing_path(rid))
      write_status(catalog, profile)
  freed, images = result
  say(f"Removed {rid} in {time.time() - started:.0f}s: {freed:,} bytes of weights freed" + (f", {len(images)} image(s)" if images else ""))


def removing_path(rid):
  return os.path.join(state_dir(), "removing", rid)


def setup_process(pid, commands=("use", "update")):
  """Whether `pid` is this process or another of the engine's, setting a model up: a crash or
  reboot leaves pids behind that other programs reuse."""
  if pid == os.getpid():
    return True
  cmdline = _read(f"/proc/{pid}/cmdline").split("\0")
  return any(command in cmdline for command in commands) and any(part.endswith(("omarchy-local-ai", "agent_local.py")) for part in cmdline)


def stop_setup_process(pid):
  """A setup run from a terminal, which has no unit to stop: ends it if the
  pid still belongs to this engine's use command."""
  if not isinstance(pid, int) or pid <= 1 or pid == os.getpid() or not setup_process(pid, ("use",)):
    return
  try:
    os.kill(pid, signal.SIGTERM)
  except OSError:
    return
  for _ in range(100):
    if not os.path.exists(f"/proc/{pid}"):
      return
    time.sleep(0.1)


# ---------------------------------------------------------------- setups in progress
#
# A setup has no manifest until its model first starts, so the panel learns of it
# from its installing record: what is being fetched, how far along and how fast,
# or why it failed. The record goes once the manifest exists; a failed one stays
# until `remove` dismisses it.

INSTALL_PHASES = ("waiting", "downloading", "failed")


def installing_path(rid):
  return os.path.join(state_dir(), "installing", f"{rid}.json")


def install_unit(rid):
  """The transient unit a detached setup runs in."""
  return f"omarchy-agent-local-use-{rid}.service"


def load_installing(rid):
  """The record of a setup, read as failed when a crash or reboot ended it: its process is gone, and
  so is the unit of a detached one. A retry resumes its partial files, and `remove` drops them."""
  try:
    with open(installing_path(rid)) as handle:
      record = json.load(handle)
  except (OSError, ValueError):
    return None
  if not isinstance(record, dict) or record.get("phase") not in INSTALL_PHASES:
    return None
  if (record["phase"] != "failed" and not setup_process(record.get("pid"))
      and systemctl("is-active", "--quiet", install_unit(rid)).returncode != 0):
    record.update(phase="failed", rate_bytes_s=0, error="Download interrupted")
  return record


def installing_models():
  folder = os.path.join(state_dir(), "installing")
  try:
    names = sorted(os.listdir(folder))
  except OSError:
    return []
  return [name[:-5] for name in names if name.endswith(".json") and ID_RE.match(name[:-5])]


_INSTALLING_LOCK = threading.Lock()


def begin_installing(rid, recipe, load_seconds=None):
  """`load_seconds` is how long the catalog measured its start: the panel gives the
  download and the load that follows their shares of one bar from it."""
  kind = recipe_kind(recipe)
  record = {"name": recipe.get("name", rid), "kind": kind, "vendor": recipe.get("vendor", ""),
            **({"vocals": bool(recipe.get("vocals", True))} if kind == "music" else {}),
            "phase": "waiting", "done_bytes": 0, "total_bytes": 0, "rate_bytes_s": 0,
            "since_ms": int(time.time() * 1000), "error": "", "expected_load_seconds": load_seconds, "pid": os.getpid()}
  with _INSTALLING_LOCK:
    # What the attempt before it left behind, for `remove` to find if this one fails early.
    previous = load_installing(rid) or {}
    _remove_pull_tmp(previous)
    record.update({key: previous[key] for key in ("partials", "image", "pair") if key in previous})
    write_atomic(installing_path(rid), json.dumps(record) + "\n")
    publish_installing(rid, record)
  return record


def update_installing(rid, **fields):
  with _INSTALLING_LOCK:
    record = load_installing(rid)
    if record is None:
      return
    record.update(fields)
    write_atomic(installing_path(rid), json.dumps(record) + "\n")
    publish_installing(rid, record)


def owns_installing(rid):
  return (load_installing(rid) or {}).get("pid") == os.getpid()


def installing_idle(rid):
  """No setup of this recipe is under way: none listed, or only one that failed,
  which a new attempt replaces rather than inheriting its error and start."""
  record = load_installing(rid)
  return record is None or record.get("phase") == "failed"


def fail_installing(rid, reason):
  update_installing(rid, phase="failed", rate_bytes_s=0, error=reason)


def clear_installing(rid):
  with _INSTALLING_LOCK:
    if os.path.exists(installing_path(rid)):
      os.unlink(installing_path(rid))


def install_row(rid, record):
  """A setup in progress, shaped like an installed model's row so the panel
  places it the same way; `install` carries what its progress bar shows."""
  return {
    "error": record.get("error", ""),
    "fits": True,
    "fit_reason": "",
    "recipe": rid,
    "kind": record.get("kind", "text"),
    **({"vocals": bool(record.get("vocals", True))} if record.get("kind") == "music" else {}),
    "name": record.get("name", rid),
    "vendor": record.get("vendor", ""),
    "runtime": "",
    "image": "",
    "ctx": None,
    "unit": "installing",
    "sub_state": "",
    "result": "",
    "port": None,
    "endpoint": "",
    "observed": None,
    "since_ms": record.get("since_ms"),
    "expected_load_seconds": record.get("expected_load_seconds"),
    "expected_stop_seconds": None,
    "expected_remove_seconds": None,
    "install": {key: record.get(key, 0) for key in ("phase", "done_bytes", "total_bytes", "rate_bytes_s")},
  }


def publish_installing(rid, record):
  """Rewrite only this setup's row: progress lands twice a second, and the full
  status a write_status collects asks systemd about every model."""
  ensure_dir(state_dir())
  path = os.path.join(state_dir(), "status.json")
  with open(os.path.join(state_dir(), "status.lock"), "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    try:
      with open(path) as handle:
        status = json.load(handle)
    except (OSError, ValueError):
      status = None
    if not isinstance(status, dict) or not isinstance(status.get("models"), dict):
      status = {"models": {}, "last": None, "ram_total_gib": round(gib(meminfo().get("MemTotal", 0)), 1), "best": None}
    # An installed model keeps its own row: an update's progress rides on it.
    row = status["models"].get(rid)
    if row and row.get("unit", "installing") != "installing":
      row["update_progress"] = install_row(rid, record)["install"]
    else:
      status["models"][rid] = install_row(rid, record)
    write_atomic(path, json.dumps(status, indent=2) + "\n")


def removal_rate():
  """Seconds per GiB the last removal took, deleting weights and image."""
  try:
    return float(_read(os.path.join(state_dir(), "removal_rate")))
  except ValueError:
    return 0.1


def _remove_files(rid, setup_image=None, *, keep_blobs=None, keep_images=()):
  write_unit_files(rid, None)
  for path in (error_path(rid), stop_seconds_path(rid), load_seconds_path(rid)):
    if os.path.exists(path):
      os.unlink(path)
  if _read(os.path.join(state_dir(), "last")) == rid:
    os.unlink(os.path.join(state_dir(), "last"))
  ports = load_ports()
  if ports.pop(rid, None) is not None:
    write_atomic(ports_path(), json.dumps(ports, indent=2, sort_keys=True) + "\n")
  manifest = load_model(rid)
  survivors = [load_model(other) or {} for other in known_models() if other != rid]
  candidates = None
  if keep_blobs is not None:
    referenced = {blob_path(record) for other in survivors for record in other.get("files", [])}
    candidates = {blob_path(record) for record in manifest["files"]} - keep_blobs - referenced
  removed_images = {manifest["image"]} if manifest else set()
  if isinstance(setup_image, str) and IMAGE_RE.match(setup_image):
    removed_images.add(setup_image)
  model_dir = os.path.join(data_dir(), "models", rid)
  if os.path.isdir(model_dir):
    shutil.rmtree(model_dir)
  freed = prune_blobs(candidates)
  kept_images = {other.get("image") for other in survivors}.union(keep_images)
  images = []
  for image in sorted(removed_images - kept_images):
    if subprocess.run(["podman", "rmi", image], capture_output=True).returncode == 0:
      images.append(image)
  return freed, images


def prune_blobs(candidates):
  """Drop the weights no file set links any more, of `candidates`, or of them all with None."""
  freed = 0
  # A blob stays only while another recipe's files link it. A link from
  # outside the store, like the --seed copy it was set up from, isn't a
  # reason to keep it, though dropping it frees no space.
  used = set()
  for directory, _, names in os.walk(os.path.join(data_dir(), "models")):
    for name in names:
      try:
        info = os.stat(os.path.join(directory, name))
      except FileNotFoundError:
        continue  # a link that resolves only inside a container, like a served model folder's
      used.add((info.st_dev, info.st_ino))
  for directory, _, names in os.walk(os.path.join(data_dir(), "blobs")):
    for name in names:
      path = os.path.join(directory, name)
      if candidates is not None and path not in candidates:
        continue
      info = os.stat(path)
      if (info.st_dev, info.st_ino) in used:
        continue
      if info.st_nlink == 1:
        freed += info.st_size
      os.unlink(path)
  return freed


def cmd_profile(argv):
  parser = argparse.ArgumentParser(prog="omarchy models profile")
  parser.add_argument("--json", action="store_true", help="print the machine profile as JSON (the default)")
  parser.parse_args(argv)
  profile = machine_profile()
  print(json.dumps(profile, indent=2))
  return 0


def cmd_refresh(argv):
  parser = argparse.ArgumentParser(prog="omarchy models refresh")
  parser.add_argument("--quiet", action="store_true")
  args = parser.parse_args(argv)
  catalog = load_catalog()
  profile = machine_profile()
  # Not while a setup, update or removal holds the lock, which can be for a long download: the
  # next refresh or start repairs them.
  with contextlib.suppress(LockBusy):
    repair_unit_hooks(wait=False)
  link_probe(profile)
  refresh_list_cache(catalog, profile)
  # The updates show first, their download sizes once the registry and Hugging Face have answered.
  write_status(catalog, profile)
  before = _read(update_sizes_path())
  measure_updates(catalog, profile)
  if _read(update_sizes_path()) != before:
    write_status(catalog, profile)
  if not args.quiet:
    say("Refreshed what fits this machine")
  return 0


def cmd_validate(argv):
  parser = argparse.ArgumentParser(prog="omarchy models validate")
  parser.add_argument("catalog_dir")
  parser.add_argument("--online", action="store_true", help="also check every Hugging Face file and recipe license")
  args = parser.parse_args(argv)
  catalog = load_catalog_dir(args.catalog_dir)
  errors = catalog.errors()
  if args.online and not errors:
    cache = {}
    declared_licenses = {}
    lock = load_weight_lock(args.catalog_dir)
    for rid, recipe in catalog.recipes.items():
      try:
        live_files, _ = build_artifacts(recipe, cache, lock={})
        if lock:
          locked_files, _ = build_artifacts(recipe, {}, lock=lock, allow_hf=False)
          live_by_dest = {f["dest"]: f for f in live_files}
          locked_by_dest = {f["dest"]: f for f in locked_files}
          if set(live_by_dest) != set(locked_by_dest):
            errors.append(f"recipes/{rid}: weights.lock.json file list differs from Hugging Face; run `omarchy-local-ai lock .`")
          else:
            for dest, lf in live_by_dest.items():
              kf = locked_by_dest[dest]
              if lf["size"] != kf["size"] or (lf.get("sha256") and lf["sha256"] != kf.get("sha256")) or (lf.get("git_oid") and lf["git_oid"] != kf.get("git_oid")) or not kf.get("sha256"):
                errors.append(f"recipes/{rid}: weights.lock.json stale for {dest}; run `omarchy-local-ai lock .`")
      except LocalError as error:
        errors.append(f"recipes/{rid}: {error}")
      for artifact in recipe["artifacts"]:
        repo, revision = artifact["repo"], artifact["revision"]
        pin = (repo, revision)
        if pin not in declared_licenses:
          info = http_json(f"https://huggingface.co/api/models/{repo}/revision/{revision}")
          declared_licenses[pin] = (info.get("cardData") or {}).get("license")
        declared = declared_licenses[pin]
        if declared and not artifact["license"].startswith(str(declared)):
          errors.append(f"recipes/{rid}: {repo} declares license '{declared}', recipe says '{artifact['license']}'")
  for error in errors:
    print(error)
  if errors:
    return 1
  say(f"Catalog valid: {len(catalog.recipes)} recipe(s), {len(catalog.runtimes)} runtime(s)")
  return 0


# ---------------------------------------------------------------- models run outside Omarchy
#
# A model server the user runs themselves (vLLM, Ollama, LM Studio and the like, as a process
# or in a container) can be added beside the recipes. `discover` finds the ones running here,
# `add` keeps one in external.json, and from then on it's a row in status.json like any other,
# served by the share proxy with this machine's key and its own id as the model name. The proxy
# turns both into what the server behind it expects, so agents, apps and paired machines use it
# as they use a recipe. Omarchy never starts, stops or changes the server.
#
# Discovery goes by evidence: a port is only asked anything when its process or its container is
# a known model runtime. Everything else listening here is left alone.

# No recipe may start with it, so the two never share an id.
EXTERNAL_PREFIX = "ext-"
DISCOVERED_SCHEMA = 1
PROBE_TIMEOUT = 2
PROBE_MAX_MODELS = 64
# What agents are told a server's context is when it doesn't say.
EXTERNAL_DEFAULT_CTX = 32768
# No text model of Omarchy's own runs with less: an agent's tools and instructions can fill 8K alone.
AGENT_CTX = 32768
# Images travel inside a request, so it can be large, but it's held whole to be rewritten.
EXTERNAL_BODY_MAX = 64 << 20
EXTERNAL_HEADERS = ("accept", "content-type", "user-agent")
# Servers with a library of models, loaded as they're asked for: the server is the news, not each model.
LIBRARY_RUNTIMES = ("ollama", "lm-studio", "localai", "jan")

# Each runtime: its name, the port it listens on unless told otherwise, the programs or Python
# modules it runs as, its container images, and what it calls itself in /v1/models. The id is
# also the icon the desktop draws.
RUNTIMES = {
  "ollama": ("Ollama", 11434, r"ollama", r"ollama", ("library", "ollama")),
  "lm-studio": ("LM Studio", 1234, r"llmster|lm[ -]?studio.*", r"lm-?studio|llmster", ("organization_owner", "lmstudio")),
  "llama-cpp": ("llama.cpp", 8080, r"llama-server|llama_cpp\.server(\..*)?|llamafile|.*\.llamafile", r"llama[.-]?cpp([.-](server|full))?|llama-server", ("llamacpp", "llama.cpp")),
  "vllm": ("vLLM", 8000, r"vllm([.:].*)?", r"vllm(-(openai|dev|nightly))?", ("vllm",)),
  "sglang": ("SGLang", 30000, r"sglang([.:_].*)?", r"sglang(-dev)?", ("sglang",)),
  "tensorfold": ("TensorFold", 8000, r"tensorfold([.-](native|serve|server))?", r"tensorfold(-(native|server))?", ("tensorfold",)),
  "localai": ("LocalAI", 8080, r"local-?ai", r"local-?ai", ("localai",)),
  "koboldcpp": ("KoboldCpp", 5001, r"koboldcpp.*", r"koboldcpp", ("koboldcpp",)),
  "jan": ("Jan", 1337, r"jan(-desktop)?", r"jan", ("jan",)),
}
# Builds of an image for one kind of hardware.
IMAGE_BUILD_RE = re.compile(r"([.-](cuda\w*|cu\d+|rocm\w*|vulkan|intel|cpu|gpu|arm64|aarch64|amd64|x86[_-]64))+$", re.I)
GENERIC_RUNTIME = "openai"
GENERIC_NAME = "OpenAI-compatible server"
INTERPRETER_RE = re.compile(r"(python[\d.]*|node)$")
# Models no agent can talk to, by the names they go by where a server doesn't say.
NOT_CHAT_RE = re.compile(r"(^|[^a-z])(embed\w*|rerank\w*|sentence-transformers?|minilm|bge|whisper|tts)([^a-z]|$)", re.I)


def external_path():
  return os.path.join(config_dir(), "external.json")


def external_key_path(rid):
  return os.path.join(config_dir(), "external", f"{rid}.key")


def discovered_path():
  return os.path.join(state_dir(), "discovered.json")


def external_models():
  """The models added from servers Omarchy doesn't run: id -> record."""
  try:
    with open(external_path()) as handle:
      models = json.load(handle)["models"]
    return {rid: record for rid, record in sorted(models.items())
            if rid.startswith(EXTERNAL_PREFIX) and ID_RE.match(rid) and isinstance(record["host"], str) and isinstance(record["port"], int)
            and isinstance(record["base"], str) and isinstance(record["model"], str)}
  except (OSError, ValueError, KeyError, TypeError, AttributeError):
    return {}


@contextlib.contextmanager
def external_lock():
  ensure_dir(state_dir())
  with open(os.path.join(state_dir(), "external.lock"), "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    yield


def save_external(models):
  write_atomic(external_path(), json.dumps({"schema": DISCOVERED_SCHEMA, "models": models}, indent=2, sort_keys=True) + "\n")


def load_discovered():
  try:
    with open(discovered_path()) as handle:
      found = json.load(handle)
    if isinstance(found, dict) and isinstance(found.get("models"), dict):
      return found
  except (OSError, ValueError):
    pass
  return {"models": {}, "up": [], "seen": []}


def runtime_name(runtime):
  return RUNTIMES[runtime][0] if runtime in RUNTIMES else GENERIC_NAME


def command_runtime(argv):
  """The model runtime a command line is, or None. Only the program itself counts, seen through
  Python or Node, so a runtime's name among some other program's arguments doesn't. What wraps a
  server (a shell, uv, an init) has the server as a process of its own."""
  # A process that renamed itself has its whole line in the first argument.
  args = [arg for arg in (argv[0].split() if len(argv) == 1 else argv) if arg]
  if args and INTERPRETER_RE.fullmatch(os.path.basename(args[0])):
    args = args[1:]
    while args and args[0].startswith("-"):
      if args[0] == "-m":
        args = args[1:]
        break
      if args[0] in ("-c", "-e", "-p", "--eval", "--print"):
        return None
      args = args[2 if args[0] in ("-W", "-X", "-r", "--require", "--import") else 1:]
  if not args:
    return None
  # One that serves a model from an Omarchy package is part of Omarchy, as Omi's for quick
  # commands is: it has a port and key of its own each time Omi opens.
  if any(re.match(r"(-m|--model)[= ]/usr/share/omarchy", " ".join(pair)) for pair in zip(args[1:], args[2:] + [""])):
    return None
  # Ollama's own workers answer to it, not to anyone else.
  if os.path.basename(args[0]) == "ollama" and args[1:2] != ["serve"]:
    return None
  program = os.path.basename(args[0]).removesuffix(".py")
  return next((runtime for runtime, (_, _, command, _, _) in RUNTIMES.items() if re.fullmatch(command, program, re.I)), None)


def image_runtime(image):
  """The model runtime a container image is, by its repository's own name: never by its registry,
  owner or tag."""
  name = IMAGE_BUILD_RE.sub("", str(image or "").split("@")[0].rpartition("/")[2].split(":")[0])
  return next((runtime for runtime, (_, _, _, pattern, _) in RUNTIMES.items() if re.fullmatch(pattern, name, re.I)), None)


def declared_port(argv, runtime):
  """The port a runtime's command line asks for, else the one it uses by default."""
  for index, arg in enumerate(argv):
    flag, _, value = arg.partition("=")
    if flag in ("--port", "-p"):
      value = value or (argv[index + 1] if index + 1 < len(argv) else "")
      if value.isdigit():
        return int(value)
  return RUNTIMES[runtime][1]


def listening_sockets(proc="/proc"):
  """Every TCP listener here: {host, port, uid, inode, any, six, both}, a wildcard address as
  this machine's own loopback."""
  sockets = []
  for name, family in (("tcp", socket.AF_INET), ("tcp6", socket.AF_INET6)):
    for line in _read(os.path.join(proc, "net", name)).splitlines()[1:]:
      fields = line.split()
      if len(fields) < 10 or fields[3] != "0A":
        continue
      raw, _, port = fields[1].partition(":")
      # Each 32-bit word is printed in the machine's own byte order.
      packed = b"".join(int(raw[i:i + 8], 16).to_bytes(4, sys.byteorder) for i in range(0, len(raw), 8))
      address = ipaddress.ip_address(socket.inet_ntop(family, packed))
      address = getattr(address, "ipv4_mapped", None) or address
      loopback = "127.0.0.1" if family == socket.AF_INET else "::1"
      sockets.append({"host": loopback if address.is_unspecified else str(address), "port": int(port, 16),
                      "uid": int(fields[7]), "inode": fields[9], "any": address.is_unspecified, "six": address.version == 6, "both": False})
  # An IPv6 wildcard mostly takes IPv4 too, but not where something else has that port on IPv4.
  taken = {row["port"] for row in sockets if not row["six"]}
  for row in sockets:
    row["both"] = row["any"] and row["six"] and row["port"] not in taken
  return sockets


def runtime_processes(proc="/proc"):
  """The model runtimes running here, who runs which container engine, and the ports Docker
  publishes: ([{pid, uid, runtime, argv, contained}], {engine: uids}, [(address here, port here,
  container's address, its port)]). One started by another, as Jan starts llama-server, is left
  out: it's that one's worker, on a port and key of its own making that go with the model it has
  loaded. What's to be used is the address the other serves at."""
  commands, parents, uids, programs = {}, {}, {}, {}
  for pid in filter(str.isdigit, os.listdir(proc)):
    try:
      with open(os.path.join(proc, pid, "cmdline"), "rb") as handle:
        argv = handle.read().decode(errors="replace").rstrip("\0").split("\0")
      with open(os.path.join(proc, pid, "stat")) as handle:
        parents[pid] = handle.read().rpartition(")")[2].split()[1]
      uids[pid] = os.stat(os.path.join(proc, pid)).st_uid
    except (OSError, IndexError):
      continue
    if argv[0]:
      commands[pid] = argv
      programs.setdefault(os.path.basename(argv[0].split()[0] if len(argv) == 1 else argv[0]), []).append(pid)
  found = {pid: runtime for pid, argv in commands.items() if (runtime := command_runtime(argv))}

  def owned(pid):
    parent, seen = parents.get(pid), set()
    while parent and parent not in seen:
      if parent in found and found[parent] != found[pid]:
        return True
      seen.add(parent)
      parent = parents.get(parent)
    return False

  rows = [{"pid": pid, "uid": uids[pid], "runtime": runtime, "argv": commands[pid],
           "contained": "podman" if "libpod" in (cgroup := _read(os.path.join(proc, pid, "cgroup"))) else "docker" if re.search(r"docker|containerd|kubepods", cgroup) else ""}
          for pid, runtime in found.items() if not owned(pid)]
  proxies = []
  for pid in programs.get("docker-proxy", []):
    flags = dict(zip(commands[pid][1::2], commands[pid][2::2]))
    if flags.get("-proto") == "tcp" and str(flags.get("-host-port")).isdigit() and str(flags.get("-container-port")).isdigit():
      proxies.append((flags.get("-host-ip"), int(flags["-host-port"]), flags.get("-container-ip"), int(flags["-container-port"])))
  engines = {name: {uids[pid] for pid in programs.get(name, [])} for name in ("dockerd", "conmon")}
  return rows, engines, proxies


def socket_inodes(pid, proc="/proc"):
  """The sockets a process holds open, or None when that's not ours to read."""
  folder = os.path.join(proc, pid, "fd")
  try:
    names = os.listdir(folder)
  except OSError:
    return None
  inodes = set()
  for name in names:
    with contextlib.suppress(OSError):
      target = os.readlink(os.path.join(folder, name))
      if target.startswith("socket:["):
        inodes.add(target[8:-1])
  return inodes


def published_sockets(sockets, ports, port):
  """The listeners a container's server is published at: of its [(address here, port here, its
  port)], the one leading to the port the server uses, or its only one."""
  chosen = [(host, here) for host, here, there in ports if there == port]
  if not chosen and len({there for _, _, there in ports}) == 1:
    chosen = [(host, here) for host, here, _ in ports]
  return [row for row in sockets for host, here in chosen if row["port"] == here and (listens_on(row, host) if host else row["any"])]


def listens_on(row, host):
  """Whether a listener is the one an address asks for, a wildcard being one address family's."""
  if host in ("0.0.0.0", "::"):
    return row["any"] and row["six"] == (host == "::")
  return row["host"] == host and not row["any"]


def asked_sockets(process, sockets):
  """The listener a process asked for, where whose it is can't be read: its user's, on its port
  and address. None when it could be more than one."""
  port, argv = declared_port(process["argv"], process["runtime"]), process["argv"]
  host = next((value or (argv[index + 1] if index + 1 < len(argv) else "") for index, arg in enumerate(argv)
               for flag, _, value in [arg.partition("=")] if flag == "--host"), "")
  rows = [row for row in sockets if row["port"] == port and row["uid"] == process["uid"]]
  if host:
    host = {"localhost": "127.0.0.1"}.get(host, host)
    rows = [row for row in rows if listens_on(row, host)]
  return rows if len({"*" if row["any"] else row["host"] for row in rows}) == 1 else []


def container_sockets(process, sockets, proxies, proc="/proc"):
  """The listeners here that lead to a containerized runtime. Told from the container's own
  network tables, which anyone may read: most users can't ask Docker, as being let to is as good
  as being root."""
  inside = os.path.join(proc, process["pid"])
  listening = listening_sockets(inside)
  port = declared_port(process["argv"], process["runtime"])
  if {row["inode"] for row in listening} & {row["inode"] for row in sockets}:
    # On this machine's own network.
    return asked_sockets(process, sockets)
  addresses = set(re.findall(r"\|-- ([\d.]+)\n\s+/32 host LOCAL", _read(os.path.join(inside, "net", "fib_trie"))))
  serving = {row["port"] for row in listening}
  return published_sockets(sockets, [(host, here, there) for host, here, address, there in proxies if address in addresses and there in serving], port)


class _UnixConnection(http.client.HTTPConnection):
  def __init__(self, path, timeout):
    super().__init__("localhost", timeout=timeout)
    self.path = path

  def connect(self):
    self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    self.sock.settimeout(self.timeout)
    self.sock.connect(self.path)


def docker_containers(uids):
  """The running containers of a Docker daemon that's already up. Its socket is activated by
  systemd, so asking one that isn't would start it."""
  rows = []
  for uid, path in ((0, "/var/run/docker.sock"), (os.getuid(), f"/run/user/{os.getuid()}/docker.sock")):
    if uid not in uids or not os.access(path, os.W_OK):
      continue
    connection = _UnixConnection(path, PROBE_TIMEOUT)
    try:
      connection.request("GET", "/containers/json")
      answer = connection.getresponse()
      listed = json.loads(answer.read(4 * HTTP_MAX_BYTES)) if answer.status == 200 else []
      for item in listed:
        rows.append({"source": "docker", "container": str((item.get("Names") or [""])[0]).lstrip("/"), "image": item.get("Image"), "command": item.get("Command"),
                     "ports": [(port.get("IP"), port["PublicPort"], port["PrivatePort"]) for port in item.get("Ports") or [] if port.get("Type") == "tcp" and port.get("PublicPort")]})
    except (OSError, ValueError, http.client.HTTPException, AttributeError, TypeError, KeyError):
      pass
    finally:
      connection.close()
  return rows


def podman_containers(uids):
  """This user's running Podman containers but the engine's own, asked for only when there are any."""
  if os.getuid() not in uids or not shutil.which("podman"):
    return []
  try:
    result = subprocess.run(["podman", "ps", "--format", "json"], capture_output=True, text=True, timeout=10)
    listed = json.loads(result.stdout or "[]")
    rows = []
    for item in listed or []:
      name = str((item.get("Names") or [""])[0])
      if UNIT_PREFIX in name or UNIT_PREFIX in str((item.get("Labels") or {}).get("PODMAN_SYSTEMD_UNIT", "")):
        continue
      ports = [(port.get("host_ip"), port["host_port"] + step, port["container_port"] + step) for port in item.get("Ports") or [] if "tcp" in port.get("protocol", "tcp") for step in range(min(port.get("range") or 1, 16))]
      command = item.get("Command")
      rows.append({"source": "podman", "container": name, "image": item.get("Image"), "command": shlex.join(command) if isinstance(command, list) else command,
                   "pid": str(item.get("Pid") or ""), "ports": ports})
    return rows
  except (OSError, ValueError, subprocess.SubprocessError, AttributeError, TypeError, KeyError):
    return []


def runtime_servers(proc="/proc", docker=docker_containers, podman=podman_containers):
  """Where a known model runtime listens on this machine: [{host, port, base, runtime, source,
  container}]. Nothing has been asked anything yet."""
  sockets = [row for row in listening_sockets(proc) if row["port"] not in {SHARE_PROXY_PORT, LOCAL_PROXY_PORT, *load_ports().values()}]
  processes, engines, proxies = runtime_processes(proc)
  servers = {}

  def add(rows, runtime, source, container, owner):
    # One server may listen on several addresses: loopback reaches it whatever the network does.
    for row in sorted(rows, key=lambda row: (row["host"] != "127.0.0.1", row["host"] != "::1", row["host"])):
      if (owner, row["port"]) not in servers:
        servers[owner, row["port"]] = {"host": row["host"], "port": row["port"], "base": "", "runtime": runtime, "source": source, "container": container, "both": row["both"]}

  names, listed = {}, set()
  for box in docker(engines["dockerd"]) + podman(engines["conmon"]):
    try:
      command = shlex.split(str(box["command"] or ""))
    except ValueError:
      command = []
    names[box.get("pid")] = box["container"]
    listed |= {here for _, here, _ in box["ports"]}
    runtime = image_runtime(box["image"]) or (command_runtime(command) if command else None)
    if runtime:
      add(published_sockets(sockets, box["ports"], declared_port(command, runtime)), runtime, box["source"], box["container"], (box["source"], box["container"]))
  for process in processes:
    inodes = None if process["contained"] else socket_inodes(process["pid"], proc)
    container = names.get(process["pid"], "")
    if inodes is not None:
      rows = [row for row in sockets if row["inode"] in inodes]
    elif process["contained"]:
      # What the engine listed has been settled by its image and command.
      rows = [row for row in container_sockets(process, sockets, proxies, proc) if row["port"] not in listed or container]
    else:
      # Another user's process, as the packaged Ollama service is: the port it asked for, when
      # that user is the one listening there.
      rows = asked_sockets(process, sockets)
    add(rows, process["runtime"], process["contained"] or "process", container, process["pid"])
  # A server's worker processes hold the same listener.
  found = {}
  for server in servers.values():
    if server.pop("both") and answers_at("127.0.0.1", server["port"]):
      # The way people name it.
      server["host"] = "127.0.0.1"
    found.setdefault((server["host"], server["port"]), server)
  return [found[place] for place in sorted(found, key=lambda place: (place[1], place[0]))]


def is_here(host):
  """Whether an address is this machine's. One a network handed out may be another's by now."""
  if ipaddress.ip_address(host).is_loopback:
    return True
  try:
    with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET, socket.SOCK_DGRAM) as probe:
      probe.bind((host, 0))
    return True
  except OSError:
    return False


def answers_at(host, port):
  if not is_here(host):
    return False
  try:
    socket.create_connection((host, port), timeout=0.3).close()
    return True
  except OSError:
    return False


def ask_server(server, path, key=None, data=None, raw=None):
  """(status, answer) from a server on this machine: 0 when nothing answered in time, and the
  answer None when it isn't JSON. A redirect is an answer like any other, never followed."""
  if not is_here(server["host"]):
    return 0, None
  connection = http.client.HTTPConnection(server["host"], server["port"], timeout=PROBE_TIMEOUT)
  headers = {"User-Agent": "omarchy-agent-local", "Accept": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
  try:
    connection.connect()
    # A socket's timeout starts over with every byte: this ends the whole exchange.
    with connection.sock.dup() as line:
      def hang_up():
        with contextlib.suppress(OSError):
          line.shutdown(socket.SHUT_RDWR)
      ends = threading.Timer(PROBE_TIMEOUT, hang_up)
      ends.daemon = True
      ends.start()
      try:
        body = json.dumps(data) if data is not None else raw
        connection.request("GET" if body is None else "POST", server["base"] + path, body=body,
                           headers={**headers, **({"Content-Type": "application/json"} if body is not None else {})})
        answer = connection.getresponse()
        body = answer.read(HTTP_MAX_BYTES)
      finally:
        ends.cancel()
        ends.join()
    try:
      return answer.status, json.loads(body)
    except (ValueError, RecursionError):
      return answer.status, None
  except (OSError, http.client.HTTPException):
    return 0, None
  finally:
    connection.close()


def _count(*values):
  """The first of these that's a usable number of tokens."""
  return next((int(value) for value in values if isinstance(value, (int, float)) and not isinstance(value, bool) and 0 < value < 1e9), None)


def _dict(value):
  return value if isinstance(value, dict) else {}


def served_models(server, listing, key=None, only=None, first=()):
  """The models agents can use of those a server lists, or `only` the one, with what it says
  about each. Servers' answers are untrusted: anything malformed costs only its own detail."""
  runtime = server["runtime"]
  native = {}
  if runtime == "lm-studio":
    rows = _dict(ask_server(server, "/api/v0/models", key)[1]).get("data")
    native = {row["id"]: row for row in rows if isinstance(row, dict) and isinstance(row.get("id"), str)} if isinstance(rows, list) else {}
  elif runtime == "ollama":
    rows = _dict(ask_server(server, "/api/ps", key)[1]).get("models")
    native = {row["name"]: row for row in rows if isinstance(row, dict) and isinstance(row.get("name"), str)} if isinstance(rows, list) else {}
  props = _dict(ask_server(server, "/props", key)[1]) if runtime == "llama-cpp" else {}
  room = _dict(ask_server(server, "/api/extra/true_max_context_length", key)[1]).get("value") if runtime == "koboldcpp" else None
  if runtime == "sglang":
    # It lists the model's own context, and refuses what doesn't fit the memory it got. One that
    # doesn't tell that is taken at its list's word.
    status, info = ask_server(server, "/server_info", key)
    if status in (404, 405):
      status, info = ask_server(server, "/get_server_info", key)
    # Before 1.0 it only told the longest prompt.
    room = _count(_dict(info).get("max_req_len"), _dict(info).get("max_req_input_len")) if status == 200 else None
  models = []
  ends = time.monotonic() + 3 * PROBE_TIMEOUT
  if only is not None:
    listing = [item for item in listing if isinstance(item, dict) and item.get("id") == only]
  # The added ones come before any limit.
  listing = sorted(listing, key=lambda item: not (isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"] in first))
  for item in listing[:PROBE_MAX_MODELS]:
    if time.monotonic() > ends:
      break
    if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not 0 < len(item["id"]) <= 512 or CONTROL_RE.search(item["id"]):
      continue
    model = item["id"]
    row = _dict(native.get(model))
    capabilities = _dict(item.get("capabilities"))
    limits = _dict(capabilities.get("limits"))
    kinds = item.get("input_types") if isinstance(item.get("input_types"), list) else []
    vision = "image" in kinds or capabilities.get("vision") is True or _dict(props.get("modalities")).get("vision") is True or row.get("type") == "vlm"
    ctx = _count(room, row.get("loaded_context_length"), row.get("context_length"), _dict(props.get("default_generation_settings")).get("n_ctx"),
                 item.get("max_model_len"), item.get("context_length"), item.get("context_window"), limits.get("context_window"))
    if row.get("type") == "embeddings" or capabilities.get("text_generation") is False or NOT_CHAT_RE.search(model):
      continue
    if runtime == "ollama":
      if re.search(r"[:-]cloud$", model):
        continue
      shown = _dict(ask_server(server, "/api/show", key, {"model": model})[1])
      able = shown.get("capabilities") if isinstance(shown.get("capabilities"), list) else ["completion"]
      if "completion" not in able or shown.get("remote_host") or shown.get("remote_model"):
        continue
      vision = "vision" in able
      asked = re.search(r"^num_ctx\s+(\d+)", str(shown.get("parameters") or ""), re.M)
      ctx = ctx or (_count(int(asked.group(1))) if asked else None)
    efforts = _dict(item.get("reasoning")).get("supported_efforts")
    efforts = [effort for effort in REASONING_EFFORTS if effort in efforts] if isinstance(efforts, list) else []
    name = model.rsplit("/", 1)[-1].removesuffix(".gguf") or model
    models.append({"model": model, "name": _clean(name), "ctx": ctx, "max_tokens": _count(limits.get("max_output_tokens")),
                   "input": ["text", "image"] if vision else ["text"], **({"reasoning_efforts": efforts} if efforts else {})})
  return models


def chat_state(server, key=None):
  """Whether a server that lists its models takes a chat: up, needs_key, pending, or no_chat when
  it has no such route. Some list them to anyone and only guard the chat, as KoboldCpp does. What's
  sent isn't JSON, so a server that lets it in has nothing to run. A key counts only once it has
  been let in."""
  status = ask_server(server, "/v1/chat/completions", key, raw="[")[0]
  if status in (401, 403):
    return "needs_key"
  if status in (404, 405, 501):
    return "no_chat"
  return "pending" if status in (502, 503) or (key and status == 0) else "up"


def probe_server(server, key=None, only=None, first=()):
  """(state, models) of one server: up with its models, needs_key (with its models where it lists
  them all the same), pending while it holds the port but doesn't answer yet, or none or no_chat
  when it serves nothing for agents."""
  status, listing = ask_server(server, "/v1/models", key)
  if status in (401, 403):
    return "needs_key", []
  if status in (0, 502, 503):
    return "pending", []
  rows = _dict(listing).get("data")
  if status != 200 or not isinstance(rows, list):
    return "none", []
  if server["runtime"] == GENERIC_RUNTIME:
    owners = {str(row.get("owned_by") or "").lower() for row in rows if isinstance(row, dict)}
    server["runtime"] = next((runtime for runtime, entry in RUNTIMES.items() if owners & set(entry[4])), GENERIC_RUNTIME)
  try:
    models = served_models(server, rows, key, only, first)
    state = chat_state(server, key) if models else "up"
    return state, [] if state in ("pending", "no_chat") else models
  except (TypeError, ValueError, AttributeError, KeyError, RecursionError):
    # One server's nonsense is that server's: the others are still found.
    return "none", []


def external_id(server, model):
  """An id for a server's model that works as a path, a file name and a model name, short enough
  to follow a host's name wherever a model's name has a limit. It ends in a digest of exactly
  where and what the model is, so no other model ever goes by it, nor by a share of it."""
  slug = re.sub(r"[^a-z0-9.]+", "-", (model.rsplit("/", 1)[-1].removesuffix(".gguf") if model.startswith("/") else model).lower())
  slug = re.sub(r"\.*-[.-]*|\.{2,}", "-", slug).strip(".-")[:38].strip(".-")
  digest = hashlib.sha256(json.dumps([server["host"], server["port"], server["base"], model]).encode()).hexdigest()[:8]
  return "-".join(part for part in (EXTERNAL_PREFIX + server["runtime"], slug, digest) if part)


def server_url(server):
  host = f"[{server['host']}]" if ":" in server["host"] else server["host"]
  return f"http://{host}:{server['port']}{server['base']}"


def external_keys(records):
  """The key of each server an added model has one for: (host, port, base) -> key."""
  keys = {(record["host"], record["port"], record["base"]): _read(external_key_path(rid)) for rid, record in records.items()}
  return {place: key for place, key in keys.items() if key}


def scan_servers(look=True):
  """Every model servers here offer, added or not: ({id: row}, {ids of added ones that are up},
  whether a server is still coming up). Added ones' records follow what their server says now.
  Without `look`, only the added ones are looked after and nothing is offered."""
  records = external_models()
  servers = runtime_servers() if look else []
  at = lambda row: (row["host"], row["port"], row["base"])
  known = {at(server) for server in servers}
  # A server added by its address is asked again whatever it runs as.
  for record in records.values():
    if at(record) not in known:
      known.add(at(record))
      servers.append({"host": record["host"], "port": record["port"], "base": record["base"], "runtime": record["runtime"],
                      "source": record.get("source", "process"), "container": record.get("container", ""), "recorded": True})
  keys = external_keys(records)
  with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
    answers = list(pool.map(lambda server: probe_server(server, keys.get(at(server)), first={record["model"] for record in records.values() if at(record) == at(server)}), servers))
  offers = []
  for server, (state, models) in zip(servers, answers):
    if state == "needs_key" and not models and not server.get("recorded"):
      offers.append({**server, "model": "", "name": runtime_name(server["runtime"]), "ctx": None, "needs_key": True})
    offers += [{**server, **model, "needs_key": state == "needs_key"} for model in models]
  # A server that isn't there at all isn't on its way up.
  pending = any(state == "pending" and not server.get("recorded") for server, (state, _) in zip(servers, answers))

  with external_lock():
    records = external_models()
    before = json.dumps(records, sort_keys=True)
    # An added model is the one at the address it was added at, and nothing that turns up elsewhere.
    up = {}
    for rid, record in records.items():
      index = next((index for index, offer in enumerate(offers) if at(offer) == at(record) and offer["model"] == record["model"]), None)
      # One that's listed but turns its key down is of no use until it's given another.
      if index is None or offers[index].get("needs_key"):
        continue
      up[rid] = index
      record.update({field: offers[index][field] for field in ("source", "container", "ctx", "max_tokens", "input", "name")})
      record.pop("reasoning_efforts", None)
      if offers[index].get("reasoning_efforts"):
        record["reasoning_efforts"] = offers[index]["reasoning_efforts"]
    if json.dumps(records, sort_keys=True) != before:
      save_external(records)
  rows = {rid: offers[index] for rid, index in up.items()}
  for index, offer in enumerate(offers if look else []):
    if index not in up.values():
      rows[external_id(offer, offer["model"])] = offer
  return rows, set(up), pending


def discovered_row(rid, row, added):
  return {
    "id": rid, "name": row["name"], "model": row["model"], "runtime": row["runtime"], "runtime_name": runtime_name(row["runtime"]),
    "vendor": row["runtime"] if row["runtime"] in RUNTIMES else "local", "source": row["source"], "container": row["container"],
    "address": server_url(row), "ctx": row["ctx"], "needs_key": bool(row.get("needs_key")), "added": added,
  }


def discovery_off_path():
  return os.path.join(config_dir(), "discovery-off")


def discover(asked=False):
  """Look again and keep what was found in discovered.json. Returns it, and the models nobody
  has been told about yet, each of which is new only once. Turned off, only the added ones are
  looked after, unless someone `asked`."""
  look = asked or not os.path.exists(discovery_off_path())
  ensure_dir(state_dir())
  with open(os.path.join(state_dir(), "discover.lock"), "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    rows, up, pending = scan_servers(look)
    models = {rid: discovered_row(rid, row, rid in up) for rid, row in sorted(rows.items())}
    seen = [rid for rid in load_discovered().get("seen") or [] if isinstance(rid, str)]
    news = {rid: f"{row['runtime']} {row['address']}" if row["runtime"] in LIBRARY_RUNTIMES else rid for rid, row in models.items()}
    fresh = [row for rid, row in models.items() if news[rid] not in seen and not row["added"]]
    found = {"schema": DISCOVERED_SCHEMA, "updated_ms": int(time.time() * 1000), "pending": pending, "models": models,
             "up": sorted(up), "seen": sorted(set(seen) | set(news.values()))}
    write_atomic(discovered_path(), json.dumps(found, indent=2) + "\n")
  return found, fresh


def external_endpoint(rid):
  return f"http://127.0.0.1:{LOCAL_PROXY_PORT}/{rid}/v1"


def external_ctx(record):
  return record.get("ctx") or EXTERNAL_DEFAULT_CTX


def external_max_tokens(record):
  return min(record.get("max_tokens") or DEFAULT_MAX_OUTPUT_TOKENS, DEFAULT_MAX_OUTPUT_TOKENS, external_ctx(record))


def note_added(answers):
  """What an added model's server has just said, id -> whether it serves it, kept without asking
  anything else here again. One removed meanwhile stays gone."""
  with open(os.path.join(state_dir(), "discover.lock"), "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    with external_lock():
      records = {rid: record for rid, record in external_models().items() if rid in answers}
    found = load_discovered()
    # A server that wanted its key was one offer for all it serves, or, where it lists its models
    # to anyone, one for each: those have it now too.
    places = {server_url(record) for record in records.values()}
    # One removed meanwhile is on offer again.
    models = {rid: row for rid, row in found["models"].items() if (rid not in answers or (rid not in records and row.get("added") is False))
              and (row.get("model") or not (row.get("needs_key") and row.get("address") in places))}
    models = {rid: {**row, "needs_key": False} if row.get("address") in places else row for rid, row in models.items()}
    models.update({rid: discovered_row(rid, record, True) for rid, record in records.items() if answers[rid]})
    up = {rid for rid in found.get("up") or [] if rid not in answers} | {rid for rid in records if answers[rid]}
    write_atomic(discovered_path(), json.dumps({**found, "models": models, "up": sorted(up)}, indent=2) + "\n")


def status_external():
  """The added models as status.json has them now."""
  try:
    with open(os.path.join(state_dir(), "status.json")) as handle:
      return {rid: row for rid, row in json.load(handle)["models"].items() if row.get("external")}
  except (OSError, ValueError, KeyError, TypeError, AttributeError):
    return {}


def external_rows():
  """The added models as status.json rows, beside those set up from a recipe."""
  records = external_models()
  shares = shared_recipes()
  up = load_discovered().get("up") or []
  ram = round(gib(meminfo().get("MemTotal", 0)), 1) if records else 0
  # Many may be one server's: it's connected to once.
  places = {(record["host"], record["port"]) for rid, record in records.items() if rid in up}
  there = {place for place in places if answers_at(*place)}
  local_ready = bool(places) and local_proxy_state()[0]
  rows = {}
  for rid, record in records.items():
    server_up = rid in up and (record["host"], record["port"]) in there
    running = server_up and local_ready
    rows[rid] = {
      "server_up": server_up,
      "max_tokens": external_max_tokens(record), "input": record.get("input") or ["text"], "reasoning_efforts": record.get("reasoning_efforts"),
      "external": True, "error": "", "fits": True, "fit_reason": "", "shared": rid in shares, "recipe": rid, "kind": "text", "memory_kind": "ram", "edit": False,
      "name": record.get("name") or rid, "vendor": record["runtime"] if record.get("runtime") in RUNTIMES else "local",
      "runtime": record.get("runtime", GENERIC_RUNTIME), "runtime_name": runtime_name(record.get("runtime")), "source": record.get("source", "process"),
      "container": record.get("container", ""), "server": server_url(record), "image": "", "ctx": record.get("ctx"),
      "unit": "active" if running else "inactive", "sub_state": "running" if running else "dead", "result": "success",
      "port": LOCAL_PROXY_PORT, "endpoint": external_endpoint(rid), "observed": None, "ram_total_gib": ram, "since_ms": None,
      "expected_load_seconds": None, "expected_stop_seconds": None, "expected_remove_seconds": None, "update": None, "updating": False,
    }
  return rows


def external_listing(rid, row):
  """An added model as paired machines see it: a running or stopped model like any other."""
  return {
    **{field: row[field] for field in ("name", "vendor", "kind", "edit", "error", "fits", "since_ms", "expected_load_seconds", "expected_stop_seconds", "observed")},
    "unit": "active" if row["server_up"] else "inactive",
    "recipe": rid, "architecture": "", "ctx": external_ctx(row), "max_tokens": row["max_tokens"], "input": row["input"],
    **({"reasoning_efforts": row["reasoning_efforts"]} if row.get("reasoning_efforts") else {}), "decode_tok_s": None, "prefill_tok_s": None,
  }


def external_target(rid, record):
  """An added model as an overlay target: this machine's provider and key, at the share proxy."""
  return {
    "provider": OVERLAY_PROVIDER, "provider_name": "Omarchy local model", "base_url": external_endpoint(rid), "key_path": key_path(), "model": rid,
    "name": record.get("name") or rid, "ctx": external_ctx(record), "max_tokens": external_max_tokens(record), "input": record.get("input") or ["text"],
    "reasoning_efforts": record.get("reasoning_efforts"), "file": rid,
  }


def refuse_external(rid):
  """Commands that run a model don't work on one Omarchy doesn't run."""
  record = external_models().get(rid)
  if record:
    where = f" in the {record['container']} container" if record.get("container") else ""
    raise LocalError(f"{record.get('name') or rid} is run by {runtime_name(record.get('runtime'))}{where}, not Omarchy\nStart, stop or update it there")


def local_address(value):
  """A server on this machine from the address it's added by."""
  hint = "Name the server by its address here, like http://127.0.0.1:8000"
  try:
    parts = urllib.parse.urlsplit(value)
    host = ipaddress.ip_address("127.0.0.1" if parts.hostname == "localhost" else parts.hostname or "")
    port = parts.port
  except ValueError:
    raise LocalError(hint) from None
  base = parts.path.rstrip("/").removesuffix("/v1")
  if parts.scheme != "http" or port == 0 or "@" in parts.netloc or parts.query or parts.fragment or not re.fullmatch(r"(/[A-Za-z0-9._-]+)*", base):
    raise LocalError(hint)
  if port is None:
    port = 80
  if host.is_unspecified:
    host = ipaddress.ip_address("127.0.0.1")
  if port in (SHARE_PROXY_PORT, LOCAL_PROXY_PORT) or port in load_ports().values():
    raise LocalError("That's a model Omarchy already runs")
  # Only this machine's own servers: another machine's is that machine's to share.
  if not is_here(str(host)):
    raise LocalError(f"{host} isn't this machine\nAdd the model there, then share it")
  return {"host": str(host), "port": port, "base": base, "runtime": GENERIC_RUNTIME, "source": "process", "container": ""}


def cmd_discover(argv):
  parser = argparse.ArgumentParser(prog="omarchy models discover", description="Find models served on this machine by something other than Omarchy")
  parser.add_argument("--json", action="store_true")
  parser.add_argument("--write", action="store_true", help=argparse.SUPPRESS)
  switch = parser.add_mutually_exclusive_group()
  switch.add_argument("--off", action="store_true", help="stop Omarchy looking for them on its own")
  switch.add_argument("--on", action="store_true", help="have Omarchy look for them on its own again")
  args = parser.parse_args(argv)
  if args.off:
    write_atomic(discovery_off_path(), "")
  elif args.on and os.path.exists(discovery_off_path()):
    os.unlink(discovery_off_path())
  found, fresh = discover(asked=not args.write and not args.off)
  # Added ones that came up, went away or changed show on their lines and to paired machines.
  if status_external() != external_rows():
    write_status(load_catalog(), machine_profile())
  if args.write:
    # The desktop tells the user about these, once.
    print(json.dumps({"fresh": fresh, "pending": found["pending"]}))
    return 0
  if args.json:
    print(json.dumps(found, indent=2))
    return 0
  if args.off:
    say("Omarchy no longer looks for running models. Turn it back on with: omarchy models discover --on")
    return 0
  if not found["models"]:
    say("No other model server is running here" + (", but one is still starting" if found["pending"] else ""))
  for rid, row in found["models"].items():
    where = f" in {row['container']}" if row["container"] else ""
    context = f" · context {row['ctx']}" if row["ctx"] else ""
    say(f"{rid} ({row['name']}): {row['runtime_name']}{where} at {row['address']}{context}")
    if not row["added"]:
      say(f"  {'needs its key, ' if row['needs_key'] else ''}add it with: omarchy models add {rid}")
  return 0


def cmd_add(argv):
  parser = argparse.ArgumentParser(prog="omarchy models add", description="Use a model another server on this machine already runs")
  parser.add_argument("server", help="what `omarchy models discover` lists, or a server's address, like http://127.0.0.1:8000")
  parser.add_argument("model", nargs="?", help="which model, when the server has several")
  args = parser.parse_args(argv)
  records = external_models()
  if "://" in args.server:
    server = local_address(args.server)
    # Found at that very address, it also shows the runtime and container it's known to be.
    server = next((row for row in runtime_servers() if (row["host"], row["port"], row["base"]) == (server["host"], server["port"], server["base"])), server)
  else:
    # Only the server it was found at is asked again, not everything else here.
    if args.server in records:
      row = discovered_row(args.server, records[args.server], True)
    else:
      row = load_discovered()["models"].get(args.server)
    if not row:
      raise LocalError(f"{args.server} isn't running here\nSee what is: omarchy models discover")
    server = {**local_address(row["address"]), **{field: row[field] for field in ("runtime", "source", "container")}}
    # One that wants its key hasn't said what it serves yet.
    args.model = args.model or row["model"] or None
  # A server one of whose models is added has given its key already.
  key = external_keys(records).get((server["host"], server["port"], server["base"]))
  state, models = probe_server(server, key, args.model)
  if args.server in records and args.model == records[args.server]["model"] and state == "up" and models:
    say(f"{args.server} is already added")
    return 0
  if state == "needs_key":
    if sys.stdin.isatty():
      import getpass
      key = getpass.getpass(f"Key for {server_url(server)}: ").strip()
    else:
      key = sys.stdin.readline().strip()
    if not key or CONTROL_RE.search(key) or not key.isascii():
      raise LocalError(f"{runtime_name(server['runtime'])} needs its key")
    state, models = probe_server(server, key, args.model)
    if state == "needs_key":
      raise LocalError(f"{runtime_name(server['runtime'])} refused the key")
  if state == "pending":
    raise LocalError(f"{server_url(server)} doesn't answer\nTry again once its model has loaded")
  if state == "no_chat":
    raise LocalError(f"{server_url(server)} doesn't take chat completions, which agents need")
  if not models:
    raise LocalError(f"{server_url(server)} doesn't serve {args.model}" if args.model else f"{server_url(server)} lists no model agents can use")
  if len(models) > 1:
    if not sys.stdin.isatty():
      raise LocalError(f"{server_url(server)} serves several models\nName one: " + ", ".join(model["model"] for model in models))
    for number, model in enumerate(models, 1):
      say(f"{number:>3}  {model['model']}")
    choice = input("Which one? ").strip()
    if not choice.isdecimal() or not 0 < int(choice) <= len(models):
      raise LocalError("Nothing was added")
    models = [models[int(choice) - 1]]
  host_key()
  ensure_local_proxy()
  with external_lock():
    records = external_models()
    record = {**{field: server[field] for field in ("host", "port", "base", "runtime", "source", "container")}, **models[0]}
    rid = next((rid for rid, old in records.items() if all(old[field] == record[field] for field in ("host", "port", "base", "model"))), None)
    if not rid:
      rid = external_id(record, record["model"])
      # Sharing is chosen for each model added, never left over from one before.
      unshare(rid)
    # The key is the server's, so it's every added model's there: one it has changed would leave
    # the others with the old. It's written first, as a record is no use without the one it needs.
    others = {other: old for other, old in records.items() if other != rid and all(old[field] == record[field] for field in ("host", "port", "base"))}
    if key:
      ensure_dir(os.path.dirname(external_key_path(rid)), 0o700)
      for model in (rid, *others):
        write_atomic(external_key_path(model), key + "\n", mode=0o600)
    records[rid] = record
    save_external(records)
  # A changed key may bring the server's other models back, or not be let at them.
  def served(old):
    state, models = probe_server(dict(old), key, old["model"])
    return state == "up" and bool(models)
  note_added({rid: True, **({other: served(old) for other, old in others.items()} if key else {})})
  write_status(load_catalog(), machine_profile())
  say(f"Added {record['name']} as {rid}\nShare it with your other machines: omarchy models share {rid}")
  where = runtime_name(record["runtime"]) if record["runtime"] in RUNTIMES else "its server"
  if not record.get("ctx"):
    say(f"Its context isn't known, and an agent can fill a small one before it answers\nMake sure it's {AGENT_CTX} tokens or more in {where}")
  elif record["ctx"] < AGENT_CTX:
    say(f"Its context is {record['ctx']} tokens, which an agent can fill before it answers\nGive it {AGENT_CTX} or more in {where}")
  return 0


def unshare(rid):
  with share_lock():
    shares = shared_recipes()
    if rid in shares:
      save_shares([other for other in shares if other != rid])


def remove_external(rid):
  """Forget an added model: its record, key and share. Its server carries on."""
  with external_lock():
    records = external_models()
    record = records.pop(rid, None)
    if record is None:
      raise LocalError(f"{rid} isn't added")
    save_external(records)
    unshare(rid)
    if os.path.exists(external_key_path(rid)):
      os.unlink(external_key_path(rid))
  discover()
  write_status(load_catalog(), machine_profile())
  if not external_models() and not shared_recipes():
    stop_share_proxy()
  say(f"Removed {record.get('name') or rid} from Omarchy. {runtime_name(record.get('runtime'))} still runs it")
  return 0


# ---------------------------------------------------------------- tailnet sharing
#
# A machine shares a model by putting its loopback endpoint behind
# `tailscale serve` at /local-ai/<recipe>, reachable only on the tailnet with
# Tailscale's own HTTPS certificate. The container, its loopback port and its
# key check stay exactly as they are; the model still refuses a request
# without the key. Beside the models, /local-ai/models.json lists what this
# machine shares and whether each is running. It never contains the key, which
# a client only gets by pairing over SSH.
#
# Every other machine finds those listings by asking its own tailscaled which
# peers are online and fetching each one's models.json. Hosts it has seen stay
# in network.json while they're away, marked offline, so a model that drops
# off the tailnet keeps its line in the panel instead of vanishing.

SHARE_ROOT = "/local-ai"
LISTING_ROUTE = SHARE_ROOT + "/models.json"
NETWORK_SCHEMA = 1
# How long an unpaired host that stopped answering stays listed as offline.
# A paired host stays until it's forgotten.
FORGET_UNPAIRED_MS = 7 * 24 * 3600 * 1000
LISTING_TIMEOUT = 4
HOST_RE = re.compile(r"^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?$")
DNS_RE = re.compile(r"^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?(\.[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?)+$")
SSH_TARGET_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.@-]{0,252}$")
# The key an Omarchy machine hands over by SSH, as it generates them.
REMOTE_KEY_RE = re.compile(r"[A-Za-z0-9_-]{16,128}")
# A gateway issues its own: any bearer token (RFC 6750's b64token, so a JWT
# too), which can't break the header it's sent in or the file it's kept in.
GATEWAY_KEY_RE = re.compile(r"[A-Za-z0-9._~+/-]{16,4096}=*")
# What agents are given for a gateway that needs no key: OpenAI clients
# want one, and a server that checks none ignores it.
KEYLESS = "none"
REMOTE_UNITS = ("installing", "active", "activating", "inactive", "failed", "deactivating", "removing")
OPERATOR_HINT = "Let this user change Tailscale Serve: sudo tailscale set --operator=$USER"


def shares_path():
  return os.path.join(config_dir(), "shares.json")


def shared_recipes():
  try:
    with open(shares_path()) as handle:
      recipes = json.load(handle).get("recipes", [])
  except (OSError, ValueError, AttributeError):
    return []
  return sorted({rid for rid in recipes if isinstance(rid, str) and ID_RE.match(rid)})


@contextlib.contextmanager
def share_lock():
  """Held while shares.json changes and while it's published, so overlapping commands can't
  lose each other's changes, and an older publisher can't bring back an unshared route."""
  ensure_dir(state_dir())
  with open(os.path.join(state_dir(), "shares.lock"), "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    yield


def save_shares(recipes):
  write_atomic(shares_path(), json.dumps({"recipes": sorted(set(recipes))}, indent=2) + "\n")


def share_error_path():
  return os.path.join(state_dir(), "share_error")


def published_path():
  return os.path.join(state_dir(), "shared.json")


def tailscale(*args, timeout=10):
  if not shutil.which("tailscale"):
    raise LocalError("Tailscale isn't installed")
  try:
    return subprocess.run(["tailscale", *args], capture_output=True, text=True, timeout=timeout)
  except subprocess.TimeoutExpired:
    raise LocalError(f"tailscale {args[0]} didn't answer")


def tailscale_status():
  """tailscaled's own view of the tailnet, or None without one."""
  try:
    result = tailscale("status", "--json", timeout=5)
  except LocalError:
    return None
  if result.returncode != 0:
    return None
  try:
    status = json.loads(result.stdout)
  except ValueError:
    return None
  return status if isinstance(status, dict) and status.get("BackendState") == "Running" else None


def node_dns(node):
  dns = str((node or {}).get("DNSName") or "").rstrip(".").lower()
  return dns if DNS_RE.match(dns) else ""


def self_dns(status=None):
  dns = node_dns((status or tailscale_status() or {}).get("Self"))
  if not dns:
    raise LocalError("This machine isn't on a tailnet with MagicDNS. Run: tailscale up")
  return dns


def serve_handlers(dns):
  """Our routes in the current serve config: path -> handler."""
  result = tailscale("serve", "status", "--json")
  if result.returncode != 0:
    raise LocalError(result.stderr.strip() or "Can't read the Tailscale Serve config")
  try:
    config = json.loads(result.stdout or "{}") or {}
  except ValueError:
    config = {}
  handlers = ((config.get("Web") or {}).get(f"{dns}:443") or {}).get("Handlers") or {}
  return {path: handler for path, handler in handlers.items() if path == SHARE_ROOT or path.startswith(SHARE_ROOT + "/")}


def serve_set(path, target):
  result = tailscale("serve", "--bg", "--yes", "--set-path", path, target)
  if result.returncode != 0:
    message = result.stderr.strip() or result.stdout.strip()
    if "operator" in message or "Unauthorized" in message or "Access denied" in message:
      raise LocalError(OPERATOR_HINT)
    raise LocalError(f"tailscale serve {path}: {message}")


def serve_off(path):
  result = tailscale("serve", "--yes", "--set-path", path, "off")
  if result.returncode != 0 and "not found" not in (result.stderr + result.stdout).lower():
    raise LocalError(f"tailscale serve {path} off: {(result.stderr or result.stdout).strip()}")


def shared_listing(record, catalog, profile, dns):
  """What other machines on the tailnet see: the shared models and their state."""
  models = []
  for rid in shared_recipes():
    model = record["models"].get(rid)
    if not model:
      continue
    if model.get("external"):
      models.append(external_listing(rid, model))
      continue
    manifest = load_model(rid) or {}
    recipe = catalog.recipes.get(rid) or manifest.get("recipe") or {}
    runtime = catalog.runtimes.get(recipe.get("runtime")) or manifest.get("runtime")
    try:
      gpu = recipe_gpu(profile, recipe, manifest.get("gpu"), runtime) if recipe else None
    except LocalError:
      gpu = None
    measured = load_measurement(catalog, recipe, profile, gpu).get("long", {}) if gpu and recipe else {}
    models.append({
      "recipe": rid,
      "name": model["name"],
      "vendor": model["vendor"],
      # text or image, and whether an image model edits by instruction: an
      # image model is for Fantasi, never for an agent.
      "kind": model.get("kind", "text"),
      **({"voice_languages": model["voice_languages"]} if "voice_languages" in model else {}),
      "edit": bool(model.get("edit")),
      **({"vocals": bool(model["vocals"])} if "vocals" in model else {}),
      # A video model's longest clip on the host.
      **({"max_seconds": model["max_seconds"]} if "max_seconds" in model else {}),
      # Dense or mixture of experts, which a peer's panel shows beside the
      # speeds instead of this machine's memory.
      "architecture": recipe.get("architecture", ""),
      "ctx": model["ctx"],
      "max_tokens": max_output_tokens(manifest) if manifest else DEFAULT_MAX_OUTPUT_TOKENS,
      "input": model_inputs(manifest) if manifest else ["text"],
      # The efforts its chat template takes, as set up rather than as the catalog now says, so a
      # paired pi never sends one the running server refuses.
      **({"reasoning_efforts": efforts} if (efforts := (manifest.get("recipe") or recipe).get("reasoning_efforts")) else {}),
      "unit": model["unit"],
      "error": model["error"],
      "fits": model["fits"],
      "since_ms": model["since_ms"],
      "expected_load_seconds": model["expected_load_seconds"],
      "expected_stop_seconds": model["expected_stop_seconds"],
      "observed": model["observed"],
      "decode_tok_s": measured.get("decode_tok_s"),
      "prefill_tok_s": measured.get("prefill_tok_s"),
    })
  return {
    "schema": NETWORK_SCHEMA,
    "host": dns.split(".")[0],
    "dns": dns,
    "ram_total_gib": record["ram_total_gib"],
    "models": models,
  }


def publish_shares(record, catalog, profile, force=False):
  """Bring the serve routes in line with shares.json and republish the
  listing when it changed. Errors land in share_error for the panel."""
  with share_lock():
    shares = shared_recipes()
    published = _read(published_path())
    # Agents here reach an added model through the proxy too, shared or not.
    added = any(model.get("external") for model in record["models"].values())
    if added:
      with contextlib.suppress(LocalError):
        ensure_share_proxy()
    if not shares and not published and not force:
      return
    # Without tailscaled running, as for a while after boot, there is nothing
    # to publish to, and the survey already says the tailnet is missing. The
    # serve routes outlast a restart, so the next refresh brings them in line.
    status = tailscale_status()
    if not status and not force:
      return
    try:
      dns = self_dns(status)
      have = serve_handlers(dns)
      want = {f"{SHARE_ROOT}/{rid}": f"http://127.0.0.1:{SHARE_PROXY_PORT}/{rid}" for rid in shares if rid in record["models"]}
      if want:
        ensure_share_proxy()
      for path, target in want.items():
        if (have.get(path) or {}).get("Proxy") != target:
          serve_set(path, target)
      for path in have:
        if path != LISTING_ROUTE and path not in want:
          serve_off(path)
      if want:
        text = json.dumps(shared_listing(record, catalog, profile, dns), sort_keys=True, separators=(",", ":"))
        if (have.get(LISTING_ROUTE) or {}).get("Text") != text:
          serve_set(LISTING_ROUTE, "text:" + text)
        write_atomic(published_path(), text + "\n")
      else:
        if LISTING_ROUTE in have:
          serve_off(LISTING_ROUTE)
        if os.path.exists(published_path()):
          os.unlink(published_path())
        if not added:
          stop_share_proxy()
      if os.path.exists(share_error_path()):
        os.unlink(share_error_path())
    except LocalError as error:
      write_atomic(share_error_path(), str(error) + "\n")
      if force:
        raise



def _mirror_get(url, headers=None, timeout=30, max_bytes=None):
  req_headers = {"User-Agent": "omarchy-agent-local"}
  if headers:
    req_headers.update(headers)
  try:
    with urllib.request.urlopen(urllib.request.Request(url, headers=req_headers), timeout=timeout) as r:
      data = r.read(max_bytes) if max_bytes is not None else r.read()
      return r.status, {k.lower(): v for k, v in r.headers.items()}, data
  except urllib.error.HTTPError as e:
    body = e.read(512)
    hdrs = {k.lower(): v for k, v in e.headers.items()}
    e.close()
    return e.code, hdrs, body
  except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as e:
    raise LocalError(f"Can't reach {url}: {e}") from None


def cmd_lock(argv):
  parser = argparse.ArgumentParser(prog="omarchy-local-ai lock")
  parser.add_argument("directory", nargs="?", default=os.path.dirname(os.path.abspath(__file__)), help="catalog directory")
  args = parser.parse_args(argv)
  catalog = load_catalog_dir(args.directory)
  errors = catalog.errors()
  if errors:
    raise LocalError("Catalog failed validation:\n  " + "\n  ".join(errors))
  cache = {}
  repos = {}
  non_lfs = []
  for recipe in catalog.recipes.values():
    files, _ = build_artifacts(recipe, cache, lock={})
    for rec in files:
      rkey = f"{rec['repo']}@{rec['revision']}"
      entry_map = repos.setdefault(rkey, {})
      if rec["path"] in entry_map:
        continue
      item = {"path": rec["path"], "size": rec["size"]}
      if rec.get("sha256"):
        item["sha256"] = rec["sha256"]
      else:
        item["git_oid"] = rec["git_oid"]
        non_lfs.append((rec, item))
      entry_map[rec["path"]] = item

  def hash_small(pair):
    rec, item = pair
    url = f"https://huggingface.co/{rec['repo']}/resolve/{rec['revision']}/{urllib.request.quote(rec['path'])}"
    try:
      with _SAFE_OPENER.open(urllib.request.Request(url, headers=_hf_headers(url)), timeout=120) as response:
        data = response.read()
    except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as error:
      raise LocalError(f"Can't fetch {url}: {error}")
    if len(data) != rec["size"]:
      raise LocalError(f"Size mismatch for {url}: expected {rec['size']}, got {len(data)}")
    g = hashlib.sha1()
    g.update(f"blob {len(data)}\0".encode())
    g.update(data)
    if g.hexdigest() != rec["git_oid"]:
      raise LocalError(f"git_oid mismatch for {url}: expected {rec['git_oid']}, got {g.hexdigest()}")
    item["sha256"] = hashlib.sha256(data).hexdigest()

  if non_lfs:
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(non_lfs))) as ex:
      for fut in [ex.submit(hash_small, pair) for pair in non_lfs]:
        fut.result()

  out = {
    "schema": WEIGHT_LOCK_SCHEMA,
    "repos": {k: [v[p] for p in sorted(v)] for k, v in sorted(repos.items())},
  }
  out_path = os.path.join(args.directory, WEIGHT_LOCK_RELPATH)
  write_atomic(out_path, json.dumps(out, indent=2, sort_keys=True) + "\n")
  total_files = sum(len(v) for v in out["repos"].values())
  say(f"Wrote {out_path}: {len(out['repos'])} repo revisions, {total_files} files ({len(non_lfs)} non-LFS hashed)")
  return 0


def cmd_mirror_check(argv):
  parser = argparse.ArgumentParser(prog="omarchy-local-ai mirror-check")
  parser.add_argument("directory", nargs="?", default=os.path.dirname(os.path.abspath(__file__)), help="catalog directory")
  parser.add_argument("--host", action="append", dest="hosts", help="image mirror base URL to verify (repeatable)")
  parser.add_argument("--weights-host", default=WEIGHT_MIRROR_CN, help="China weight mirror base URL to verify")
  parser.add_argument("--images-only", action="store_true", help="skip weight lockfile verification")
  parser.add_argument("--weights-only", action="store_true", help="skip container image verification")
  args = parser.parse_args(argv)
  hosts = args.hosts or ["https://registry.omarchy.org", WEIGHT_MIRROR_CN]
  if not args.weights_only:
    rt_dir = os.path.join(args.directory, "runtimes")
    if not os.path.isdir(rt_dir):
      raise LocalError(f"No runtimes directory at {rt_dir}")
    refs = []
    seen = set()
    for fname in sorted(os.listdir(rt_dir)):
      if not fname.endswith(".toml"):
        continue
      with open(os.path.join(rt_dir, fname), "rb") as handle:
        rt = tomllib.load(handle)
      image = rt.get("image", "")
      if not image.startswith(IMAGE_MIRROR_PREFIX) or "@" not in image:
        continue
      name, _, digest = image.rpartition("@")
      _, _, repo = name.partition("/")
      if (repo, digest) not in seen:
        seen.add((repo, digest))
        refs.append((repo, digest))
    for host in hosts:
      base = host.rstrip("/")
      st, _, _ = _mirror_get(f"{base}/v2/", max_bytes=2)
      if st != 200:
        raise LocalError(f"{base}/v2/ returned HTTP {st}")
      checked_blobs = {}
      for repo, digest in refs:
        st, hdrs, raw = _mirror_get(f"{base}/v2/{repo}/manifests/{digest}", headers={"Accept": IMAGE_MANIFESTS})
        if st != 200:
          raise LocalError(f"{base}/v2/{repo}/manifests/{digest} returned HTTP {st}")
        ct = hdrs.get("content-type", "").split(";", 1)[0].strip().lower()
        if ct not in ALLOWED_MANIFEST_TYPES:
          raise LocalError(f"{base} bad Content-Type {ct!r} for {repo}@{digest}")
        if "sha256:" + hashlib.sha256(raw).hexdigest() != digest:
          raise LocalError(f"{base} digest mismatch for {repo}@{digest}")
        manifest = json.loads(raw)
        sub_manifests = []
        if "manifests" in manifest:
          for desc in manifest["manifests"]:
            plat = desc.get("platform") or {}
            ann = desc.get("annotations") or {}
            if plat.get("os") == "unknown" or ann.get("vnd.docker.reference.type") == "attestation-manifest":
              continue
            cd = desc["digest"]
            cst, chdrs, craw = _mirror_get(f"{base}/v2/{repo}/manifests/{cd}", headers={"Accept": IMAGE_MANIFESTS})
            cct = chdrs.get("content-type", "").split(";", 1)[0].strip().lower()
            if cst != 200 or cct not in ALLOWED_MANIFEST_TYPES or "sha256:" + hashlib.sha256(craw).hexdigest() != cd:
              raise LocalError(f"{base} child manifest check failed for {repo}@{cd}")
            sub_manifests.append(json.loads(craw))
        else:
          sub_manifests.append(manifest)
        for sub in sub_manifests:
          blobs = []
          if isinstance(sub.get("config"), dict) and "digest" in sub["config"]:
            blobs.append((sub["config"]["digest"], int(sub["config"]["size"])))
          for layer in sub.get("layers", []):
            blobs.append((layer["digest"], int(layer["size"])))
          for b_digest, b_size in blobs:
            checked_blobs.setdefault((repo, b_digest), b_size)

      def check_blob(item):
        (repo, b_digest), b_size = item
        bst, bhdrs, bchunk = _mirror_get(f"{base}/v2/{repo}/blobs/{b_digest}", headers={"Range": "bytes=0-0"}, max_bytes=2)
        cr = bhdrs.get("content-range", "").strip()
        if bst != 206 or len(bchunk) != 1 or cr != f"bytes 0-0/{b_size}":
          raise LocalError(f"{base} blob check failed for {repo}@{b_digest}: HTTP {bst} Content-Range={cr!r}")

      with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, max(1, len(checked_blobs)))) as ex:
        for fut in [ex.submit(check_blob, it) for it in checked_blobs.items()]:
          fut.result()
      say(f"Mirror OK: {base} ({len(refs)} manifests, {len(checked_blobs)} blobs)")

  if not args.images_only and (not args.hosts or args.weights_only):
    lock = load_weight_lock(args.directory)
    if not lock:
      if args.weights_only:
        raise LocalError(f"No weight lockfile at {os.path.join(args.directory, WEIGHT_LOCK_RELPATH)}")
    else:
      catalog = load_catalog_dir(args.directory)
      weights = {}
      for recipe in catalog.recipes.values():
        files, _ = build_artifacts(recipe, {}, lock=lock, allow_hf=False)
        for rec in files:
          if weight_mirror_excluded(rec.get("license")) or not rec.get("sha256"):
            continue
          weights.setdefault(rec["sha256"], (rec["size"], f"{rec['repo']}/{rec['path']}"))
      wbase = args.weights_host.rstrip("/")

      def check_weight(item):
        sha, (sz, label) = item
        if sz == 0:
          st, _, body = _mirror_get(f"{wbase}/models/sha256/{sha}", max_bytes=2)
          if st != 200 or len(body) != 0:
            raise LocalError(f"{wbase} empty weight check failed for {label}: HTTP {st}")
          return
        bst, bhdrs, bchunk = _mirror_get(f"{wbase}/models/sha256/{sha}", headers={"Range": "bytes=0-0"}, max_bytes=2)
        cr = bhdrs.get("content-range", "").strip()
        if bst != 206 or len(bchunk) != 1 or cr != f"bytes 0-0/{sz}":
          raise LocalError(f"{wbase} weight check failed for {label} ({sha[:12]}): HTTP {bst} Content-Range={cr!r}")

      with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, max(1, len(weights)))) as ex:
        for fut in [ex.submit(check_weight, it) for it in weights.items()]:
          fut.result()
      say(f"Mirror weights OK: {wbase} ({len(weights)} weights)")
  return 0

def cmd_share(argv):
  parser = argparse.ArgumentParser(prog="omarchy models share", description="Share a model with the other machines on your tailnet")
  parser.add_argument("recipe", nargs="?")
  parser.add_argument("--off", action="store_true", help="stop sharing it")
  parser.add_argument("--export", action="store_true", help=argparse.SUPPRESS)
  args = parser.parse_args(argv)
  if args.export:
    # Read by `pair` on the other end of an SSH connection: the only way the
    # key leaves this machine.
    status = tailscale_status()
    dns = self_dns(status)
    print(json.dumps({"schema": NETWORK_SCHEMA, "host": dns.split(".")[0], "dns": dns, "key": host_key(), "shared": shared_recipes()}))
    return 0
  catalog = load_catalog()
  profile = machine_profile()
  if not args.recipe:
    shares = shared_recipes()
    if not shares:
      say("Nothing is shared. Share a model with: omarchy models share <recipe>")
    for rid in shares:
      say(f"{rid}: https://{self_dns()}{SHARE_ROOT}/{rid}/v1")
    return 0
  rid = args.recipe
  if not ID_RE.match(rid):
    raise LocalError("Not a recipe id")
  if not args.off:
    if not load_model(rid) and rid not in external_models():
      raise LocalError(f"{rid} isn't set up. Run: omarchy models use {rid}")
    self_dns()
  with share_lock():
    shares = set(shared_recipes())
    if args.off:
      shares.discard(rid)
    elif not load_model(rid) and rid not in external_models():
      # Removed since it was looked up: a share left behind would go to the next one of its name.
      raise LocalError(f"{rid} isn't set up any more")
    else:
      shares.add(rid)
    save_shares(shares)
  try:
    record = write_status(catalog, profile, publish=False)
    publish_shares(record, catalog, profile, force=True)
  finally:
    write_status(catalog, profile, publish=False)
  if args.off:
    say(f"{rid} is no longer shared")
  else:
    say(f"Sharing {rid} on your tailnet at https://{self_dns()}{SHARE_ROOT}/{rid}/v1")
  return 0


# ---------------------------------------------------------------- share proxy
#
# `tailscale serve` hands a shared model's requests to one loopback proxy at
# /<recipe> instead of to the model's own port, so this machine can tell who
# is using it: serve puts the caller's tailnet address in X-Forwarded-For. The
# proxy forwards every request untouched, key check included, and streams the
# answer back as it comes. A machine whose request the model accepted counts
# as using it for ACTIVE_CLIENT_MS after its last one; clients.json holds the
# count per shared model, rewritten only when a count changes.

SHARE_PROXY_PORT = 11430
# Where agents on this machine reach the models it runs outside Omarchy. A listener of its own, so
# what comes over the tailnet, always on the other, never passes for a caller here.
LOCAL_PROXY_PORT = 11429
SHARE_PROXY_UNIT = "omarchy-agent-local-share.service"
# Raised when the proxy changes, so one still running from before is replaced.
SHARE_PROXY_VERSION = 2
ACTIVE_CLIENT_MS = 5 * 60 * 1000
HOP_HEADERS = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "proxy-connection", "te", "trailer", "transfer-encoding", "upgrade"}


def clients_path():
  return os.path.join(state_dir(), "clients.json")


def share_proxy_unit_path():
  return os.path.join(home(), ".config", "systemd", "user", SHARE_PROXY_UNIT)


def ensure_share_proxy():
  """The proxy runs while anything is shared: written, reloaded and started on first need."""
  text = "\n".join([
    "[Unit]",
    "Description=Omarchy local AI: count who uses the shared models",
    "",
    "[Service]",
    f"Environment=OMARCHY_SHARE_PROXY={SHARE_PROXY_VERSION}",
    f"ExecStart={_quote(ENGINE)} share-proxy",
    "Restart=on-failure",
    "",
  ])
  path = share_proxy_unit_path()
  before = _read(path)
  if before != text.strip():
    write_atomic(path, text)
    systemctl("daemon-reload")
  result = systemctl("restart" if before and before != text.strip() else "start", SHARE_PROXY_UNIT)
  if result.returncode != 0:
    raise LocalError(f"Can't start the share proxy: {result.stderr.strip()}")


def local_proxy_path():
  return os.path.join(state_dir(), "local_proxy")


def local_proxy_state():
  """(ready, why not) of the proxy's listener for this machine's agents, as the proxy itself
  says: something else answering on the port proves nothing."""
  pid, _, error = _read(local_proxy_path()).partition(" ")
  running = pid.isdigit() and "share-proxy" in _read(f"/proc/{pid}/cmdline")
  return running and not error, error if running else ""


def ensure_local_proxy():
  """The proxy with its listener for this machine's agents: an added model is no use without."""
  ensure_share_proxy()
  # Longer than the listener waits before it tries a taken port again.
  for _ in range(40):
    ready, error = local_proxy_state()
    if ready:
      return
    time.sleep(0.1)
  raise LocalError(error or f"The proxy for added models didn't start\nSee: journalctl --user -u {SHARE_PROXY_UNIT}")


def serve_local_proxy(tracker):
  """The listener for this machine's agents. It waits for a port that's taken on its own: what's
  shared from here doesn't need it, so that carries on meanwhile."""
  import http.server

  def say_so(error=""):
    state = f"{os.getpid()} {error}".strip()
    if _read(local_proxy_path()) != state:
      write_atomic(local_proxy_path(), state + "\n")
      # The added models' lines and pi's list of them go by it.
      if external_models():
        try:
          write_status(load_catalog(), machine_profile())
        except (LocalError, OSError, subprocess.SubprocessError) as problem:
          print(problem, file=sys.stderr)

  while True:
    try:
      here = http.server.ThreadingHTTPServer(("127.0.0.1", LOCAL_PROXY_PORT), make_share_proxy(tracker, local=True))
      break
    except OSError as error:
      say_so(f"Port {LOCAL_PROXY_PORT} is taken: {error.strerror}")
      time.sleep(2)
  here.daemon_threads = True
  threading.Thread(target=here.serve_forever, daemon=True).start()
  say_so()


def stop_share_proxy():
  if os.path.exists(share_proxy_unit_path()):
    systemctl("stop", SHARE_PROXY_UNIT)


class ClientTracker:
  """The machines using each shared model, by the time of their last accepted request."""

  def __init__(self, path, window_ms=ACTIVE_CLIENT_MS, clock=lambda: int(time.time() * 1000)):
    self.path = path
    self.window_ms = window_ms
    self.clock = clock
    self.seen = {}
    self.written = None
    self.lock = threading.Condition()

  def _prune(self, now):
    for rid in list(self.seen):
      self.seen[rid] = {client: at for client, at in self.seen[rid].items() if now - at < self.window_ms}
      if not self.seen[rid]:
        del self.seen[rid]

  def _write(self):
    counts = {rid: len(clients) for rid, clients in sorted(self.seen.items())}
    if counts != self.written:
      write_atomic(self.path, json.dumps({"models": counts}, sort_keys=True) + "\n")
      self.written = counts

  def saw(self, rid, client):
    with self.lock:
      now = self.clock()
      self.seen.setdefault(rid, {})[client] = now
      self._prune(now)
      self._write()
      self.lock.notify()

  def expire(self):
    """Drop machines past the window, and say how long until the next one lapses."""
    with self.lock:
      now = self.clock()
      self._prune(now)
      self._write()
      times = [at for clients in self.seen.values() for at in clients.values()]
      return (min(times) + self.window_ms - now) / 1000 if times else None

  def run_expiry(self):
    # Held across the deadline check and the wait, so a machine saw() adds in
    # between can't slip past its notify. The condition's lock is reentrant.
    with self.lock:
      while True:
        wait = self.expire()
        self.lock.wait(timeout=None if wait is None else max(wait, 0.05))


def proxy_client(headers, address):
  forwarded = str(headers.get("X-Forwarded-For") or "").split(",")[0].strip()
  try:
    return str(ipaddress.ip_address(forwarded))
  except ValueError:
    return address


def make_share_proxy(tracker, ports=None, shares=None, key=None, external=None, local=False):
  import hmac
  import http.client
  import http.server
  ports = ports or load_ports
  shares = shares or shared_recipes
  external = external or external_models

  def read_key():
    with open(key_path()) as handle:
      return handle.read().strip()
  key = key or read_key

  class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
      pass

    def _body(self):
      """The request body as the model gets it: passed through in bounded
      blocks as it arrives, never held whole, so a caller without the key
      can't fill the proxy's memory before the model refuses it."""
      if "chunked" in str(self.headers.get("Transfer-Encoding") or "").lower():
        def chunks():
          while True:
            size = int(self.rfile.readline(1024).split(b";")[0].strip() or b"0", 16)
            if size == 0:
              while self.rfile.readline(1024).strip():
                pass
              return
            while size > 0:
              block = self.rfile.read(min(size, 65536))
              if not block:
                return
              size -= len(block)
              yield block
            self.rfile.readline(1024)
        return chunks(), True
      length = int(self.headers.get("Content-Length") or 0)
      if length <= 0:
        return None, False
      rfile = self.rfile

      class Remaining:
        def read(self, size=65536):
          nonlocal length
          block = rfile.read(min(size, length)) if length > 0 else b""
          length -= len(block)
          return block

      return Remaining(), False

    def _keyed(self):
      try:
        return hmac.compare_digest(str(self.headers.get("Authorization") or "").encode(), f"Bearer {key()}".encode())
      except OSError:
        return False

    def _refuse(self, status):
      # The body is left unread, so the connection can't be reused for another request.
      self.close_connection = True
      self.send_response(status)
      self.send_header("Content-Length", "0")
      self.send_header("Connection", "close")
      self.end_headers()

    def _forward(self):
      rid, _, rest = self.path.lstrip("/").partition("/")
      if rid.startswith(EXTERNAL_PREFIX):
        return self._external(rid, rest)
      port = ports().get(rid)
      if local or not ID_RE.match(rid) or rid not in shares() or not port:
        return self._refuse(404)
      with contextlib.ExitStack() as held:
        # A caller with the key holds the model from before its request reaches it until the
        # answer is through, so stop --unless-used leaves a model at work alone. One without it
        # holds nothing: the model refuses it, and stalling can't keep a model running.
        if self._keyed():
          held.enter_context(holding([rid]))
        body, chunked = self._body()
        headers = {name: value for name, value in self.headers.items() if name.lower() not in HOP_HEADERS and name.lower() != "host"}
        upstream = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
        try:
          upstream.request(self.command, "/" + rest, body=body, headers=headers, encode_chunked=chunked)
          answer = upstream.getresponse()
        except OSError:
          upstream.close()
          return self._refuse(502)
        # Only a request the model accepted counts: a wrong key or a bad path doesn't.
        if answer.status < 400:
          tracker.saw(rid, proxy_client(self.headers, self.client_address[0]))
        self._relay(upstream, answer)

    def _relay(self, upstream, answer):
      try:
        self.send_response(answer.status, answer.reason)
        for name, value in answer.getheaders():
          if name.lower() not in HOP_HEADERS and name.lower() != "content-length":
            self.send_header(name, value)
        length = answer.getheader("Content-Length")
        if self.command == "HEAD":
          self.send_header("Content-Length", length or "0")
          self.end_headers()
        elif length is not None:
          self.send_header("Content-Length", length)
          self.end_headers()
          while chunk := answer.read1(65536):
            self.wfile.write(chunk)
        else:
          # A streamed reply (server-sent events) goes out chunk by chunk as it arrives.
          self.send_header("Transfer-Encoding", "chunked")
          self.end_headers()
          while chunk := answer.read1(65536):
            self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
            self.wfile.flush()
          self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()
      finally:
        upstream.close()

    def _external(self, rid, rest):
      """A model Omarchy doesn't run. The server behind may check no key and serve far more than
      this model, so the proxy checks the key itself, takes only chat requests, and puts the
      server's own name for the model in each. The tailnet reaches it only while it's shared."""
      record = external().get(rid)
      if not record or not (local or rid in shares()):
        return self._refuse(404)
      if not is_here(record["host"]):
        return self._refuse(502)
      if not self._keyed():
        return self._refuse(401)
      path = rest.partition("?")[0]
      if self.command == "GET" and path == "v1/models":
        return self._answer({"object": "list", "data": [{"id": rid, "object": "model", "owned_by": record.get("runtime", ""), "max_model_len": external_ctx(record)}]})
      if self.command != "POST" or path != "v1/chat/completions":
        return self._refuse(404)
      try:
        # A caller that stops halfway lets go of its thread.
        self.connection.settimeout(60)
        body, status = self._whole_body()
      except TimeoutError:
        body, status = None, 408
      finally:
        self.connection.settimeout(None)
      if status:
        return self._refuse(status)
      try:
        request = json.loads(body)
      except (ValueError, RecursionError):
        request = None
      if not isinstance(request, dict):
        return self._refuse(400)
      request["model"] = record["model"]
      headers = {name: value for name, value in self.headers.items() if name.lower() in EXTERNAL_HEADERS}
      theirs = _read(external_key_path(rid))
      if theirs:
        headers["Authorization"] = f"Bearer {theirs}"
      upstream = http.client.HTTPConnection(record["host"], record["port"], timeout=600)
      try:
        upstream.request("POST", f"{record['base']}/{path}", body=json.dumps(request).encode(), headers=headers)
        answer = upstream.getresponse()
      except (OSError, http.client.HTTPException):
        upstream.close()
        return self._refuse(502)
      # Agents on this machine aren't machines using it.
      if not local and answer.status < 400:
        tracker.saw(rid, proxy_client(self.headers, self.client_address[0]))
      self._relay(upstream, answer)

    def _whole_body(self):
      """(body, 0), or (None, the status to refuse with). Only a caller with the key gets here."""
      lengths = self.headers.get_all("Content-Length") or []
      encoding = self.headers.get("Transfer-Encoding")
      if encoding is None and len(lengths) == 1 and lengths[0].strip().isdecimal():
        length = int(lengths[0])
        if length > EXTERNAL_BODY_MAX:
          return None, 413
        body = self.rfile.read(length)
        return (body, 0) if len(body) == length else (None, 400)
      if encoding is None or encoding.strip().lower() != "chunked" or lengths:
        return None, 400 if lengths or encoding else 411
      body = bytearray()
      while True:
        try:
          size = int(self.rfile.readline(1024).split(b";")[0].strip(), 16)
        except ValueError:
          return None, 400
        if size < 0:
          return None, 400
        if size == 0:
          while self.rfile.readline(1024).strip():
            pass
          return bytes(body), 0
        if len(body) + size > EXTERNAL_BODY_MAX:
          return None, 413
        block = self.rfile.read(size)
        if len(block) != size:
          return None, 400
        body += block
        self.rfile.readline(1024)

    def _answer(self, value):
      text = json.dumps(value).encode()
      self.send_response(200)
      self.send_header("Content-Type", "application/json")
      self.send_header("Content-Length", str(len(text)))
      self.end_headers()
      self.wfile.write(text)

    do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = do_HEAD = _forward

  return Handler


def cmd_share_proxy(argv):
  import http.server
  argparse.ArgumentParser(prog="omarchy models share-proxy").parse_args(argv)
  tracker = ClientTracker(clients_path())
  tracker.expire()
  server = http.server.ThreadingHTTPServer(("127.0.0.1", SHARE_PROXY_PORT), make_share_proxy(tracker))
  server.daemon_threads = True
  threading.Thread(target=serve_local_proxy, args=(tracker,), daemon=True).start()
  threading.Thread(target=tracker.run_expiry, daemon=True).start()

  def stop(*_):
    raise SystemExit(0)

  signal.signal(signal.SIGTERM, stop)
  try:
    server.serve_forever()
  finally:
    # Nobody counts as using a model once nothing is listening.
    if os.path.exists(clients_path()):
      os.unlink(clients_path())
  return 0


# ---------------------------------------------------------------- tailnet clients


def remotes_dir():
  return os.path.join(config_dir(), "remotes")


def remote_key_path(host):
  return os.path.join(remotes_dir(), f"{host}.key")


def load_remotes():
  """Paired hosts: short host name -> {host, dns, ssh, paired_ms}."""
  remotes = {}
  if not os.path.isdir(remotes_dir()):
    return remotes
  for name in sorted(os.listdir(remotes_dir())):
    if not name.endswith(".json") or not HOST_RE.match(name[:-5]):
      continue
    try:
      with open(os.path.join(remotes_dir(), name)) as handle:
        remote = json.load(handle)
    except (OSError, ValueError):
      continue
    if isinstance(remote, dict) and remote.get("host") == name[:-5] and DNS_RE.match(str(remote.get("dns", ""))) and os.path.isfile(remote_key_path(name[:-5])):
      remotes[name[:-5]] = remote
  return remotes


def connected(remote, rid):
  """Whether this machine uses a paired host's model. A pairing made for one
  model at a time lists the models it connects; one made whole (`pair <host>`)
  connects all it shares but those it lists as disconnected."""
  if not remote:
    return False
  if isinstance(remote.get("models"), list):
    return rid in remote["models"]
  return rid not in (remote.get("disconnected") or [])


@contextlib.contextmanager
def remotes_lock():
  """Held across reading, changing and saving a pairing, so two pair or forget
  commands at once can't undo each other."""
  ensure_dir(remotes_dir(), 0o700)
  with open(os.path.join(remotes_dir(), ".lock"), "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    yield


def save_remote(remote):
  write_atomic(os.path.join(remotes_dir(), f"{remote['host']}.json"), json.dumps(remote, indent=2) + "\n", mode=0o600)


def unpair(host):
  for path in (os.path.join(remotes_dir(), f"{host}.json"), remote_key_path(host)):
    if os.path.exists(path):
      os.unlink(path)


def set_connected(remote, rid, on):
  """Connect or disconnect one model of a pairing, in place. Returns False
  when that leaves a one-at-a-time pairing with no model, which unpairs it."""
  if isinstance(remote.get("models"), list):
    remote["models"] = [m for m in remote["models"] if m != rid] + ([rid] if on else [])
    return bool(remote["models"])
  remote["disconnected"] = [m for m in remote.get("disconnected") or [] if m != rid] + ([] if on else [rid])
  return True


def network_path():
  return os.path.join(state_dir(), "network.json")


def load_network():
  try:
    with open(network_path()) as handle:
      network = json.load(handle)
  except (OSError, ValueError):
    return {"hosts": {}, "models": {}}
  if not isinstance(network, dict) or not isinstance(network.get("hosts"), dict) or not isinstance(network.get("models"), dict):
    return {"hosts": {}, "models": {}}
  return network


def _clean(value, limit=120):
  return CONTROL_RE.sub("", str(value or ""))[:limit]


def _number(value):
  try:
    number = float(value)
  except (TypeError, ValueError, OverflowError):
    return None
  return number if number == number and abs(number) < 1e15 else None


def clean_listing(listing, dns):
  """A peer's models.json as this machine will trust it: known shapes only,
  IDs it can put in a path, and text without control characters."""
  if not isinstance(listing, dict) or listing.get("schema") != NETWORK_SCHEMA or not isinstance(listing.get("models"), list):
    raise LocalError("Not an Omarchy model listing")
  models = []
  for model in listing["models"][:64]:
    if not isinstance(model, dict) or not ID_RE.match(str(model.get("recipe", ""))):
      continue
    observed = model.get("observed") if isinstance(model.get("observed"), dict) else {}
    inputs = [value for value in model.get("input") or ["text"] if value in INPUTS] if isinstance(model.get("input"), list) else ["text"]
    ctx = _number(model.get("ctx"))
    tokens = _number(model.get("max_tokens"))
    efforts = list(dict.fromkeys(value for value in model.get("reasoning_efforts") if value in REASONING_EFFORTS)) if isinstance(model.get("reasoning_efforts"), list) else []
    languages = model.get("voice_languages")
    languages = list(dict.fromkeys(code for code in languages[:64]
                                   if isinstance(code, str) and VOICE_LANGUAGE_RE.fullmatch(code))) if isinstance(languages, list) else []
    raw_kind = model.get("kind")
    if raw_kind is not None and raw_kind not in KINDS:
      continue
    models.append({
      "recipe": model["recipe"],
      "name": _clean(model.get("name") or model["recipe"]),
      "vendor": model.get("vendor") if ID_RE.match(str(model.get("vendor", ""))) else "",
      "kind": raw_kind if raw_kind in KINDS else "text",
      **({"voice_languages": languages} if model.get("kind") == "voice" and languages else {}),
      "edit": model.get("edit") is True,
      **({"vocals": model["vocals"] is not False} if model.get("kind") == "music" and "vocals" in model else {}),
      **({"max_seconds": int(model["max_seconds"])} if isinstance(model.get("max_seconds"), int) and not isinstance(model.get("max_seconds"), bool) and 0 <= model["max_seconds"] <= 600 else {}),
      "architecture": model.get("architecture") if model.get("architecture") in ARCHITECTURES else "",
      "ctx": int(ctx) if ctx and ctx > 0 else 0,
      "max_tokens": int(min(tokens if tokens and tokens > 0 else DEFAULT_MAX_OUTPUT_TOKENS, ctx if ctx and ctx > 0 else float("inf"))),
      "input": inputs or ["text"],
      **({"reasoning_efforts": efforts} if efforts else {}),
      "unit": model.get("unit") if model.get("unit") in REMOTE_UNITS else "inactive",
      "error": _clean(model.get("error"), 300),
      "fits": model.get("fits") is not False,
      "since_ms": _number(model.get("since_ms")),
      "expected_load_seconds": _number(model.get("expected_load_seconds")),
      "expected_stop_seconds": _number(model.get("expected_stop_seconds")),
      "observed": {key: _number(observed.get(key)) for key in ("load_seconds", "ram_used_gib", "gpu_used_gib")} if observed else None,
      "decode_tok_s": _number(model.get("decode_tok_s")),
      "prefill_tok_s": _number(model.get("prefill_tok_s")),
    })
  return {"ram_total_gib": _number(listing.get("ram_total_gib")), "models": models}


def fetch_listing(dns, key=None, gateway=False):
  """(state, listing, error): online with its models, not_sharing, or unreachable.
  A peer's answer is untrusted: whatever it makes fetching, parsing or cleaning raise (a
  malformed response, nesting deep enough to recurse out) leaves that one peer
  unreachable, never the whole survey. A gateway's listing is asked for with
  its key (listing_key), if it has one: it lists what that key may use."""
  try:
    status, body = http_status(f"https://{dns}{LISTING_ROUTE}", key=key, timeout=LISTING_TIMEOUT)
    # Tailscale stops listening on 443 once a host's last serve route goes, so
    # an online host refusing the connection simply shares nothing. A gateway
    # serves its listing on its own: refusing it is it being down, which
    # keeps its models' lines.
    if not gateway and (status == 404 or (status == 0 and b"Connection refused" in body)):
      return "not_sharing", None, ""
    if status != 200:
      return "unreachable", None, f"HTTP {status}" if status else body.decode(errors="replace")[:200]
    return "online", clean_listing(json.loads(body), dns), ""
  except Exception as error:
    return "unreachable", None, str(error)[:200]


def listing_key(remote):
  """The key a paired host's listing is asked for with: a gateway's own, and
  none for an Omarchy machine, whose listing is the same for every peer."""
  if not (remote or {}).get("gateway") or remote.get("keyless"):
    return None
  return _read(remote_key_path(remote["host"])) or None


def remote_record(host, dns, model, paired, ram_total_gib, last_seen_ms):
  rid = model["recipe"]
  return {
    **model,
    "id": f"{host}/{rid}",
    "host": host,
    "dns": dns,
    "paired": paired,
    "endpoint": f"https://{dns}{SHARE_ROOT}/{rid}/v1",
    "ram_total_gib": ram_total_gib,
    "last_seen_ms": last_seen_ms,
    # Set while the host can't be reached: why, for the line that says so.
    "offline": "",
  }


def survey_network(previous, now=None):
  """Every model shared on the tailnet, plus the ones seen before whose host
  is away now. `previous` is the last network.json."""
  now = now or int(time.time() * 1000)
  status = tailscale_status()
  remotes = load_remotes()
  hosts, models = {}, {}
  me = node_dns((status or {}).get("Self"))
  peers = {}
  for node in ((status or {}).get("Peer") or {}).values():
    dns = node_dns(node)
    if dns and dns != me and node.get("OS") == "linux":
      peers[dns.split(".")[0]] = (dns, node.get("Online") is True)
  for host, remote in remotes.items():
    # A gateway is reached at its own address, tailnet or not: only its
    # answer says whether it's up.
    if remote.get("gateway"):
      peers[host] = (remote["dns"], True)
    else:
      peers.setdefault(host, (remote["dns"], False))
  for host, before in (previous.get("hosts") or {}).items():
    if isinstance(before, dict) and before.get("dns"):
      peers.setdefault(host, (before["dns"], False))
  online = {host: dns for host, (dns, up) in peers.items() if up}
  with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
    answers = dict(zip(online, pool.map(lambda host: fetch_listing(online[host], listing_key(remotes.get(host)), gateway=bool((remotes.get(host) or {}).get("gateway"))), online)))
  for host, (dns, up) in sorted(peers.items()):
    paired = host in remotes
    before = previous.get("hosts", {}).get(host) or {}
    state, listing, error = answers.get(host, ("offline", None, ""))
    if state == "online":
      hosts[host] = {"host": host, "dns": dns, "paired": paired, "state": "online", "error": "", "last_seen_ms": now, "ram_total_gib": listing["ram_total_gib"]}
      # Only what its host runs, or is loading, is on offer: a model it stops
      # leaves the list until it starts again.
      for model in listing["models"]:
        if model["unit"] not in ("active", "activating"):
          continue
        record = remote_record(host, dns, model, connected(remotes.get(host), model["recipe"]), listing["ram_total_gib"], now)
        models[record["id"]] = record
      continue
    if state == "not_sharing" and not paired:
      continue
    last_seen = before.get("last_seen_ms")
    if not paired and not (isinstance(last_seen, (int, float)) and now - last_seen < FORGET_UNPAIRED_MS):
      continue
    hosts[host] = {"host": host, "dns": dns, "paired": paired, "state": "not_sharing" if state == "not_sharing" else "offline" if state == "offline" else "unreachable",
                   "error": error, "last_seen_ms": last_seen, "ram_total_gib": before.get("ram_total_gib")}
    if state == "not_sharing":
      continue
    # Away: its models keep their lines, marked offline, as last seen.
    reason = "offline" if state == "offline" else "unreachable"
    for mid, model in previous.get("models", {}).items():
      if isinstance(model, dict) and model.get("host") == host and isinstance(model.get("recipe"), str) and ID_RE.match(model["recipe"]):
        models[mid] = {**model, "paired": connected(remotes.get(host), model["recipe"]), "offline": reason, "unit": "inactive", "since_ms": None}
  return {
    "schema": NETWORK_SCHEMA, "updated_ms": now, "tailnet": status is not None,
    # Whether `share` can work here: tailscale serve needs MagicDNS and HTTPS
    # certificates. The panel only offers sharing when it can.
    "can_share": bool(me) and bool((status or {}).get("CertDomains")),
    "self": me.split(".")[0] if me else "", "hosts": hosts, "models": models,
  }


def write_network(forget=None):
  """Survey the tailnet and rewrite network.json, which the panel watches."""
  ensure_dir(state_dir())
  with open(os.path.join(state_dir(), "network.lock"), "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    previous = load_network()
    if forget:
      previous["hosts"].pop(forget, None)
      previous["models"] = {mid: m for mid, m in previous["models"].items() if not (isinstance(m, dict) and m.get("host") == forget)}
    network = survey_network(previous)
    write_atomic(network_path(), json.dumps(network, indent=2) + "\n")
  # Pairing, forgetting and every survey pass through here, so pi's extension
  # follows paired hosts' models as status writes make it follow local ones.
  try:
    sync_pi_extension()
  except OSError:
    pass
  return network


def split_remote_id(value):
  host, _, rid = str(value or "").partition("/")
  if not HOST_RE.match(host) or not ID_RE.match(rid):
    raise LocalError("A network model is named host/recipe")
  return host, rid


def resolve_remote(mid, running_only=True):
  """A paired host's model, as its host lists it right now."""
  host, rid = split_remote_id(mid)
  remote = load_remotes().get(host)
  if not connected(remote, rid):
    raise LocalError(f"{host}/{rid} isn't paired. Run: omarchy models pair {host} {rid}")
  state, listing, error = fetch_listing(remote["dns"], listing_key(remote), gateway=bool(remote.get("gateway")))
  if state != "online":
    raise LocalError(f"{host} doesn't share models right now" if state == "not_sharing" else f"{host} isn't reachable{': ' + error if error else ''}")
  for model in listing["models"]:
    if model["recipe"] == rid:
      if running_only and model["unit"] != "active":
        raise LocalError(f"{rid} isn't running on {host}")
      return remote_record(host, remote["dns"], model, True, listing["ram_total_gib"], int(time.time() * 1000))
  raise LocalError(f"{host} doesn't share {rid}")


def short_host(target):
  """An SSH target as people call the machine: no user, no tailnet domain.
  An address stays whole."""
  host = target.rsplit("@", 1)[-1]
  try:
    ipaddress.ip_address(host)
    return host
  except ValueError:
    return host.split(".")[0]


def ssh_command(remote, *argv, interactive=False):
  target = remote.get("ssh") or remote["dns"]
  if not SSH_TARGET_RE.match(target):
    raise LocalError("Not an SSH target")
  # A host met for the first time is trusted on sight, as the tailnet vouches
  # for who it is; one whose key has changed since is still refused.
  options = ["-o", "ConnectTimeout=10", "-o", "StrictHostKeyChecking=accept-new"] + ([] if interactive else ["-o", "BatchMode=yes"])
  # The engine's own command, in /usr/bin wherever it's installed: a command over SSH gets no login PATH.
  return ["ssh", *options, "--", target, shlex.join(["omarchy-local-ai", *argv])]


def cmd_pair(argv):
  parser = argparse.ArgumentParser(prog="omarchy models pair", description="Use the models another machine on your tailnet shares, or a gateway serves")
  parser.add_argument("host", help="its tailnet name, an SSH host that reaches it, or https:// and a gateway's name")
  parser.add_argument("recipe", nargs="?", help="connect just this model; without one, every model it shares")
  args = parser.parse_args(argv)
  target = args.host
  if args.recipe is not None and not ID_RE.match(args.recipe):
    raise LocalError("Not a recipe name")
  if target.startswith("https://"):
    return pair_gateway(target, args.recipe)
  if not SSH_TARGET_RE.match(target):
    raise LocalError("Not a host name")
  # A host already paired has given its key: connecting another of its models
  # needs no SSH.
  if args.recipe:
    with remotes_lock():
      remote = next((r for r in load_remotes().values() if target in (r["host"], r["dns"], r.get("ssh"))), None)
      if remote:
        set_connected(remote, args.recipe, True)
        save_remote(remote)
    if remote:
      write_network()
      say(f"Paired with {remote['host']}/{args.recipe}")
      return 0
  # A gateway paired again, by its name, is asked for its key again: there
  # is no SSH to it.
  gateway = next((r for r in load_remotes().values() if r.get("gateway") and target in (r["host"], r["dns"])), None)
  if gateway:
    return pair_gateway(f"https://{gateway['dns']}")
  say(f"Pairing with {target} over SSH")
  # ssh exits 255 both when nothing answers and when sshd turns down every key
  # offered, so its stderr tells the two apart. On a terminal a key's
  # passphrase can be asked for there; without one (the local models panel pairs this
  # way) nothing can answer a prompt, so ssh asks none.
  result = subprocess.run(ssh_command({"ssh": target, "dns": ""}, "share", "--export", interactive=sys.stdin.isatty()), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
  sys.stderr.write(result.stderr)
  # The local models panel shows an error's first line on the model's line, so that
  # line names the machine short and fits there; the next says what to do.
  name = short_host(target)
  if result.returncode == 255 and "Permission denied" in result.stderr:
    raise LocalError(f"{name} refused this machine's SSH keys\nStart the SSH agent that holds your key (like 1Password's), or authorize a key on {target} in Setup > Security")
  if result.returncode == 255 and "Host key verification failed" in result.stderr:
    # known_hosts keys a host by its name or address, never the login.
    raise LocalError(f"{name}'s SSH host key has changed\nIf it was reinstalled, forget its old key with: ssh-keygen -R {target.rsplit('@', 1)[-1]}")
  if result.returncode == 255:
    raise LocalError(f"Can't reach {name} over SSH\nTurn on SSHD on {target} in Setup > Security")
  if result.returncode != 0:
    raise LocalError(f"Can't run omarchy-local-ai on {name}")
  try:
    export = json.loads(result.stdout.strip().splitlines()[-1])
    host, dns, key = export["host"], export["dns"], export["key"]
  except (ValueError, KeyError, IndexError, TypeError):
    raise LocalError(f"{name} didn't send its sharing details")
  if not HOST_RE.match(str(host)) or not DNS_RE.match(str(dns)) or not isinstance(key, str) or not REMOTE_KEY_RE.fullmatch(key):
    raise LocalError(f"{name} sent an invalid host name or key")
  with remotes_lock():
    if (load_remotes().get(host) or {}).get("gateway"):
      raise LocalError(f"{host} is already a gateway's name\nForget it first: omarchy models forget {host}")
    write_atomic(remote_key_path(host), key, mode=0o600)
    # The same host reached by another name keeps the models it connects.
    remote = load_remotes().get(host) or {"models": []}
    remote.update(host=host, dns=dns, ssh=target, paired_ms=int(time.time() * 1000))
    if args.recipe:
      set_connected(remote, args.recipe, True)
    else:
      remote.pop("models", None)
      remote.pop("disconnected", None)
    save_remote(remote)
  network = write_network()
  shared = [m for m in network["models"].values() if m["host"] == host and m["paired"]]
  if shared:
    say(f"Paired with {host}: " + ", ".join(m["recipe"] + ("" if m["offline"] else f" ({m['unit']})") for m in shared))
  else:
    say(f"Paired with {host}. It shares no models yet; on {host}, run: omarchy models share <recipe>")
  return 0


def pair_gateway(url, rid=None):
  """Pair with a gateway: a server that isn't an Omarchy machine but serves
  the listing and an OpenAI-compatible endpoint per model at its own https
  address, behind keys it issues or none. Its key is asked for here, never
  taken on the command line, and checked against its listing before it's
  stored; no key pairs a gateway that needs none."""
  parts = urllib.parse.urlsplit(url)
  dns = (parts.hostname or "").lower()
  try:
    port = parts.port
  except ValueError:
    port = True
  try:
    ipaddress.ip_address(dns)
    literal = True
  except ValueError:
    literal = False
  if not DNS_RE.match(dns) or literal or port is not None or "@" in parts.netloc or parts.path not in ("", "/") or parts.query or parts.fragment:
    raise LocalError("A gateway is paired by its name alone, like https://models.example.com")
  host = dns.split(".")[0]
  if not HOST_RE.match(host):
    raise LocalError("Not a host name")
  status = tailscale_status() or {}
  machines = {node_dns(node).split(".")[0] for node in [status.get("Self"), *(status.get("Peer") or {}).values()] if node_dns(node)}
  check_gateway_name(host, dns, machines)
  try:
    if sys.stdin.isatty():
      import getpass
      key = getpass.getpass(f"Key for {dns} (Enter if it needs none): ").strip()
    else:
      # A script hands the key over on standard input, or an empty line.
      key = sys.stdin.readline().strip()
  except EOFError:
    key = ""
  if key and not GATEWAY_KEY_RE.fullmatch(key):
    raise LocalError("Not a key: 16 to 4096 letters, digits or -._~+/, no spaces")
  state, listing, error = fetch_listing(dns, key or None, gateway=True)
  if state != "online":
    if error in ("HTTP 401", "HTTP 403") and not key:
      raise LocalError(f"{host} needs a key\nAsk for one from whoever runs {dns}, then: omarchy models pair https://{dns}")
    if error in ("HTTP 401", "HTTP 403"):
      raise LocalError(f"{host} refused the key\nAsk for another key from whoever runs {dns}")
    raise LocalError(f"Can't reach {host}{': ' + error if error else ''}")
  with remotes_lock():
    # Checked again under the lock: another pairing may have taken the name.
    check_gateway_name(host, dns, machines)
    remote = load_remotes().get(host) or {"models": []}
    write_atomic(remote_key_path(host), key or KEYLESS, mode=0o600)
    remote.update(host=host, dns=dns, gateway=True, paired_ms=int(time.time() * 1000))
    if key:
      remote.pop("keyless", None)
    else:
      remote["keyless"] = True
    if rid:
      set_connected(remote, rid, True)
    else:
      remote.pop("models", None)
      remote.pop("disconnected", None)
    save_remote(remote)
  network = write_network()
  shared = [m for m in network["models"].values() if m["host"] == host and m["paired"]]
  if shared:
    say(f"Paired with {host}: " + ", ".join(m["recipe"] + ("" if m["offline"] else f" ({m['unit']})") for m in shared))
  else:
    say(f"Paired with {host}. It offers no running models to this key")
  return 0


def check_gateway_name(host, dns, machines):
  """A gateway goes by its name's first label, which mustn't be a tailnet
  machine's, an SSH pairing's or another gateway's: their models and keys
  would be mixed up."""
  existing = load_remotes().get(host)
  if host in machines or (existing and not existing.get("gateway")):
    raise LocalError(f"{host} is already a machine's name on your tailnet")
  if existing and existing["dns"] != dns:
    raise LocalError(f"{host} is already the name of the gateway at {existing['dns']}\nForget it first: omarchy models forget {host}")


def cmd_forget(argv):
  parser = argparse.ArgumentParser(prog="omarchy models forget", description="Unpair a host, or disconnect one of its models with host/recipe")
  parser.add_argument("host", help="host, or host/recipe for just that model")
  args = parser.parse_args(argv)
  host = args.host
  if "/" in host:
    host, rid = split_remote_id(host)
    with remotes_lock():
      remote = load_remotes().get(host)
      if not connected(remote, rid):
        say(f"{host}/{rid} isn't paired")
        return 0
      # The last model disconnected unpairs the host, dropping its key. A
      # gateway's lines go with it: it can't be paired again over SSH, which
      # an unpaired line would offer.
      gone = None
      if set_connected(remote, rid, False):
        save_remote(remote)
      else:
        unpair(host)
        gone = host if remote.get("gateway") else None
    write_network(forget=gone)
    say(f"Disconnected {host}/{rid}")
    return 0
  if not HOST_RE.match(host):
    raise LocalError("Not a host name")
  with remotes_lock():
    unpair(host)
  write_network(forget=host)
  say(f"Forgot {host}")
  return 0


def cmd_network(argv):
  parser = argparse.ArgumentParser(prog="omarchy models network", description="List the models shared on your tailnet")
  parser.add_argument("--json", action="store_true")
  parser.add_argument("--write", action="store_true", help=argparse.SUPPRESS)
  args = parser.parse_args(argv)
  network = write_network()
  if args.write:
    return 0
  if args.json:
    print(json.dumps(network, indent=2))
    return 0
  if not network["tailnet"] and not network["models"]:
    say("This machine isn't on a tailnet. Run: tailscale up")
    return 0
  if not network["models"]:
    say("No machine on your tailnet shares a model. On one that runs a model: omarchy models share <recipe>")
  for mid, model in sorted(network["models"].items()):
    state = model["offline"] or {"active": "running", "activating": "loading", "deactivating": "stopping"}.get(model["unit"], model["unit"])
    pairing = "" if model["paired"] else f" · pair with: omarchy models pair {model['host']} {model['recipe']}"
    say(f"{mid} ({model['name']}): {state} · context {model['ctx']}{pairing}")
  return 0


# The provider local models are listed under, in pi's own extension and in the
# launch overlays, so the two are one provider rather than two to pick from. A
# paired host's models get their own, suffixed with the host.
OVERLAY_PROVIDER = "omarchy-local"


def overlay_target(rid=None):
  """The running model an overlay points at: a local recipe, or host/recipe
  on a paired machine of the tailnet."""
  if rid and "/" in rid:
    model = resolve_remote(rid)
    if model.get("kind", "text") != "text":
      raise LocalError(f"{rid} is an image model; agents run on text models")
    return remote_target(model)
  record = external_models().get(rid)
  if record:
    state, models = probe_server(dict(record), _read(external_key_path(rid)) or None, record["model"])
    if state == "needs_key":
      target = shlex.join([server_url(record), record["model"]])
      raise LocalError(f"The server needs a valid key\nEnter it again with: omarchy models add {target}")
    if state == "pending":
      raise LocalError(f"{record.get('name') or rid} isn't running or is still loading\nCheck {runtime_name(record.get('runtime'))} and try again")
    if state == "no_chat":
      raise LocalError(f"{server_url(record)} doesn't take chat completions, which agents need")
    if not models:
      raise LocalError(f"{server_url(record)} doesn't serve {record['model']}")
    ensure_local_proxy()
    return external_target(rid, record)
  return local_target(resolve_model(rid, running_only=True))


def remote_target(model):
  """A paired host's model, from its listing or network.json, as an overlay target."""
  return {
    "provider": f"{OVERLAY_PROVIDER}-{model['host']}",
    "provider_name": f"Omarchy model on {model['host']}",
    "base_url": model["endpoint"],
    "key_path": remote_key_path(model["host"]),
    "model": model["recipe"],
    "name": model["name"],
    "ctx": model["ctx"],
    # A host that doesn't publish its cap yet gets the old default.
    "max_tokens": model.get("max_tokens") or min(DEFAULT_MAX_OUTPUT_TOKENS, model["ctx"] or DEFAULT_MAX_OUTPUT_TOKENS),
    "input": model["input"],
    "reasoning_efforts": model.get("reasoning_efforts"),
    "file": f"{model['host']}--{model['recipe']}",
  }


def local_target(manifest):
  rid = manifest["recipe_id"]
  if manifest_kind(manifest) != "text":
    raise LocalError(f"{rid} is an image model; agents run on text models")
  return {
    "provider": OVERLAY_PROVIDER,
    "provider_name": "Omarchy local model",
    "base_url": endpoint(rid),
    "key_path": key_path(),
    "model": rid,
    "name": manifest["recipe"].get("name", rid),
    "ctx": manifest["variant"]["ctx"],
    "max_tokens": max_output_tokens(manifest),
    "input": model_inputs(manifest),
    "reasoning_efforts": manifest["recipe"].get("reasoning_efforts"),
    "file": rid,
  }


def pi_thinking_levels(efforts):
  """pi's thinkingLevelMap for a model whose chat template takes only `efforts`: each of pi's
  levels sends the nearest effort the template takes, the higher of two as near, so none is
  refused. pi offers xhigh and max only where mapped, so those are mapped only when taken."""
  rank = {effort: index for index, effort in enumerate(REASONING_EFFORTS)}
  taken = sorted((effort for effort in efforts if effort in rank), key=rank.get)
  if not taken:
    return None
  levels = {level: min(taken, key=lambda effort: (abs(rank[effort] - rank[level]), -rank[effort]))
            for level in ("minimal", "low", "medium", "high")}
  levels.update({level: level for level in ("xhigh", "max") if level in taken})
  return levels


def pi_model(target):
  model = {
    "type": "chat",
    "id": target["model"],
    "name": target["name"],
    "baseUrl": target["base_url"],
    "reasoning": True,
    "input": target["input"],
    "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
    "contextWindow": target["ctx"],
    "maxTokens": target["max_tokens"],
  }
  levels = pi_thinking_levels(target.get("reasoning_efforts") or [])
  if levels:
    model["thinkingLevelMap"] = levels
  return model


def pi_provider_source(header, targets):
  """A pi extension registering these models, each at its own endpoint, under
  their providers: this machine's, and one per paired host with its key."""
  providers = {}
  for target in targets:
    providers.setdefault(target["provider"], {
      "name": target["provider_name"],
      "apiKey": "!cat -- " + shlex.quote(target["key_path"]),
      "api": "openai-completions",
      "models": [],
    })["models"].append(pi_model(target))
  registrations = "".join(f"  pi.registerProvider({json.dumps(name)}, {json.dumps(provider, indent=2)});\n" for name, provider in providers.items())
  return f"// {header}\nexport default function (pi) {{\n{registrations}}}\n"


def local_targets():
  """Every model set up here as an overlay target. A manifest that can't be
  read as one is left out rather than costing the others their line."""
  targets = []
  for rid in known_models():
    try:
      targets.append(local_target(load_model(rid)))
    except (KeyError, TypeError, AttributeError, LocalError):
      pass
  # Not while something else may have the port they're reached at: it would be sent the key.
  added = external_models()
  return targets + ([external_target(rid, record) for rid, record in added.items()] if added and local_proxy_state()[0] else [])


def remote_targets():
  """Every paired host's connected model this machine has seen, as overlay
  targets, whether or not its host answers right now: like a stopped local
  model, it keeps its place in the picker."""
  remotes = load_remotes()
  targets = []
  for model in load_network()["models"].values():
    try:
      # An image model is for Fantasi, not an agent. A line seen at another
      # address than the host's pairing has now is stale: its key is for the
      # pairing's address alone.
      if model.get("paired") and model["host"] in remotes and model.get("dns") == remotes[model["host"]]["dns"] and model.get("kind", "text") == "text":
        targets.append(remote_target(model))
    except (KeyError, TypeError, AttributeError):
      pass
  return sorted(targets, key=lambda target: (target["provider"], target["model"]))


def pi_extension_path():
  return os.path.join(home(), ".pi", "agent", "extensions", "omarchy-local.ts")


def sync_pi_extension():
  """Keep pi's own extension listing every model set up here and every paired
  host's, so plain `pi`, its /model picker and a default of
  omarchy-local/<recipe> or omarchy-local-<host>/<recipe> reach each one at
  its current endpoint with the current key, with nothing written by hand.
  Only where pi has made its folder; it goes when the last model does."""
  if not os.path.isdir(os.path.join(home(), ".pi", "agent")):
    return
  # Status and network writes both sync, so collecting and writing hold a
  # lock of their own: an older list can't land over a newer one.
  ensure_dir(state_dir())
  with open(os.path.join(state_dir(), "pi.lock"), "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    path = pi_extension_path()
    targets = local_targets() + remote_targets()
    if not targets:
      if os.path.exists(path):
        os.unlink(path)
      return
    source = pi_provider_source("Generated by omarchy-models for every model set up here or paired on the tailnet; rewritten as they change.", targets)
    if _read(path) != source.strip():
      write_atomic(path, source)


def pi_overlay(rid=None):
  """A pi extension for a launch on a running model. It lists the rest of its
  provider's models too, as pi's own extension does, so loading it over that
  one leaves the /model picker whole; the launch picks this one with --model."""
  target = overlay_target(rid)
  siblings = local_targets() if target["provider"] == OVERLAY_PROVIDER else remote_targets()
  targets = [target] + [other for other in siblings if other["provider"] == target["provider"] and other["model"] != target["model"]]
  source = pi_provider_source("Generated by omarchy-models overlay for `omarchy agent --local`; rewritten on every launch.", targets)
  # One file per model: launches of two models close together must not
  # swap each other's overlay before their agents read it.
  path = os.path.join(config_dir(), "overlays", f"pi-{target['file']}.ts")
  write_atomic(path, source)
  return path, target["provider"], target["model"]


# llama.cpp and other servers without a --max-tokens of their own put no cap on a reply, so this
# is the agent's alone. Every model is set up to think, and at high effort a thinking model can
# spend more than 16k tokens before its first word of answer: a smaller cap cuts the turn off
# mid-thought. 64k matches the cap the shipped tensorfold recipes enforce.
DEFAULT_MAX_OUTPUT_TOKENS = 65536


def max_output_tokens(manifest):
  """The reply cap the server enforces, so agents never ask for less (or more) than it allows."""
  args = manifest["recipe"].get("server", {}).get("args", []) + manifest["variant"].get("args", [])
  value = None
  for index, arg in enumerate(args):
    if arg == "--max-tokens" and index + 1 < len(args):
      value = args[index + 1]
    elif arg.startswith("--max-tokens="):
      value = arg.split("=", 1)[1]
  try:
    tokens = int(value)
  except (TypeError, ValueError):
    tokens = 0
  tokens = tokens if tokens > 0 else DEFAULT_MAX_OUTPUT_TOKENS
  ctx = manifest["variant"].get("ctx")
  return min(tokens, ctx) if ctx else tokens


def model_inputs(manifest):
  return list(manifest["recipe"].get("input", ["text"]))


def opencode_overlay(rid=None):
  target = overlay_target(rid)
  overlay = {
    "$schema": "https://opencode.ai/config.json",
    "provider": {
      target["provider"]: {
        "npm": "@ai-sdk/openai-compatible",
        "name": target["provider_name"],
        "options": {"baseURL": target["base_url"], "apiKey": "{file:" + target["key_path"] + "}"},
        "models": {target["model"]: {
          "name": target["name"],
          "limit": {"context": target["ctx"], "output": target["max_tokens"]},
          "attachment": "image" in target["input"],
          "modalities": {"input": target["input"], "output": ["text"]},
        }},
      }
    },
  }
  path = os.path.join(config_dir(), "overlays", f"opencode-{target['file']}.json")
  write_atomic(path, json.dumps(overlay, indent=2) + "\n")
  return path, target["provider"], target["model"]


def qwen_overlay(rid=None):
  """What Qwen Code is launched with: it takes an OpenAI-compatible endpoint
  from flags and its key from the environment, so this is the endpoint, the
  model and where the key is, for the launcher to read. No key in it."""
  target = overlay_target(rid)
  overlay = {
    "baseUrl": target["base_url"],
    "model": target["model"],
    "name": target["name"],
    "keyFile": target["key_path"],
    "contextWindow": target["ctx"],
    "maxTokens": target["max_tokens"],
  }
  path = os.path.join(config_dir(), "overlays", f"qwen-{target['file']}.json")
  write_atomic(path, json.dumps(overlay, indent=2) + "\n")
  return path, target["provider"], target["model"]


OVERLAYS = {"pi": lambda rid: pi_overlay(rid), "opencode": lambda rid: opencode_overlay(rid), "qwen": lambda rid: qwen_overlay(rid)}


def cmd_overlay(argv):
  parser = argparse.ArgumentParser(prog="omarchy models overlay")
  parser.add_argument("agent", choices=tuple(OVERLAYS))
  parser.add_argument("recipe", nargs="?", help="the running model, or host/recipe on a paired machine (default: the last one started here)")
  args = parser.parse_args(argv)
  for line in OVERLAYS[args.agent](args.recipe):
    print(line)
  return 0


def cmd_logs(argv):
  parser = argparse.ArgumentParser(prog="omarchy models logs")
  parser.add_argument("recipe", nargs="?", help="the model (default: the last one started)")
  parser.add_argument("-n", "--lines", type=int, default=200)
  args = parser.parse_args(argv)
  rid = args.recipe or last_model_id()
  if not rid or not ID_RE.match(rid):
    raise LocalError("Name the model: omarchy models logs <recipe>")
  refuse_external(rid)
  # A first setup or start that failed keeps its reason, and its peer, in its installing record.
  installing = load_installing(rid) or {}
  error = _read(error_path(rid)) or installing.get("error", "")
  if error:
    say(f"Last error: {error}")
    say("")
  # Its setup's log while it's being set up or failed to be, then the model's own.
  for unit, what in ((install_unit(rid), "setup"), (unit_name(rid), "model")):
    out = subprocess.run(["journalctl", "--user", "-q", "-u", unit, "-n", str(args.lines), "--no-pager"], capture_output=True, text=True).stdout.strip()
    if out:
      say(f"== {rid}: {what} log on this machine ({unit})")
      say(out)
      say("")
  try:
    setup = pair_manifest(rid).get("pair")
  except LocalError:
    setup = installing.get("pair")
  if setup:
    say(f"== {rid}: rank 1 on {setup['host']}")
    result = pair_ssh(setup["peer"], f"podman logs --tail {int(args.lines)} {shlex.quote(worker_name(rid))} 2>&1", check=False, timeout=30)
    say((result.stdout or result.stderr).strip() or "(no log there)")
  return 0


def cmd_dismiss(argv):
  """Forget why a model last failed, once its logs have been read: the panel drops the error from
  its line. The journal keeps the log itself."""
  parser = argparse.ArgumentParser(prog="omarchy models dismiss")
  parser.add_argument("recipe")
  args = parser.parse_args(argv)
  rid = resolve_model(args.recipe)["recipe_id"]
  clear_error(rid)
  # A unit left failed reads as stopped unexpectedly until it is reset.
  if not unit_active(rid):
    systemctl("reset-failed", unit_name(rid))
  write_status(load_catalog(), machine_profile())
  return 0


def cmd_resolve(argv):
  parser = argparse.ArgumentParser(
    prog="omarchy-local-ai resolve",
    description="Print the endpoint of a model on this machine as JSON, starting the model if it isn't running",
  )
  parser.add_argument("kind", choices=KINDS)
  parser.add_argument("--model", help="the model to use (default: a running one, else the first set up)")
  args = parser.parse_args(argv)

  def running(rid):
    return unit_props(rid, "ActiveState").get("ActiveState") == "active"

  rids = [rid for rid in known_models() if manifest_kind(load_model(rid)) == args.kind and args.model in (None, rid)]
  if not rids:
    if args.model:
      raise LocalError(f"{args.model} is not an installed {args.kind} model. Set one up with: omarchy models use {args.model}")
    raise LocalError(f"No {args.kind} model is set up. Run: omarchy models use best {args.kind}")
  rid = next(filter(running, rids), rids[0])
  if not running(rid):
    # What the start says goes to stderr: stdout is the endpoint's.
    with contextlib.redirect_stdout(sys.stderr):
      say(f"Starting {rid}")
      if cmd_start([rid]) == 0:
        # Waits for a start systemd was already making, which cmd_start leaves to it.
        systemctl("start", unit_name(rid))
    if not running(rid):
      raise LocalError(f"{rid} didn't start. See why with: omarchy models logs {rid}")
  print(json.dumps({"label": rid, "endpoint": endpoint(rid), "key_file": key_path()}))
  return 0


COMMANDS = {
  "use": cmd_use,
  "list": cmd_list,
  "status": cmd_status,
  "start": cmd_start,
  "stop": cmd_stop,
  "hold": cmd_hold,
  "update": cmd_update,
  "remove": cmd_remove,
  "discover": cmd_discover,
  "add": cmd_add,
  "share": cmd_share,
  "network": cmd_network,
  "pair": cmd_pair,
  "forget": cmd_forget,
  "logs": cmd_logs,
  # Plumbing for the panel, omarchy agent, omarchy media, omarchy update and catalog
  # maintainers; they run but aren't listed.
  "profile": cmd_profile,
  "memory": cmd_memory,
  "refresh": cmd_refresh,
  "dismiss": cmd_dismiss,
  "validate": cmd_validate,
  "lock": cmd_lock,
  "mirror-check": cmd_mirror_check,
  "overlay": cmd_overlay,
  "resolve": cmd_resolve,
  "link": cmd_link,
  "link-worker": cmd_link_worker,
  "share-proxy": cmd_share_proxy,
}

SUMMARIES = {
  "use": "Set up and run a model, best for this machine or a named recipe",
  "list": "List recipes and which fit this machine",
  "status": "Show the models that are set up, and whether a better one is recommended",
  "start": "Start a model that's set up, the last one started by default",
  "stop": "Stop a model, or every running one",
  "hold": "Hold models as in use until standard input closes",
  "update": "Update a model that's set up to the catalog's runtime, weights and settings",
  "remove": "Remove a model's weights, manifests and unused image",
  "discover": "Find models served on this machine by something other than Omarchy",
  "add": "Use a model another server on this machine already runs",
  "share": "Share a model with the other machines on your tailnet, or stop with --off",
  "network": "List the models shared on your tailnet, including hosts that are offline",
  "pair": "Pair with a machine over SSH, or a gateway by its https name, to use the models it shares",
  "forget": "Unpair a machine and drop its models",
  "logs": "Show a model's logs, and its other half's on a paired Spark",
  "link": "Show the Spark cabled to this one; 'link setup <peer>' prepares both",
}


def usage():
  lines = ["Usage: omarchy models <command> [args]", ""]
  lines += [f"  {name:<10} {summary}" for name, summary in SUMMARIES.items()]
  lines += ["", "Run omarchy models <command> --help for its arguments."]
  return "\n".join(lines)


def main(argv):
  if not argv or argv[0] in ("-h", "--help", "help"):
    print(usage())
    return 0 if argv else 1
  command, argv = argv[0], argv[1:]
  if command not in COMMANDS:
    print(f"Unknown command: {command}\n\n{usage()}", file=sys.stderr)
    return 1
  try:
    return COMMANDS[command](argv)
  except LocalError as error:
    # On a terminal the error ends output from ssh, podman and the like, so it
    # gets a line of space and a red label to stand apart from it.
    if sys.stderr.isatty():
      print(f"\n\033[1;31mError:\033[0m {error}", file=sys.stderr)
    else:
      print(f"Error: {error}", file=sys.stderr)
    return 1
  except KeyboardInterrupt:
    return 130
