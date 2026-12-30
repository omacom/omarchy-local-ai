# AMD `gfx1151` Native HIP Blueprint (`tensorfold-hip`)

This document is the architecture, memory-budgeting, security-contract, empirical verification, and PR 2 activation blueprint for running [TensorFold](https://github.com/ashhart/TensorFold)'s native Zig + HIP engine (`tensorfold-native`) on AMD RDNA 3.5 unified-memory APUs (`gfx1151`: **Ryzen AI Max+ 395 / Strix Halo** and **Ryzen AI Max+ PRO 495 / Gorgon Halo**) inside `omarchy-local-ai`.

---

## 1. Architecture & Target Hardware

### Hardware class (`amd-strix-halo` / `gfx1151`)

| Property | Ryzen AI Max+ 395 (Strix Halo) | Ryzen AI Max+ PRO 495 (Gorgon Halo) |
| --- | --- | --- |
| ISA / KFD target | `gfx1151` (RDNA 3.5, Wave32, WMMA11, BF16) | `gfx1151` (RDNA 3.5, Wave32, WMMA11, BF16) |
| `omarchy-local-ai` GPU family | `amd-strix-halo` | `amd-strix-halo` |
| Typical RAM SKUs | 64 GB / 128 GB | 128 GB / 192 GB |
| Peak unified bandwidth | ~256 GB/s (LPDDR5X-8000, 256-bit) | ~256–273 GB/s (LPDDR5X, 256-bit) |
| Linux GPU device nodes | `/dev/kfd`, `/dev/dri/renderD*` | `/dev/kfd`, `/dev/dri/renderD*` |

Both Strix Halo (395+) and Gorgon Halo (495+) share the exact `gfx1151` ISA and map to `amd-strix-halo` in `agent_local.py` (`GFX_FAMILIES["gfx1151"] = "amd-strix-halo"`). One compiled `tensorfold-hip` image built with `-Dgpu=gfx1151 -Dcpu=x86_64_v3` serves both chips cleanly.

### Image design (`images/tensorfold-hip/Containerfile`)

- The build pins the Arch Linux base by digest, official Zig `0.17.0` (`x86_64-linux`) by SHA-256, `ashhart/TensorFold` `v1.5.0` (`639320983c420aee853bdbc6d139e73675a6d1f4`), `mlc-ai/xgrammar` `v0.2.8` (`97787376faee5ed8466cfad57c99855e4ce2f6aa`, submodule `dlpack` `bbd2f4d32427e548797929af08cfe2a9cbb3cf12`), `libjpeg-turbo` `3.1.4.1`, and `libwebp` `1.6.0`. Arch packages come from the mirrors at build time. The hardware tests used ROCm 10.2. Check `/opt/tensorfold/LICENSES/arch/PACKAGES.txt` in the published image for the actual package versions.
- **Single-GPU stripped binary**: Built via `zig build -Dgpu=gfx1151 -Dcpu=x86_64_v3 -Doptimize=fast -Dstrip=true -Dversion=1.5.0 -Dhipcc=/opt/rocm/bin/hipcc -Dhip-include=/opt/rocm/include -Dhip-device-lib=/opt/rocm/amdgcn/bitcode`. Only `gfx1151` `.hsaco` code objects are embedded in `/opt/tensorfold/bin/tensorfold-native`, and TensorFold's HIP runtime (`zig/src/hip/policy.zig`) automatically enables the RDNA 3.5 single-GPU default (`prefill_step = 4096`).
- **Structured output & vision codecs**: `libtfgrammar.so` is built in the separate non-`-Dgpu` step (`zig build grammar -Dxgrammar=/src/xgrammar`) and installed alongside `libturbojpeg.so.0` and `libwebpdecoder.so.3` in `/opt/tensorfold/lib/` (`../lib` relative to the executable, matching `zig/src/platform/optional_libraries.zig`).
- **Self-contained ROCm runtime on `scratch`**: The final image stages the selected runtime files onto `FROM scratch`: `libamdhip64.so`, `libhsa-runtime64.so`, `libamd_comgr.so`, `libhiprtc.so`, `librocblas.so`, `libhipblaslt.so`, `libMIOpen.so`, `rocm-device-libs` bitcode, and `gfx1151`-filtered `rocblas/library`, `hipblaslt/library/gfx1151`, and `miopen/db` files. Hosts do **not** need `hip-runtime-amd` or any ROCm userspace installed — only the Linux kernel `amdgpu`/`amdkfd` driver (`/dev/kfd` and `/dev/dri/renderD*`).
- **Runtime environment & licenses**: Bakes `TENSORFOLD_MEMORY_RESERVE_GIB=9`, `TENSORFOLD_NO_UPDATE_CHECK=1`, `HF_HUB_OFFLINE=1`, `HOME=/tmp`, `TMPDIR=/tmp`, `XDG_CACHE_HOME=/tmp/cache`, and MIOpen cache paths under `/tmp`. Uses `pacman -Qoq` to list staged Arch packages in `PACKAGES.txt` and copies their available license directories plus `/usr/share/licenses/spdx/` alongside TensorFold, xgrammar, dlpack, libjpeg-turbo, and libwebp notices under `/opt/tensorfold/LICENSES/`.

---

## 2. Memory Budgeting (128 GB vs 192 GB / 176.6 GiB GTT)

On unified-memory AMD APUs, `omarchy-local-ai` computes the GPU memory ceiling (`gpu_memory_ceiling_gib` in `agent_local.py`) as:

```text
gpu_ceiling_gib = max(current_gtt_plus_vram, uma_vram_gib + max(0, linux_ram_gib - desktop_reserve_gib))
```

where `desktop_reserve_gib` is **8 GiB** on the full desktop and **6 GiB** in Tiny mode (`omarchy system tiny on`). `omarchy-local-ai use` raises `ttm.pages_limit` (via the Omarchy helper) to `ram_bytes - desktop_reserve` so GTT can address nearly all system RAM.

Inside the container, TensorFold's HIP admission planner (`zig/src/hip/admission.zig`) detects an integrated GPU without a fixed discrete carve-out (`source = .host`, `policy = .host_shared`), reads `/proc/meminfo`, and applies `TENSORFOLD_MEMORY_RESERVE_GIB` (or an explicit cap via `TENSORFOLD_HIP_MEMORY_LIMIT_GB`). The image sets `TENSORFOLD_MEMORY_RESERVE_GIB=9` (matching `images/tensorfold` and `images/tensorfold-inkling2`), preventing TensorFold's default 10% unified-memory reserve from setting aside ~12.2 GiB on 128 GB Strix Halo or ~18.5 GiB on 192 GB Gorgon Halo and giving that headroom back to the prompt cache.

### Platform budgets

| Platform | Total RAM | Typical Linux-visible RAM (`MemTotal`) | Desktop ceiling (`-8 GiB` reserve) | Tiny ceiling (`-6 GiB` reserve) | Practical model + KV + prompt-cache budget |
| --- | --- | --- | --- | --- | --- |
| **Strix Halo 64 GB** | 64 GB | ~60–62 GiB (with 0.5–4 GiB UMA) | ~54 GiB | ~56 GiB | Up to ~52 GiB peak (e.g., Qwen4 35B-A3B, future Muse Glimmer 1.5) |
| **Strix Halo 128 GB** | 128 GB | ~122–125 GiB (0.5–4 GiB UMA) | ~116 GiB | ~118 GiB | Up to ~114 GiB peak (Qwen4 35B-A3B + 24 GiB prompt cache; Qwen3.8-Flash-Next 262K @ ~89 GiB) |
| **Gorgon Halo 192 GB** | 192 GB | ~184.6 GiB (`MemTotal`, ~8 GiB UMA/firmware) | **~176.6 GiB GTT** | **~178.6 GiB GTT** | Up to ~174 GiB peak (128 GB models with large multi-stream prompt caches, plus future 150–170 GiB MoE checkpoints such as DeepSeek V4.1 Flash) |

### Operational rules for unified memory

1. **Keep disk prompt-cache / spill off (`--prompt-cache-disk` & `--spill-gib` reserved)**: `tensorfold-native 1.5.0` removed `--spill-gib` (passing `--spill-gib 0` exits with code 2) and instead exposes optional disk caching via `--prompt-cache-disk DIR` (and `--workspace DIR --workspace-state DIR`), which are disabled by default. Because `HOME=/tmp` and `TMPDIR=/tmp` are a RAM-backed `tmpfs` under `ReadOnly=true`, writing prompt caches or conversation spills to `/tmp` would double-consume unified memory (`ashhart/TensorFold#7447`). `runtimes/tensorfold-hip.toml` omits `--spill-gib` from `command` and keeps `--spill-gib`, `--prompt-cache-disk`, `--workspace`, and `--workspace-state` in `reserved` as forward guards.
2. **BIOS UMA carve-out**: Keep BIOS UMA frame buffer minimal (0.5–4 GiB, or "Auto") so Linux owns the unified pool via TTM/GTT. Large static BIOS carve-outs fragment memory between host RAM (used for TensorFold's prompt cache and mmap'd n-gram tables) and GPU VRAM.
3. **`tmpfs = "/tmp"` (and optional `memlock`)**: `tmpfs = "/tmp"` provides the writable scratch/cache mount for MIOpen DBs, `HOME`, and `TMPDIR` under `ReadOnly=true`. Do **not** set `memlock = "unlimited"` in `runtimes/tensorfold-hip.toml` for single-node serving: rootless Podman cannot raise a user session's finite hard `RLIMIT_MEMLOCK` (and `omarchy-local-ai` only checks/configures host `limits.conf` for paired runtimes), matching `runtimes/voice-rocm.toml`.

---

## 3. Security Contract

PR 2 must enforce the [local model engine contract](engine.md) when it activates this image. The image alone does not configure Podman or authentication.

| Control | Enforcement |
| --- | --- |
| **Rootless container** | Rootless Podman (`crun`), no `privileged`, no host IPC/PID/network |
| **Network isolation** | Internal Podman network (`--network none` in CI checks; loopback-only port publish `127.0.0.1:<port>` at runtime); `TENSORFOLD_NO_UPDATE_CHECK=1` and `HF_HUB_OFFLINE=1` baked into image, and `--no-update-check` locked in `command` |
| **Read-only filesystem** | `ReadOnly=true` rootfs and read-only `/models` mount; writable `tmpfs` at `/tmp` only (`run = { ..., tmpfs = "/tmp" }`). Image sets `HOME=/tmp`, `TMPDIR=/tmp`, `XDG_CACHE_HOME=/tmp/cache`, `MIOPEN_USER_DB_PATH=/tmp/miopen`, `MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen-cache` |
| **Capabilities & privilege** | `DropCapability=all` (`CapEff: 0`), `NoNewPrivileges=true` |
| **Device allowlist** | `devices = ["render", "kfd"]`, `group_add = "keep-groups"`, `tmpfs = "/tmp"` |
| **Authentication** | Host-generated mode-0600 Podman secret injected as `TENSORFOLD_API_KEY` (never on cmdline, never in unit files). Post-start verification asserts 401 without key / wrong key and 200 with key on `/v1/models` advertising the recipe ID |
| **Reserved flags & env** | Runtime reserves `--host`, `--port`, `--spill-gib`, `--prompt-cache-disk`, `--workspace`, `--workspace-state`, `--api-key`, `--api-key-file`, `--allowed-host`, `--allowed-origin`, `--learn`, `--learn-conversations`, `--learn-daily-gib`, `--learn-dir`, `--learn-gib`, `--learn-min-free-gib`, `--learn-reclaim-others`, `--recall`, `--recall-dir`, `--recall-gib`, `--recall-read-only`, `--record`, `--dashboard`, `--metrics-open`, `--speed-up`, `--vision-urls`, `--tp`, `--rank`, `--master`, `TENSORFOLD_API_KEY`, `TENSORFOLD_NO_UPDATE_CHECK`, `TENSORFOLD_MEMORY_RESERVE_GIB`, `TENSORFOLD_HIP_MEMORY_LIMIT_GB`, `TENSORFOLD_HIP`, `HF_HUB_OFFLINE`, `HF_TOKEN` |

---

## 4. Upstream TensorFold `v1.5.0` HIP Family Support Matrix & Empirical Verification

From `zig/src/native/hip.zig` in `ashhart/TensorFold@v1.5.0` (`63932098`) and live hardware testing:

| Model family | Upstream `v1.5.0` HIP status | Notes |
| --- | --- | --- |
| **Qwen4 35B-A3B** (`qwen4_moe` -> `qwen4_exp`) | **Supported now (empirically verified)** | Live-verified on a 192 GB AMD Ryzen AI Max+ PRO 495 (`gfx1151`): `Qwen4-35B-A3B-TFQ-4.60 + DFlash2`, 5.2 s load, 26.2 GiB RAM, 96.6–100.2 tok/s short decode, 2054–2151 tok/s prefill, 83.5 tok/s 32K long decode, 188.5 tok/s edit, bit-exact drafted parity (`SHA 896c01b9ee8d`), strict JSON via bundled `libtfgrammar.so` |
| **Qwen3.8 Flash Next** (`flashnext` / `qwen4_exp`) | **Supported now** | Native HIP kernels (`mlx-q3g32`, `mlx-q4g32`, `mlx-q4g64`, `mlx-q6g32`, `mlx-q8g64`, `tfq6`, `modelopt-mixed`, `exl3`) + MTP head (text-only on HIP in `v1.5.0`; `flashnext/hip/native.zig` returns `vision = null`) |
| **Qwen3.8 27B / Qwen3.5** (`qwen3_5`, `qwen3_5_moe`) | **Supported now** *(Qwen3.8-27B retired in catalog)* | Native HIP MLX 2–8 bit + DFlash2 `--drafter` + Qwen-VL `--vision`. Note: `recipes/qwen3.8-27b-tensorfold.toml` is already marked `retired = true` in the catalog, superseded by Qwen4 35B-A3B |
| **Nemotron 3.5** (`nemotron_h`) | **Supported now** | Native HIP kernels (`mlx-q4g64`–`mlx-q8g64`) |
| **Qwen3 / Mistral3 / OCR** (`qwen3`, `mistral3`, `glm_ocr`, `dots_ocr`, `nemotron_parse`, `lighton_ocr`) | **Supported now** | Uses bundled `librocblas`, `libhipblaslt`, `libMIOpen` |
| **Muse Glimmer 1.5** | **Pending upstream HIP** | CUDA path exists in `v1.5.0`; parallel upstream TensorFold HIP PR work underway — activate once HIP family registers in `native/hip.zig` |
| **DeepSeek V4.1 Flash** | **Pending upstream HIP** | Served on 192 GB Gorgon Halo via `gufo-0.44` today; parallel upstream TensorFold HIP PR work underway — activate once TensorFold HIP adds DeepSeek family |

### Empirical Verification Summary

1. **Clean-room host verification (192 GB `gfx1151` host without host ROCm userspace)**: Verified on a host with **no** `hip-runtime-amd`, `rocblas`, `hipblaslt`, or `miopen-hip` packages installed. Under `--read-only --cap-drop=ALL --security-opt=no-new-privileges --network=none --tmpfs /tmp`, `tensorfold-native capabilities --json` reported `"backends": ["hip"]` and detected all **6 bundled optional libraries** (`rocBLAS`, `hipBLASLt`, `MIOpen`, `libjpeg-turbo` with `usable: true`, `libwebp` with `usable: true`, and `TensorFold grammar`).
2. **Live `gfx1151` inference & parity (192 GB AMD Ryzen AI Max+ PRO 495 / Gorgon Halo)**:
   - Model: `Qwen4-35B-A3B-TFQ-4.60` + `DFlash2` drafter (`qwen4_moe` routed through `qwen4_exp` HIP kernels).
   - Load time: **5.2 s**, resident memory: **26.2 GiB**.
   - Throughput: **96.6–100.2 tok/s** short decode, **2054–2151 tok/s** prefill, **83.5 tok/s** at 32K context, **188.5 tok/s** edit workload.
   - Correctness: **bit-exact drafted parity** (`SHA 896c01b9ee8d`) between drafted and non-drafted decode, and **strict JSON schema** enforcement verified via bundled `libtfgrammar.so`.

---

## 5. PR 2 Activation Plan

After PR 1 merges and `.github/workflows/images.yml` publishes `ghcr.io/omacom/omarchy-local-ai/tensorfold-hip@sha256:<DIGEST>`, the activation PR adds `runtimes/tensorfold-hip.toml`, `reviews/tensorfold-hip-<DIGEST12>.toml`, recipes, `recipes/weights.lock.json` entries, and `tools/bench` measurements against that exact published digest (avoiding duplicate placeholder TOMLs or unmeasured memory estimates here).

### Runtime & review requirements for PR 2

- **`runtimes/tensorfold-hip.toml`**:
  - Pin `image = "ghcr.io/omacom/omarchy-local-ai/tensorfold-hip@sha256:<DIGEST>"`, `tier = "third-party"`, `arch = "x86_64"`, `port = 8888`, `gpus = ["amd-strix-halo"]`.
  - Lock `command = ["tensorfold-native", "serve", "--host", "0.0.0.0", "--port", "8888", "--no-update-check"]` (do **not** pass `--spill-gib 0`, which `tensorfold-native 1.5.0` rejects with exit code 2).
  - Set `run = { devices = ["render", "kfd"], group_add = "keep-groups", tmpfs = "/tmp" }` (omit `memlock = "unlimited"` so standard rootless user sessions with finite hard `RLIMIT_MEMLOCK` start cleanly).
  - Link the matching review with `review = "reviews/tensorfold-hip-<DIGEST12>.toml"` and set `health = { probe = ["curl", "-fsS", "--max-time", "4", "http://127.0.0.1:8888/health"] }`.
  - List each flag and environment variable from Section 3 separately in `reserved`. The engine matches names exactly. Map `inputs` (`model` positional, `draft = "--drafter"`, `ctx = "--context"`, `alias = "--name"`, `key = { env = "TENSORFOLD_API_KEY" }`, sampling flags).
- **`reviews/tensorfold-hip-<DIGEST12>.toml`**:
  - Record the exact published GHCR digest, workflow run ID, Arch `rocm-core` package version from `/opt/tensorfold/LICENSES/arch/PACKAGES.txt`, TensorFold `v1.5.0` (`63932098`) license SHA-256 (`cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`), acceptance checks, and `tools/bench` evidence.

### Target recipes

- **Supported now in `v1.5.0` (text-only on HIP — `flashnext/hip/native.zig` returns `vision = null`, so set `input = ["text"]`):**
  - **Qwen4 35B-A3B** (`qwen4_moe` -> `qwen4_exp`): pin published TFQ / MLX target + DFlash2 drafter revisions and record `tools/bench` peaks across `64 GB` and `128 GB` / `192 GB` classes.
  - **Qwen3.8 Flash Next** (`qwen4_exp`): pin `TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP` (`2b170fa6309d5d1ee380b35636075fac7945f286`) or oQ4e HIP checkpoints and measure `128 GB` / `192 GB` peaks.
  - *(Skip `Qwen3.8-27B`: `recipes/qwen3.8-27b-tensorfold.toml` is already `retired = true`, superseded by Qwen4 35B-A3B.)*
- **Deferred until upstream `ashhart/TensorFold` registers HIP support in `zig/src/native/hip.zig`:**
  - **Muse Glimmer 1.5 30B** (`muse_glimmer`): bump `TF_VERSION` / `COMMIT`, republish, and measure `32 GB` (`131K`) and `64 GB+` (`262K`) variants with DFlash2 drafting.
  - **DeepSeek V4.1 Flash** (`deepseek_v41`): bump `TF_VERSION` / `COMMIT`, republish, and measure `192 GB` Gorgon Halo (`experimental = true`, SSD-mmap'd Engram tables within the ~176.6 GiB GTT ceiling).

---

## 6. Verification Checklist for PR 2

Before submitting PR 2 with the pinned digest and recipes:

1. `./omarchy-local-ai validate . --online` passes with zero errors.
2. `./tests/engine-test.sh` passes completely.
3. On a `gfx1151` host (ideally one **without** host `hip-runtime-amd` installed as well as a 192 GB Gorgon Halo / 128 GB Strix Halo):
   - `podman run --rm --read-only --cap-drop=ALL --security-opt=no-new-privileges --network=none --tmpfs /tmp <IMAGE> sh -c "<.github/images.json check>"` exits 0.
   - `podman run --rm --read-only --cap-drop=ALL --security-opt=no-new-privileges --network=none --tmpfs /tmp --device /dev/kfd --device /dev/dri --group-add keep-groups <IMAGE> tensorfold-native capabilities --json` reports `"backends": ["hip"]`, a non-null `"chip"` (`"rdna3"` on `gfx1151` in TensorFold `v1.5.0`), and `"found": true` for `rocBLAS`, `hipBLASLt`, `MIOpen`, `libjpeg-turbo` (`usable: true`), `libwebp` (`usable: true`), and `TensorFold grammar`.
4. `./omarchy-local-ai use <recipe>` passes post-start auth (401 without/wrong key, 200 with key), serves `/v1/models`, and stops cleanly within 30 s on `SIGTERM`.
5. `./tools/bench <recipe> --output measurements/<recipe>-strix-halo.toml` records real timings, load time, and peak memory against the exact published digest.
