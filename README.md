# omarchy-local-ai

The local-model engine, recipe catalog and internals reference for Omarchy. The Arch package `omarchy-local-ai` installs this tree to `/usr/share/omarchy-local-ai` and symlinks `/usr/bin/omarchy-local-ai` to its executable entry script. Omarchy's thin `omarchy-models` wrapper exposes it as `omarchy models <command>`.

The engine resolves recipes, downloads pinned weights, and manages rootless Podman model servers with an internal network, read-only root, dropped capabilities, allowlisted devices and authenticated loopback endpoints. The catalog ships with the engine; it is never fetched at runtime. See [engine contract](docs/engine.md) for the security boundary, lifecycle and state formats.

## Run from a checkout

Python 3.11 or newer is required. On Omarchy, run:

```bash
./omarchy-local-ai list
./omarchy-local-ai use best text
./omarchy-local-ai validate .
./tests/engine-test.sh
```

Running models also requires Podman, crun and the Omarchy hardware helpers. Tests use a temporary home and do not start containers. If installed, the real Podman Quadlet generator checks generated units in dry-run mode.

The engine reads the catalog beside `agent_local.py`, following the installed entry script's symlink. Set `OMARCHY_LOCAL_AI_CATALOG` to another catalog directory for development. State and model data live in `~/.local/state/omarchy/agent-local` and `~/.local/share/omarchy/agent-local`.

## Catalog layout

- `catalog.toml` — the catalog schema.
- `best.toml` — ordered recommendations per hardware class: text recipes for the agents, image, video, music and speech models, and a separate list of text recipes for Voice replies.
- `recipes/<id>.toml` — kind (`text`, `image`, `video`, `music` or `voice`), runtime, pinned Hugging Face artifacts, measured context variants, memory peaks and sampling defaults.
- `runtimes/<id>.toml` — image pinned by digest, the GPUs it works on (`gpus`), input mappings, health probe, post-start check (`api`) and allowlisted run options.
- `reviews/` — license and behavior reviews for third-party image digests.
- `measurements/` — speed and memory per chip, which `best.toml` recommends by.
- `images/<runtime>/Containerfile` — how Omacom builds a runtime's image, for runtimes whose image is built here. Checkout-only, like `tools/`.
- `tools/bench` and `bench/context.txt` — checkout-only benchmark script and long prompt.

## Add a recipe

1. Add a recipe and any runtime/review it requires, or add a measured chip to an existing recipe. Every machine whose GPU the runtime lists in `gpus` and that has the memory for a variant is offered the recipe; `best.toml` decides which machines it is recommended to, and needs a measurement for each GPU class it recommends it on. A bigger machine of the same GPU inherits a smaller class's recommendations unless its own class lists something else.
2. Run `./omarchy-local-ai validate .`, then `./omarchy-local-ai use <id>` on the target hardware.
3. Run `./tools/bench <id> --output measurements/<id>-<gpu>.toml` and reference the measurement in the recipe.
4. Submit the recipe, review and measurement together. CI validates the catalog online and runs engine tests. Merging catalog changes grants software publication authority within the engine's security boundary.

## Comparing Qwen4 session counts on Strix Halo

`./tools/bench qwen4-35b-a3b-gufo --clients 16` sends one burst to the running
recipe. It does not change server flags. Run 1, 2, 8 and 16 clients after warmup,
repeat in alternating order and keep the JSON from each run. `output_tok_s` is
all reported output tokens divided by wall time, including queueing and prefill.
TTFT p95 is nearest rank (the slowest request for these small bursts). This is a
short prompt concurrency probe, not a long-context or tool-calling benchmark.
Check request lengths and failures before comparing runs. Keep the ordinary
`tools/bench --output` measurement separate.

### Multiagent Extended: 16 × 262K, MTP + KV8

[The candidate](../bench/qwen4-35b-a3b-gufo-multiagent.toml) is checkout-only.
It retains the pinned Unsloth weights and vision projector. `ctx = 266240`
allows 262144 input tokens (including template) and 4096 reply tokens per slot.
The benchmark requests up to 512 output tokens, not the entire reserve.

`SOURCE_ONLY=1 tools/build-gufo-kv8 NEW_DIRECTORY` verifies the combined tree of
[batch-16](https://github.com/gufo-org/gufo/pull/2437) and the separate
[KV8 patch](https://github.com/NikolayGusev-astra/gufo/commit/060185feeadf0a9b7fa69992d865ba0e2fdcc227).
On a Linux gfx1151 build host with Gufo's ROCm toolchain, omit `SOURCE_ONLY`
to attempt the build. KV8 is lossy, compile-time only (C++ and HIP), and was
[not accepted upstream](https://github.com/gufo-org/gufo/pull/2438). Keep
snapshots separate. Never substitute stock Gufo. Before catalog testing,
package and review a dedicated `gufo-batch16-kv8` image, pin its digest and
register that runtime. Neither the image nor hardware measurements ship here.

Once staged on an isolated test desktop, run `tools/bench <recipe> --clients 16
--prompts-262k DIR` with distinct local UTF-8 fixtures `0.txt` through `15.txt`.
Prepare them with the exact tokenizer and chat template. This sends the files to
the running model. All reported input lengths must be exactly 262144. This
checks cold requests, not cache survival. Separately replay each conversation
with a follow-up, verify reuse and evictions in Gufo logs, and check simultaneous
decode widths. Compare 2/8/16 slots on the same build. Compare FP16 separately
with matched MTP and weights; do not treat DFlash2 as a KV-only comparison.
Measure long-range recall, tools, images, desktop responsiveness and memory
on 128 and 192 GB machines. Stop at memory pressure. Fill in measured peaks and
hardware entries only after these checks. Leave `best.toml` unchanged.

## Build a runtime image

A runtime whose image is built here has its Containerfile in `images/<image>/`: `llamacpp`, `llamacpp-hip`, `llamacpp-inkling2`, `llamacpp-cuda`, `llamacpp-cuda-x86`, `basalt-cuda`, `gufo`, `gufo-ds41`, `sdcpp`, `sdcpp-cuda`, `sdcpp-cuda-x86`, `acestep`, `acestep-cuda`, `acestep-cuda-x86`, `stable-audio-3`, `stable-audio-3-vulkan`, `stable-audio-3-cuda`, `voice-lite`, `voice-danish-cpu`, `voice-cuda`, `voice-rocm`, `voice-npu`, `voice-npu-amd`, `voice-npu-intel`, `hexengine`, `upscale`, `tensorfold`, `tensorfold-dsv41`, `tensorfold-dsv41-1x`, `tensorfold-glm53`, `tensorfold-nemotron-bolt`, `llamacpp-hy4`, `inkling2-exl3`, `tensorfold-inkling2`, `tensorfold-inkling2-small` and `basalt-cuda-x86`. The base image and upstream commits are pinned in the Containerfile, but packages come from the distribution at build time, so a rebuild gives a new digest even with nothing changed. To update one, for example to a newer llama.cpp:

1. Change the pinned `COMMIT` and its `BUILD` tag, or the base digest, in `images/llamacpp/Containerfile`, in a pull request. CI builds every image a pull request changes, to check it, reusing the build steps that didn't change. A new image also needs its runners and check in `.github/images.json`.
2. Merging it publishes the image: `.github/workflows/images.yml` pushes `ghcr.io/omacom/omarchy-local-ai/llamacpp:<version>-<run>` and puts the digest to pin in the run's summary. Run the workflow by hand with `fresh` on, naming the image, to rebuild without a change, for the distribution's newer packages.
3. Pin `ghcr.io/omacom/omarchy-local-ai/llamacpp@<digest>` as `image` in `runtimes/llamacpp.toml`.
4. Review the new digest in `reviews/llamacpp-<first 12 hex of the digest>.toml`, rerunning the checks the last review lists (license, read-only root, no network, key, stop on SIGTERM), and point the runtime's `review` at it. Keep the old review: it records what was reviewed then.
5. Set the image up with `./omarchy-local-ai use <recipe>` and rebench every recipe on that runtime with `./tools/bench`, since a measurement records the image it was measured on.
6. Run `./omarchy-local-ai validate .` and `./tests/engine-test.sh`, and submit the runtime, review and measurements together.

The `llamacpp`, `llamacpp-inkling2`, `sdcpp`, `acestep` and `stable-audio-3-vulkan` builds also fail if the image lacks Mesa's AMD or Intel driver, and the `sdcpp`, `acestep` and `stable-audio-3-vulkan` ones if the server uses AVX-512, which Intel laptops and older AMD machines don't have.

To build one locally instead: `podman build --format docker -t llamacpp images/llamacpp`. The GB10, N1x and `hexengine` images build on arm64 runners and the others on x86, as in the workflow's table; a new folder needs a line there.

## Releases and packaging

Validate and test, then tag the release `vX.Y.Z`; nothing in the repo is bumped. The `omarchy-pkgs` recipe builds the Arch package from that tag, installing the engine, catalog and docs together. Packaging is maintained in `omarchy-pkgs`; this repository is its source tree.

`bench/` and `tools/` do not need to ship in the Arch package. Measurement records still ship: recipe validation and the panel use them.

After package updates, `omarchy-models refresh --quiet` rewrites the panel's list and status caches. It does not download a catalog or change running models.