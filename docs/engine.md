# Local model engine contract

`omarchy-local-ai` installs the engine and catalog together; Omarchy routes
`omarchy models <command>` to it. The engine reads the catalog beside
`agent_local.py`, following the entry script's symlink. Developers can select a
checkout catalog with `OMARCHY_LOCAL_AI_CATALOG`.

## Trust boundary

Catalog publication grants authority to execute the pinned runtime image and its
commands inside the engine's container boundary. Image review is a maintainer
responsibility; validation cannot establish that an image is benign. Third-party
runtimes reference a review of their exact image digest and disclose the publisher
and license when installed.

Every model runs in a rootless Podman container with an internal network without
external egress, a read-only root and model mount, all capabilities dropped,
`NoNewPrivileges`, and only allowlisted devices and run options. Its API is
published on loopback. The host downloads weights and pulls images before launch.
The server receives no agent workspace or host home mount.

Runtimes whose ranks span two machines (a `[pair]` table, `run.network = "fabric"`)
are the one exception to the internal network: both ranks share their host's network
namespace to reach each other over the direct ConnectX-7 cable (a TCP rendezvous on
the runtime's `master_port`, NCCL and RoCE on the cable's RDMA devices), with the
API bound to loopback by the engine through the runtime's reserved `listen` flags.
Every other restriction holds on both machines: read-only root and model mounts, all
capabilities dropped, `NoNewPrivileges`, and only the GPU and `/dev/infiniband`.

The host key is mode 0600 and passed as a Podman secret, never embedded in a unit.
Runtimes with a `key = { file_arg = "--api-key-file" }` input receive the secret as a 0600 mount at `/tmp/omarchy-local-api-key` and get its path as the argument.
Runtimes taking the key itself as an argument must explicitly opt in and use the engine's Bash
substitution inside the container; installation warns that local process listings
can expose it. Post-start checks require the server to reject an unauthenticated
request, accept the key and serve the recipe: for an OpenAI runtime (`api = "openai"`, the
default) `/v1/models` advertises the recipe ID; for stable-diffusion.cpp's sd-server
(`api = "sdcpp"`), which lists no recipe ID, `/sdcpp/v1/models/status` reports `state: "ready"` or `state: "configured"` with `origin: "command_line"` on builds that load the startup model on demand;
for acestep.cpp's ace-server (`api = "acestep"`), which loads a model only when asked for a
song, `/props` lists every model a song takes; for Stable Audio 3's sa3-server (`api = "sa3"`),
`/props` likewise lists its DiT, decoder, text encoder and tokenizer; for voice servers
(`api = "voice"`), `/props` lists all four required model parts: speech-to-text (`stt`),
text-to-speech (`tts`), voice activity detection (`vad`) and turn detection (`turn`); for image upscaling servers (`api = "upscale"`), `/props` lists `upscaler`.
A recognition-only Voice runtime (`api = "voice-recognition"`) needs STT, VAD and turn detection. Its `/props` response lists an empty `tts_languages` array and no TTS model. A localized recommendation needs a recognition measurement for its exact image and GPU.

When sending a language hint directly to the runtime, use the code advertised by `stt_languages` in `/props`. The catalog's Filipino locale is `fil`, and the published Whisper runtimes advertise `tl`. The Omarchy Voice client maps the locale to the advertised spelling.
A failed activation stops
the new unit and restores that recipe's previous unit and running state.

Quadlet generation uses typed fields and escapes systemd substitutions, quotes
and backslashes. Recipe arguments cannot replace runtime-reserved options or
mapped standard inputs. Catalog strings and paths are validated before use.

## Catalog formats

Voice recommendations use a language table such as `voice = { en = ["parakeet-kokoro-voice"] }`. Each language inherits its hardware class independently, and the engine tries a fitting CPU recipe when no GPU recipe for that language fits. `omarchy models use best voice --language da` asks for Danish. A voice recipe declares its supported output languages in `voice_languages`. A legacy recipe or list with no language declaration serves English.

Localized Voice recommendations require a spoken-language check in the measurement for the runtime image and GPU. Run `tools/bench <recipe> --language da --voice-replies bench/voice-da.txt --voice-language-id-cache /path/to/cache` in a Python environment with SpeechBrain 1.0.3, Hugging Face Hub 0.34.4 and matched PyTorch and torchaudio 2.8 packages. The benchmark joins the clauses in playback order and classifies every complete reply with the pinned VoxLingua107 model after measuring synthesis. A complete reply gives the classifier more spoken context than a short clause. `python3 tools/voice_language_id.py --language da --cache /path/to/cache samples/*.ogg` applies the same check to listening samples using FFmpeg. A localized server can declare an ordered list of requestable presets for each language in `/props.tts_presets`, with the default first.

The real records are the examples and source of values:

| Path | Rules |
| --- | --- |
| [catalog.toml](../catalog.toml) | The catalog schema, 1. |
| [recipes/](../recipes/) | Name, runtime, pinned artifacts, measured hardware, context variants, sampling and optional server arguments. `kind` is `text` (the default: chat models for the agents), `image` (image generation, whose variants may omit `ctx`), `video` (clips), `music` (songs; `vocals = false` marks an instrumental-only model), `voice` (speech-to-text, text-to-speech, VAD and turn detection), or `upscale` (image super-resolution, which `omarchy media upscale` finds, and starts if it's stopped, with `omarchy-local-ai resolve upscale`), which run like image models. Vendor names the panel logo; architecture is `dense` or `moe`; `input` is `["text"]` (the default) or `["text", "image"]`, which the agent overlays declare so agents can send screenshots. `reasoning_efforts` lists the reasoning efforts a text model's chat template takes (of `minimal`, `low`, `medium`, `high`, `xhigh`, `max`), for one that refuses the rest with a 400: pi's overlay then maps each of its thinking levels to the nearest effort listed, the higher of two as near, and offers `xhigh` and `max` only when listed. `experimental = true` keeps a recipe for trying by name: `list` and the panel leave it out until it's set up (`list --experimental` shows it), `use <recipe>` says so, and `best.toml` can't recommend it. It needs the same pinned image, review and measurement as any other. `retired = true` marks a recipe no longer offered, kept so a setup of it keeps working: `list` and the panel leave it out the same way (`list --retired` shows it), and `best.toml` can't recommend it. A recipe is one or the other, not both. |
| [runtimes/](../runtimes/) | Digest-pinned image, `gpus` (the vendors, `amd`, `intel`, `nvidia`, `qualcomm` or `npu`, GPU classes such as `amd-strix-halo` or `npu-intel`, `nvidia-discrete` for discrete NVIDIA GPUs, or `["cpu"]` for CPU-only runtimes with no GPU devices, each reachable through its devices), optional `compute_caps` (e.g. `["8.6", "8.9", "12.0+"]`, gating CUDA images to the compute capabilities their kernels were built for) (a runtime using `cdi-nvidia` also needs NVIDIA driver 615 or newer, `NVIDIA_DRIVER_FLOOR`, since most CUDA images are built with CUDA 13.4, unless it names an older major version it works on as `nvidia_driver`, e.g. `580`), tier, port, command, standard input mappings, reserved options, nonempty `health.probe` argv and `api` (`openai`, the default, `sdcpp`, `acestep`, `sa3`, `voice`, `voice-recognition` or `upscale`), which selects the post-start check; an `openai` runtime must map `alias`. A single-machine runtime may name a `prepare = { command, gib }`: what its image makes from the file set before the first start, and the disk that takes, mounted read-only at `/prepared` (see Lifecycle). A paired runtime adds `listen` (its bind flags), `@PORT@` in its probe and a `[pair]` table: `nodes = 2`, `master_port`, optional `prepare` and `worker` commands (without one, rank 1 runs the head's own invocation, for servers that compare the ranks' arguments), an optional served `model` under `/prepared`, an optional `state` path where each rank's folder is mounted writable for the server's caches (else read-only at `/prepared`), an optional `keep` list of paths in that folder an update carries over (see Lifecycle), and `env`, `head_env` and `worker_env` (any names but the link's `NCCL_SOCKET_IFNAME`, `NCCL_IB_HCA` and `NCCL_IB_GID_INDEX`, which the engine sets), whose values may hold `@RANK@`, `@WORLD@`, `@MASTER_ADDR@`, `@MASTER_PORT@`, `@CTX@`, `@RDMA_DEVICES@`, `@GID_INDEX@` and `@SOCKET_IFNAME@`. |
| [reviews/](../reviews/) | Third-party image digest, publisher, reviewer, date, license URL/hash and checked properties. |
| [measurements/](../measurements/) | Speed and memory per chip, the evidence `best.toml` recommends by, artifact identities, context, memory, load time and short, long and code-edit prompt timings; for an image model, seconds per image at a size and step count instead. |
| [best.toml](../best.toml) | Unique classes requiring `gpu` (or `"cpu"` for CPU-universal fallbacks) and exactly one of `ram_class` (unified GPUs and CPU) or `vram_class` (discrete GPUs), with ordered lists of models measured on that GPU class. `recipes` holds text models for agents, `voice_brains` holds text models for Voice replies, and `images`, `videos`, `music`, `voice` and `upscalers` hold their respective recipe kinds. A class needs at least one list. A machine with no list at its own class takes it from the nearest smaller class of the same GPU that has one, or from the `cpu` class when `best.toml` lists one for that use. |

IDs contain lowercase alphanumeric components separated by single dots or hyphens.
A runtime pinned to a single CPU architecture can set `arch = "x86_64"` or `arch = "aarch64"`.
Artifact repositories are `owner/name`, revisions are 40-hex commits, and files,
destinations and role paths must be relative without empty, `.` or `..` components.
File globs expand against the pinned Hugging Face tree. LFS files verify by SHA256;
small files verify by Git blob identity. Destinations cannot collide and roles (`model`,
`draft`, `text_encoder`, `vae`) must name selected files, or `"."` for the whole directory an artifact with a
`dest` lands in, for servers that load a checkpoint directory. Every role but `model` needs the
runtime input of the same name. Variants require positive memory peaks, and a positive context
except in image recipes, where `ctx` may be left out.
A variant may add `args` after the recipe's server arguments, for settings sized to its memory such as streams
and caches; they follow the same rules and may not repeat a flag the server arguments already set.

Runtime inputs specify one mapping per supported standard input (`model`, `draft`, `text_encoder`, `vae`, `ctx`, `alias`, `key`, `temperature`, `top_p`, `top_k`). They take an argument or environment variable, with `file_arg` also available for the key on a single-node runtime. The model can be `{ positional = true }`, placed right after
the command for servers that take it bare (`serve <dir>`). Run options support a `devices` list (`render`, `kfd`,
`cdi-nvidia`, `fastrpc`, `accel`), scalar `group_add = "keep-groups"`, scalar `memlock = "unlimited"` or `"2g"`,
numeric `shm_size_gib` greater than zero and at most 16, scalar `tmpfs = "/tmp"` for a writable
tmpfs at `/tmp` under the read-only root, `infiniband` among the
devices and scalar `network = "fabric"` for paired runtimes. Other run options are
rejected. `validate <catalog-dir>` checks the records and referenced evidence;
`--online` also checks upstream artifacts and licenses.

## Lifecycle

`use best <kind>` (`text`, `image`, `video`, `music`, `voice` or `voice-brain`) matches the GPU class and memory class (`ram_class` for unified GPUs, `vram_class` for discrete GPUs; or, for a kind that class doesn't list, the nearest smaller memory class that does, falling back to `gpu = "cpu"` when listed), tries the
class's list in `best.toml`
in order; `use best` alone lists each kind's pick for this machine and sets nothing up. It checks that the runtime runs on the GPU and that the recipe fits, and
chooses the largest fitting context, and at the same context the variant with the larger memory peak that fits.
An empty list ends inheritance from smaller memory classes for that kind.
Fit goes by a card's size, so `use` also checks how much VRAM a shared discrete GPU can give it, counting free VRAM and what running local models hold. It uses the largest context that fits that room. A first setup with no variant that fits stops before the download. With `--ctx`, it only considers variants at the requested context. The manifest keeps the selected context and records smaller variants at the same context with `variant_for_room` so the update action respects the original setup.
A GPU class is its family, except that the N1x (`nvidia-n1x`) shares the GB10's (`nvidia-gb10`): the same
chip, so what either can run depends only on memory. Discrete NVIDIA GPUs are detected through `nvidia-smi` on non-unified platforms and report free VRAM from the driver; an AMD GPU with 4 GiB or more of VRAM is a discrete card, judged by its VRAM alone (what spills into GTT runs from system RAM, too slow to count), with free VRAM from sysfs and the VRAM a model holds from its processes' fdinfo. An Intel Arc card on xe (any xe device but integrated graphics at 00:02.0) is one too: xe gives its VRAM size and use only through its memory-region query (`DRM_XE_DEVICE_QUERY_MEM_REGIONS`), which needs no privilege, and a model's share from `drm-resident-vram0` in fdinfo. A variant whose `peak_ram_gib` is below its `peak_gpu_gib` is sized for a discrete card's own VRAM: unified GPUs, whose GPU memory is RAM, never pick it, and a discrete GPU prefers it at the same context; unified AMD iGPUs with fewer than 8 Compute Units (such as 2-CU display iGPUs like the Radeon 610M) are excluded. When a machine has multiple GPUs, pairs outrank single nodes and discrete GPUs outrank integrated ones regardless of GTT size. With several discrete cards, `use` without `--gpu` picks one that can start the recipe now, then one that could once local models stop; a model set up again stays on its card. `--gpu` takes a family, or a card's own id (NVIDIA UUID or PCI address) where two share one. Measurements keep the family they ran on. `use <recipe>` supports `--ctx`, `--gpu`,
`--seed`. Two questions decide which recipes a machine is offered (`list`'s `available`): whether
the runtime's image works on the GPU (its `gpus`) and whether a variant fits the GPU's memory and
RAM. A measurement on the machine's class is not needed; it gives the panel speeds to show, and
`best.toml`, kept by hand and only for measured classes, decides what is recommended. Admission
also checks current free RAM and GPU memory. Static fit reserves 8 GiB for the desktop.
A `[[hardware]]` entry's `opt_in_ctx` names a context that chip gets only with `--ctx`.
Variants sized for N1x laptops can set `n1x_desktop_reserve_gib` for the Linux-visible RAM left after firmware reservations. Regular recipes need an N1x measurement and must reserve at least 6 GiB when they set this field. Experimental recipes can set a smaller positive reserve.

In Tiny (Hyprland alone), the reserve is 6 GiB for every recipe, and an AMD or Intel GPU's memory limit can rise to match. A model that fits only there is refused on the full desktop, both to set up and to start, with a pointer to Tiny. A paired machine keeps the reserve of the mode it runs itself.

The 32 GB RTX Spark class recommends Qwen4 35B-A3B IQ3_XXS first for text and Voice replies, with Inkling 2 Mini IQ3_S at 64K as the alternative. The measured 128K Qwen4 preset leaves 6.39 GiB outside the model on the capped N1x. The Voice first-clause timing in `best.toml` was measured at 32K for Qwen4.

Qwen4 35B-A3B IQ3_S at 64K leaves about 3 GiB for the desktop on a 32 GB RTX Spark N1x. To try this preset, run `omarchy models use qwen4-35b-a3b-iq3s-llamacpp-cuda-arm64`.

On `aarch64-qualcomm`, the device tree compatible string `qcom,glymur` identifies the
Snapdragon X2 Elite's Hexagon v81 NPU. The engine lists it as a unified GPU
(`qualcomm-x2-elite`). Each compute DSP process can map 3.7 GiB of model buffers in
its 32-bit address space, regardless of system RAM. A variant's `peak_gpu_gib`
measures the space needed in that window. Its `peak_ram_gib` includes the buffers
and the rest of the model's host memory.

A Qualcomm runtime such as HexEngine requests `devices = ["fastrpc"]`. The engine
passes `/dev/fastrpc-cdsp` and `/dev/dma_heap/system` and mounts the machine's DSP
firmware folder read-only at `/vendor/dsp`. The engine orders the `.yaml` and
`.yml` files in `/usr/share/qcom/conf.d` by name and skips files it cannot decode.
Under `machines`, the last `DSP_LIBRARY_PATH` for the device tree model wins.
An empty value clears an earlier mapping. The folder must resolve inside
`/usr/share/qcom` and contain `cdsp/fastrpc_shell_unsigned_3` because HexEngine
opens an unsigned CDSP process.

The HexEngine image sets `DSP_LIBRARY_PATH` to
`/vendor/dsp/cdsp;/vendor/dsp`. FastRPC separates search paths with semicolons.
If a firmware update moves the host folder, the next `start` updates the Quadlet
mount and reloads systemd before starting the model.

If the firmware is missing or the user cannot read both devices, `profile` reports
the NPU with an `issue`. Its models stay unavailable and `use` and `start` report why.

The NPU in an AMD or Intel processor is listed beside the GPU, as `npu-amd-xdna2` or `npu-intel`, and ranks below it.
Its runtimes request `devices = ["accel"]`, which passes its `/dev/accel` node and nothing of the GPU's. AMD's driver
counts the NPU's buffers as locked memory, so its runtimes also set `memlock = "2g"`. Omarchy lets a user's services
lock that much; in a session that may not, the NPU has an `issue`, as its runtime would quietly use the CPU instead.

An Intel GPU is integrated graphics on the `xe` kernel driver (Lunar Lake and newer), named by
`INTEL_FAMILIES` or else `intel-xe-<device id>`, addressing
three quarters of RAM up to the kernel's `ttm.pages_limit`; `use` raises that limit as it does for a unified AMD GPU, so a model fits by the three quarters. Memory a GPU driver freed and still
holds in its pool (`GPUReclaim` in `/proc/meminfo`) counts as free RAM: the next model loads into it.
Clean page cache counts as free too (`MemAvailable`). A start that needs more than is free outside it first asks the kernel to reclaim the shortfall, plus a 2 GiB margin, from the user's own cgroups: it writes `<bytes> swappiness=0` to `user@<uid>.service/memory.reclaim`, which the user owns, so no privilege is needed and only file pages go. The model then gets that memory rather than the kernel compressing apps into zram or, on unified NVIDIA memory, CUDA failing to reclaim it. A paired start does the same on the peer. Cache charged outside the user's cgroups (system services) stays. If the kernel refuses the write (an older one has no `swappiness=` key), the start goes ahead with the cache in place.
Use, start and removal are serialized. Several models can run at once on distinct,
stable loopback ports, beginning at 11435.

`use best voice-brain` reuses an existing setup or installs the first hardware-compatible recommendation. Voice can try the ordered recommendations individually with `use --for-voice <recipe>`. This path checks current headroom before downloading, chooses the largest setup that fits the memory available and preserves the agents' default. Running models keep their memory.

Downloads share verified blobs. Each setup materializes an immutable
`models/<recipe>/<fileset>` directory, always mounted read-only at `/models`.
A new file set leaves the previous unit's files intact until activation succeeds.

A runtime with a `prepare` table runs that command once per file set, image and command, after the download:
in a container without network, GPU or capabilities (an NPU's runtime gets the NPU, to compile for it), on a read-only root, with the file set read-only at `/models` and
`models/<recipe>/<fileset>.<generation>.rank0` writable at `/prepared`. The setup checks the disk for `gib` first. The
server then reads that folder read-only at `/prepared`. An update to the image or command prepares a new folder, and
the old one goes once the new setup has started; `remove` deletes both. `prepare` must be safe to run again: a setup
that was cancelled or is repeated runs it on the same folder.
Only then is the current manifest replaced, and obsolete file sets, their weights and the replaced runtime image pruned.

A first setup is listed before it has a manifest: its installing record
(`installing/<recipe>.json`) shows in `status.json` as a model whose unit is
`installing`, with what it has fetched of the weights and runtime image, and
how fast, rewritten twice a second. Once activation begins, the pending row
of an activating model replaces it, and the record goes when the manifest is
saved. A failed setup keeps its record, with the reason as `error`, until
`remove` dismisses it. One whose process and unit are gone, after a crash or a
reboot, reads as failed (`Download interrupted`): `use` resumes its partial files,
and `remove` drops them. `use --detach` resolves and checks the recipe, then
runs the setup in the transient user unit `omarchy-agent-local-use-<recipe>`,
so it outlives the panel or terminal that asked for it. `remove` of a setup in
progress cancels it, stopping that unit or the terminal's `use` process, and
drops what it fetched.

A first setup chooses its variant again after the download, at the same context (for Voice, any
context unless `--ctx` names one), as something else may have taken memory meanwhile.
If a new setup cannot start because memory is busy, its manifest and unit are
saved with `unchecked = true`. Its first plain `start [recipe]` performs the
post-start authentication and model-ID checks; failure stops it and retains the
flag for a retry. Autostart cannot be enabled before that first checked start.
`start` defaults to the last started text model; `stop [recipe]` defaults to all running
models. Image models are set up, started and stopped like any other, but never become `last`,
the agents' default or an overlay, pi provider or tailnet share.

Each model unit sets `TimeoutStopSec=30s`. Without it the unit takes the user manager's default,
which Omarchy lowers to 2s: less than a server needs to release its memory, so a stop would time
out and be recorded as a failure. The stop is `podman rm`, which waits Podman's own stop timeout, 10s
by default, between SIGTERM and SIGKILL, and 30s holds that and the container's removal. `refresh`
and `start` add the timeout to units an older engine wrote, and leave alone one a unit already sets.

A model that failed to start, or stopped on its own, keeps its reason as its `error` until its
next start. `dismiss <recipe>` forgets it sooner, and resets the failed unit: the panel runs it
once the model's logs have been opened, so an error that has been read leaves the model's line.

A model keeps running as it was set up: a newer package changes nothing for it. Every status
write compares each set-up model with what the catalog would now set up, from the manifest and
the catalog alone, and reports the difference as its `update`: a new runtime image (by digest, so
an image that only moved to another name is no update), new weights pins, or a different server
invocation. `update [recipe]` then sets the model, or every model with an update, up again with
the context and GPU it has. That is `use`'s setup: unchanged files aren't fetched again, the old
setup stays until the new one has started, and a failed update leaves the old one in place without
keeping the next model from its update. A
model that was stopped is stopped again afterwards, and the agents' default model stays the one
last started. `update --detach` runs in the setup's transient unit, for the panel. `refresh`,
which runs after a package update, sizes each update's download for the panel to show: the new
image's layers the current image lacks, as the registry lists them, and the weights not in the
store. Each refresh measures again, as that depends on what is stored now, and keeps the last
answer in `update-sizes.json` for when the registry can't be reached. Nothing updates on its own: an update restarts the model, which
ends what its agents were doing and drops its prompt cache.

`remove <recipe>` stops it, removes its unit and file sets, drops blobs unused by
other recipes and removes its image only if no surviving current manifest uses
it. The manifest remains until removal completes so interrupted removal can be
retried. A removal marker keeps the panel in `removing` through stop hooks and is
cleared even when interrupted. Load/stop observations and seconds per GiB removed
predict subsequent progress bars. Image pulls report aggregate progress on one
line per update.

`remove --switch-voice-language <from> <to>` removes installed local Voice recipes for the old language. It keeps recipes that also support the new language and keeps English available when there is no installed replacement. It refuses to remove running, held or shared models. Only blobs from the removed manifests can be reclaimed. Remaining setups and the new language's recommended recipe keep their weights and runtime image, including when the new recipe has yet to be set up. The command reports the weight bytes reclaimed per recipe.

## Paired machines

A DGX Spark cabled to another through their ConnectX-7 ports is a pair once
`link setup <peer>` has joined them: it records the other machine, a GB10 of the
same RAM class, by its address on the cable and the SSH user it was given, in
`pair.json`, which every other command reads. A pair adds the GPU family `nvidia-gb10-pair`
(`nodes = 2`, the smaller machine's memory per node), whose `best.toml` class is tried
before the machine's own; single-node recipes keep running on the machine's own GPU.

The peer needs key-based SSH from this machine, rootless Podman that runs
`nvidia.com/gpu=all`, unlimited locked memory for its user's systemd manager, and
rsync. Nothing of the engine is installed there. `link setup <peer>` makes all of
that true, safe to run again: it creates and copies an SSH key (asking for the peer's
password once), gives both machines unlimited locked memory (for logins in limits.d, for the
user's systemd manager in user.conf.d, applied to a running manager at once), installs Podman and rsync where missing, keeps a CDI
0.6 copy of NVIDIA's spec for Podman before 5 (Ubuntu's DGX OS) through a drop-in on
nvidia-cdi-refresh, lets the peer's user linger, and gives cable ports without an
address one /24 per PCIe link (10.99.N.1 here, .2 there, MTU 9000) through
NetworkManager (finishing a half-addressed cable on a re-run), and where ufw is active
lets in, on each rail port the ranks use, only the other end's address (the ranks'
rendezvous and NCCL sockets), ahead of Omarchy's SSH rate limit. `use` of a paired recipe:

1. materializes the file set here, as for any recipe;
2. starts the runtime's `prepare` command for rank 0 in a container without network,
   the file set read-only at `/models`, writing `models/<recipe>/<fileset>.<generation>.rank0`,
   and goes on with the peer meanwhile;
3. copies the image to the peer (`podman save | podman load`, by image ID) unless it
   has it, and the file set with rsync over the cable, the large files in eight streams;
4. runs `prepare` for rank 1 there into `<fileset>.<generation>.rank1`, waits for rank 0's,
   and drops older file sets once the new setup has started.

Before that, an update that keeps its file set gives both new rank folders what the setup before it had at the runtime's
`pair.keep` paths, as hard links, which take no disk. So each path must be safe to reuse:
the image's `prepare` checks what it finds, or the server finds it by its content, and both replace files rather than
write into them, since the setup before still reads the same ones until the new one has started.

The head unit runs rank 0. Its `ExecStartPre` (`link-worker start`) reads the link as
it is now (each side's netdev, address, RoCE devices and the RoCE v2 GID index of its
IPv4 address), checks the peer's free memory, writes the unit's environment file and
starts rank 1 on the peer as `omarchy-agent-local-model-<recipe>-rank1`; its
`ExecStopPost` stops it. A runtime whose ranks prove a
key to each other names the variable that holds its path in `[pair] secret`: every start
puts a new key in both machines' Podman secret stores, mounted at that path in each rank.
Start, stop and the panel treat the pair as one model.
Admission checks free memory on both machines. `remove` also removes the peer's
container, files and, when no other paired recipe uses it, its image; while the peer
can't be reached it fails before deleting anything, so it can run again, unless
given `--local-only` for a peer that's gone for good.

## State and panel API

Paths are relative to the user's home. JSON caches are atomically replaced.

| Path | Purpose |
| --- | --- |
| `.local/state/omarchy/agent-local/models/<recipe>.json` | One current resolved manifest: schema, recipe/runtime IDs and definitions, profile, GPU, variant, image, files, roles, required fileset, creation time, optional observations and unchecked flag. Its existence means installed. |
| `.local/state/omarchy/agent-local/status.json` | Current model state and recommendation; shape below. |
| `.local/state/omarchy/agent-local/list.json` | Array of recipe cards; shape below. |
| `.local/state/omarchy/agent-local/ports.json`, `last` | Stable port assignments and last started text recipe. |
| `.local/state/omarchy/agent-local/loads/`, `stops/`, `removal_rate` | Measured progress timings. |
| `.local/state/omarchy/agent-local/errors/`, `removing/` | Per-model error and removal prediction. |
| `.local/state/omarchy/agent-local/installing/<recipe>.json` | A first setup in progress or failed: name, kind, vendor, phase, bytes, speed, start, error and the `use` process id. |
| `.local/state/omarchy/agent-local/pair.json`, `pair/<recipe>.env` | The detected peer (address, host name, home, RAM); a paired unit's link environment, written at each start. |
| `.local/state/omarchy/agent-local/lock`, `status.lock` | Lifecycle admission and status snapshot locks. |
| `.local/share/omarchy/agent-local/blobs/`, `models/` | Shared blob store and immutable file sets. |
| `.config/containers/systemd/omarchy-agent-local-model-<recipe>.container` | Generated unit; shared `omarchy-agent-local.network` defines the internal network. |
| `.config/omarchy/agent-local/key`, `overlays/` | Private API key and per-recipe client overlays. |
| `.pi/agent/extensions/omarchy-local.ts` | Pi's standing providers for every model set up or paired, where pi is installed. |

`status.json` is `{models: {<recipe>: <model>}, last, ram_total_gib, best, voice_brains,
link}`. `last` and `best` may be null, and name text models only. `voice_brains` is an ordered array of hardware-compatible text recipe IDs, including recipes that still need to be installed or lack free memory to load. `link` is what the
ConnectX-7 cable shows: `{state: "none"}`, `{state: "linked", host}`, or, for another
Spark answering on the cable's IPv6 link-local all-nodes address before `link setup`,
`{state: "available", address, host}` (`host` from mDNS, may be null). `refresh` and
`link` probe it; `link setup` with no peer named sets up the available one. The
package installs [system/90-omarchy-local-ai-link](../system/90-omarchy-local-ai-link)
to `/usr/lib/NetworkManager/dispatcher.d/`: when a ConnectX-7 port comes up it runs
`link notify` for each logged-in user, which announces a newly available Spark once,
with a notification whose action opens `link setup` in a terminal. Each model contains:

- Identity: `recipe`, `kind` (`text` or `image`; installing rows too), `name`, `vendor`, `runtime`, `image`, `ctx` (null for an image model).
- Connection: `port`, `endpoint` (including `/v1`).
- State: `unit`, `sub_state`, `result`, `error`, `fits`, `fit_reason`.
- Updates: `update`, null when the model is as the catalog would set it up, else which of
  `image`, `weights` and `settings` would change and its `download_bytes`, null until sized, and
  `updating`, true while an update runs or waits its turn. While it does, `update_progress` carries
  its download as an installing row's `install` does (`phase` `waiting` or `downloading`,
  `done_bytes`, `total_bytes`, `rate_bytes_s`); its reload shows in `unit` as any restart does.
- Progress: `since_ms`, `expected_load_seconds`, `expected_stop_seconds`,
  `expected_remove_seconds`, and nullable `observed` (`load_seconds`,
  `ram_used_gib`, `gpu_used_gib`) and `ram_total_gib`, the memory of the
  machines the model runs on. A paired model's `ram_used_gib` and
  `ram_total_gib` cover both machines. Unavailable timings are null.
- Setup, on `installing` models only: `install` with `phase` (`waiting` for
  another setup to finish, `downloading`, or `failed`), `done_bytes` and
  `total_bytes` over the weights still to fetch and the runtime image, and
  `rate_bytes_s` averaged over the last few seconds. Their connection fields
  are empty.

Panel unit states are `active`, `activating`, `inactive`, `failed`, `deactivating`,
`removing` and `installing`. The panel uses `fits` to disable play and `error` to explain a
failure: the reason the start recorded, else the server's own last `error:` line,
else systemd's result. A failure links to `logs <recipe>`, which prints that
error, the setup and model journals and, for a paired model, rank 1's container
log from the peer. Transition timestamps are Unix milliseconds. Pending activation uses
the current manifest's observations until the new setup has been measured.

`list.json` rows contain `id`, `kind`, `name`, `runtime`, `tier`, `publisher`,
`vendor`, `architecture`, `installed`, `experimental`, `retired`, `available`, `reason`, `best`, `active`,
`memory_gib`, `context`, `decode_tok_s` and `prefill_tok_s`. An experimental or retired recipe has a row only
once it's set up. `best` marks the
recommendation of the row's kind: the class's first fitting text recipe and, apart from it,
its first fitting image model. Unavailable variants have null memory/context, as image models
always have a null context; missing measurements have null speeds.

The panel calls plain `start <recipe>`, `stop <recipe>`, `remove <recipe>`,
`use --detach <recipe>`, `refresh --quiet` on opening the add view, and
`status --write` when refreshing admission state, and opens `logs <recipe>` in a
terminal from a failure's error line. Units call `status --write`
with `--started <recipe>` or `--stopped <recipe>` from their hooks. The hooks, the share proxy and
detached setups run the engine by the path of its own entry script, never through the PATH, which a
systemd user manager needn't share with the desktop; `refresh` and `start` point the hooks of units
an older engine wrote at the engine running. The cable hook runs `/usr/bin/omarchy-local-ai`, and
commands for paired machines run `omarchy-local-ai` over SSH.
`list --json` and `status --json` print the corresponding shapes; `profile`
prints the machine profile. `refresh` rebuilds both caches using the installed
catalog without changing running models.
`memory --json` prints what each running model holds now, in GiB, for the panel's memory
bar while it's open. It counts the unit's anonymous memory, GTT once per GPU client,
and pinned system DMA heap buffers once per inode across all processes in the unit.
The kernel counts the file cache used to read weights as available, so the engine excludes it.
`observed.ram_used_gib` stays what it took to load.

## Client integration

`overlay pi|opencode|qwen [recipe]` requires a running text model and prints three lines:
overlay path, provider ID (`omarchy-local`) and recipe/model ID. With no recipe it
prefers the last started running model, then another running model. Omarchy's
`omarchy agent --local` and `--local-model <recipe>` consume this output.

Pi receives a generated TypeScript extension registering the provider; OpenCode
receives a JSON provider configuration; Qwen Code, which takes an
OpenAI-compatible endpoint from flags and its key from the environment,
receives a JSON file with `baseUrl`, `model`, `name`, `keyFile`,
`contextWindow` and `maxTokens` for the launcher to read. Both use the model's stable loopback
endpoint, context and recipe ID, with a file reference or command to read the
key. Overlays are per recipe so simultaneous launches cannot overwrite each
other's configuration. The generated files contain no literal key.

Pi also gets a standing extension, `~/.pi/agent/extensions/omarchy-local.ts`,
which pi loads on every start. It registers the same `omarchy-local` provider
with every text model set up here, each at its own endpoint, and an
`omarchy-local-<host>` provider with its stored key for each paired host's
connected models in `network.json` seen at the address it's paired at now, offline ones included. So plain `pi`, its
model picker and a default of `omarchy-local/<recipe>` or
`omarchy-local-<host>/<recipe>` work with no hand-written `models.json`. Every
status and network write rewrites it when the list has changed, under
`pi.lock`, and removes it with the last model. It is only written where
`~/.pi/agent` already exists. A pi overlay lists the rest of its provider's
models after the launched one, so loading it over the standing extension
leaves the picker whole.

## Models run outside Omarchy

`discover` finds model servers the user runs themselves, as a process or in a container, and `add <id|address>` keeps one model of one in `.config/omarchy/agent-local/external.json`; `remove <id>` forgets it. The engine never starts, stops or changes the server. `discover --off` stops the desktop's own looking (`--write`), not the command.

A port is only asked anything when what listens on it is a known runtime (`RUNTIMES`): a process by the program or Python module it runs, whose sockets are read from `/proc/<pid>/fd`; another user's service by its own user listening on the port it asked for; a container by its image, or by its process and its own network tables (`/proc/<pid>/net`), matched to the port `docker-proxy` publishes. The last needs no access to Docker, which Omarchy doesn't give users. Docker's API is asked only while `dockerd` already runs and its socket is writable, since the socket would start it, and `podman ps` only while the user has containers. The question is `GET /v1/models`, without following redirects, then at most one of the runtime's own routes for the context (an older SGLang takes a second), plus `/api/show` for each remaining Ollama candidate. Discovery filters out models it recognizes as embedding, reranking, speech or Ollama cloud models. If any models remain, it sends invalid JSON to `/v1/chat/completions` to check for chat-only authentication, as KoboldCpp has. A 404, 405 or 501 from the chat route means `no_chat`, so discovery leaves the server out and agents cannot use its models. Either probe treats 401 or 403 as `needs_key` and 502 or 503 as `pending`. No response means `pending` for the listing or a keyed chat probe. A runtime another one started is left out, as Jan and Ollama start `llama-server` on a port and key of their own making for the model they have loaded: what's found is the server that one offers. A process whose `--model` comes from an Omarchy package (`/usr/share/omarchy*`) is left out too: it's part of Omarchy, as the `llama-server` Omi starts for quick commands is, on a new port each time. Anything else that speaks the OpenAI API is added by its address, which must be this machine's.

Added models have ids starting with `ext-`, which recipes can't use, and ending in a digest of their server's address and their name there, so no other model ever goes by one, and are rows in `status.json` with `external: true`. A row's `unit` is whether agents here can use the model, and its `server_up` whether its server has it up, which is what paired machines are told. They're reached through the share proxy, at `127.0.0.1:11429/<id>/v1` for this machine's agents and, once shared, behind `tailscale serve` on the proxy's other listener, never the other way round. For them the proxy isn't transparent: it checks the host key itself, since the server may check none, takes only `GET /v1/models`, which it answers with this one model, and `POST /v1/chat/completions`, and sends the request on with the server's own model name, its own key if it has one (`external/<id>.key`, mode 0600), and nothing of the caller's but its content headers. The proxy runs while a model is added, whether or not one is shared, with or without Tailscale. It says in `.local/state/omarchy/agent-local/local_proxy` whether its local listener is up; while something else has port 11429 it tries again every two seconds, added models show as not running, and shared recipes carry on. An added model belongs to the address it was added at: one like it elsewhere is offered as another.

## Tailnet sharing

`share <recipe>` lets the other machines of the user's tailnet use a model, text or image, and `share <recipe> --off` stops. The container, its loopback port and its key check are unchanged: `tailscale serve` proxies `https://<host>.<tailnet>.ts.net/local-ai/<recipe>`, reachable only on the tailnet, to the share proxy at `127.0.0.1:11430/<recipe>`, which forwards each request untouched to the model's loopback port and streams the answer back, and the model still refuses a request without the key. Beside the models, a `text:` route at `/local-ai/models.json` lists the shared models with their state, `kind` (`text` or `image`), `edit` (whether an image model edits by instruction), context, reply cap, inputs, the reasoning efforts its chat template takes (`reasoning_efforts`, when its recipe lists them), memory and measured speeds. It never contains the key. Every status write republishes the listing when it changed, so remote machines see starts and stops as they happen. Changing Serve needs the user to be Tailscale's operator (`sudo tailscale set --operator=$USER`); a refusal is recorded as `share_error` in `status.json` with that fix. Removing a model unshares it.

The share proxy (`share-proxy`, run as the `omarchy-agent-local-share.service` user unit while anything is shared, and stopped once nothing is) counts who uses each shared model. A request the model accepted counts the machine that sent it, by the tailnet address `tailscale serve` puts in `X-Forwarded-For`, for five minutes after its last one; a refused request counts nothing. `.local/state/omarchy/agent-local/clients.json` is `{models: {<recipe>: <machines>}}`, rewritten only when a count changes, as a machine starts or lapses, and removed when the proxy stops. The local models panel watches it to say how many machines use a shared model.

`pair <host>` runs `omarchy-local-ai share --export` on the host over SSH, which prints its tailnet name and key, and stores them in `.config/omarchy/agent-local/remotes/<host>.{json,key}` (mode 0600). SSH is the only way a key leaves its machine. `forget <host>` deletes both and drops the host's models.

`pair https://<name>` pairs with a gateway instead: a server that isn't an Omarchy machine (an OpenAI-compatible proxy in front of other backends, say) but publishes models the same way, at its own https name and behind keys it issues itself, or none. It serves the listing at `https://<name>/local-ai/models.json`, with schema 1 and, for each model, a `recipe` matching the recipe ID rule (lowercase letters and digits joined by single `.` or `-`), a `unit` of `active` or `activating` for the ones on offer, and the other fields of an Omarchy machine's listing (`ctx`, `max_tokens`, `input`, `kind`, `reasoning_efforts`) where it knows them; and each model's OpenAI-compatible API at `https://<name>/local-ai/<recipe>/v1`, the recipe ID being the model name it takes. The name is a DNS name alone, with no path, port, credentials or IP address. Its first label is the host its models go by, so it can't be this machine's, a tailnet machine's, an SSH pairing's or another gateway's: to pair a gateway whose first label is taken, forget the other first. The key is any bearer token the gateway issued (RFC 6750's syntax, so a JWT too: 16 to 4096 letters, digits or `-._~+/`, then any `=`). It's read from the terminal without echo, or from the first line of standard input without one, never from the command line, and it's checked by fetching the listing with it before anything is stored; a refused key stores nothing. No key (Enter, or an empty line) pairs a gateway that needs none: the record carries `keyless: true`, its listing is asked for without `Authorization`, and agents are given `none` as its key, since OpenAI clients want one. The record in `remotes/<host>.json` has no `ssh` and carries `gateway: true`. `pair <host>` on a paired gateway asks for its key again; `pair <host> <recipe>`, as for a machine, connects one more of its models without a key. A gateway's listing is asked for with its key, as `Authorization: Bearer`, so it can list just what that key may use; the key is never sent on to a redirect, and never written to `network.json` or the overlays, which name the key file. An Omarchy machine's listing is asked for without a key, and SSH remains the only way an Omarchy machine's key leaves it.

`network` asks the local tailscaled for its online Linux peers, plus every paired gateway at its own address whether or not tailscaled runs, fetches each one's `models.json` in parallel (4s timeout) and writes `network.json`: `{schema, updated_ms, tailnet, self, hosts, models}`. Models are keyed `host/recipe` and carry the local model fields plus `host`, `dns`, `paired`, `endpoint`, `ram_total_gib`, `last_seen_ms` and `offline`. A host that drops off keeps its models, with `offline` set to `offline` (Tailscale says so) or `unreachable` (online but not answering) and `last_seen_ms` from its last answer. Paired hosts are kept until forgotten; unpaired ones for a week. An online host serving no listing shares nothing and its models go; a gateway refusing the connection or answering 404 is down instead, `unreachable`, and keeps its models' lines. Disconnecting the last model of a gateway paired one model at a time unpairs it and drops its lines too. Listings are untrusted input: only known states, kinds, recipe IDs, inputs and reasoning efforts survive, and text loses control characters. A row without a `kind`, from a host older than image sharing, is a text model. A paired host's image model is for Fantasi, which reaches it at its endpoint with that host's key; pi's providers and the launch overlays leave it out, as they do a local image model.

`overlay pi|opencode <host>/<recipe>` writes the same overlays for a paired host's running model, with provider `omarchy-local-<host>`, the host's endpoint (its tailnet name's, or a gateway's own) and the stored key file, so `omarchy agent --local-model <host>/<recipe>` launches against it.

The local models panel watches `network.json` and runs `network --write` when it opens and every 20 seconds while it stays open. Each network model gets a line beside the local ones: pair while unpaired, start/stop and launch once paired, and an offline line with the last-seen time while its host is away.

Maintainers run [tools/bench](../tools/bench) from a checkout against a running
model. It imports the checkout engine and uses [bench/context.txt](../bench/context.txt)
for the long prompt. For an image model it times a warmup and three 1024×1024 images through
`/v1/images/generations` at the recipe's default steps, keeping the median, and the GPU memory
at its peak. Measurements remain catalog evidence; the benchmark tool
and prompt corpus do not need to be installed.

Voice uses `--voice-fleurs` with a local parquet test split for end-of-utterance latency and recognition error. The benchmark uses CER for Japanese, Korean, Mandarin and Thai, and WER for the other locales. For a recipe that speaks, use `--voice-replies` and the pinned language classifier with `--voice-language-id-cache`. With both inputs, the benchmark also transcribes the complete rendered replies to measure round-trip error. Localized recommendations require the pinned recognition record, and spoken recipes also require complete-reply language ID and round-trip results. The original English and Danish spoken records use their earlier evidence. Use `listening_note` to record when the maintainer heard a default or that it is awaiting a listen. Round-trip error measures intelligibility through that recognizer.
