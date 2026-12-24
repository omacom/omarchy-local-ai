# Tiny Fleet

A fleet is a lead model the agent talks to and workers it hands subtasks to, each model on one
card of this machine. It's for daily-driver PCs, which mostly top out at 32 GB of VRAM, so the
design starts from that budget rather than from what a server could run.

## Who is offered a fleet

Only a machine that can run a lead and a worker with room left for the desktop:

- about 24 GiB of VRAM across its discrete cards (two 12–16 GB cards, or one 24 GB card), or
- 48 GiB of memory a unified GPU can use (Strix Halo and similar packaged-memory machines).

Below that, nothing mentions fleets, and running one model stays as it is. A single 16 GB card
fits two 9B workers but no lead, which isn't a fleet worth putting forward. Copies of a model and
pinning it to a GPU stay available from its settings, but are never promoted.

## Presets

Fleets come from presets in `fleets.toml`, checked with the rest of the catalog:

```toml
[[fleet]]
id = "lead-2-workers"
name = "Lead + 2 workers"

[[fleet.member]]
recipe = "gemma-4-12b-llamacpp"
role = "lead"
ctx = 65536

[[fleet.member]]
recipe = "qwen3.5-9b-llamacpp"
role = "worker"
count = 2
ctx = 32768
kv_cache = "q8_0"
```

Each preset has exactly one lead. A member may set `ctx`, `kv_cache` and `flash_attn` as
`omarchy models settings` takes them. Workers beyond a recipe's first are copies of it, on its
weights, so a fleet never downloads a model twice. Its recipes must be set up first.

Models on one card share its memory bandwidth. On an RX 9070, two Qwen3.5 9B workers generating
at once each ran at about 55% of one alone, about 10% more together, while models on separate
cards kept their own speed. A worker gains most from a card of its own, as in `inkling-lead`:
Inkling 2 Mini on one card and a 64K Qwen3.5 9B on the other decoded 116 and 170 tok/s at once.

## Starting one

Nothing starts a fleet on its own: not login, and not an agent asking for more workers.

- `omarchy models fleet` lists the presets and whether each fits now.
- `omarchy models fleet preview <preset>` shows where each model would go, how much it takes,
  and what each card keeps, changing nothing.
- `omarchy models fleet start <preset>` shows the same preview, and starts only with `--yes`.

The plan is made against what runs now: a model outside the fleet keeps its memory, and the
preview names it when it's in the way. Each model, largest first, goes on the card it fits most
snugly, so the biggest gaps stay whole for what's left. A display's card keeps 1.5 GiB for the
desktop, and a busy card (a game) gets nothing. Cards are numbered in PCI address order, as rocm-smi,
nvidia-smi, Vulkan and btop number them (the kernel's `/dev/dri/cardN` can run the other way). Each member is pinned to its card and given the preset's settings, and a card
holding members stays awake until they stop, rather than moving them out of its VRAM between
requests. If a start fails, the models this start started are stopped again, so a
half-started fleet never holds memory.

One fleet runs at a time; `omarchy models fleet stop` stops its models.

## The panel and the agent

Omarchy's agents panel shows Tiny Fleet above the models on this machine, only where `fleet` says
the machine qualifies. Its builder takes a preset or a custom layout, previews it with
`fleet preview --spec` card by card, and deploys it with `fleet start --spec --yes`, which saves it
as the custom fleet. The agent opens on the lead, and Omarchy's pi extension gives that session a
`delegate` tool: each subtask runs as its own pi process on the next free worker, at the worker's
endpoint, and only its report comes back. It reads the fleet from `fleet status --json`, so nothing
here knows about agents.

## Not yet

- **One endpoint per fleet.** A small router in front of the members, so any agent, not only pi
  through `delegate`, talks to one URL and work goes to an idle worker.
- **Measured presets.** Presets listed per hardware class, as `best.toml` lists models, once each
  layout is measured on that class.

Out of scope for now: fleets across tailnet machines, resizing a running fleet, and fleets on a
single 16 GB card.
