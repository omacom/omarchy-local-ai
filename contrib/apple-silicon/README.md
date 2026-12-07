# Apple Silicon (`aarch64`) Qwen4-35B-A3B Templates (Unmeasured)

These files intentionally live under `contrib/apple-silicon/` rather than active `recipes/` or `best.toml` because [`agent_local.py`](../../agent_local.py) (`validate_recipe` / `validate_best`) requires every active recipe and `best.toml` entry to reference real hardware `measurements/*.toml` captured on target machines.

Once on-device measurements are captured on Omarchy Apple Silicon (`M2 Max` / `M4`) via `tools/bench`:

1. Record `measurements/qwen4-35b-a3b-ds4-vulkan-apple-m2-max.toml` (and/or `apple-m4`).
2. Copy `recipes/qwen4-35b-a3b-ds4-vulkan.toml` into `../../recipes/`.
3. Merge `best-snippet.toml` into `../../best.toml`.
4. Run `./omarchy-local-ai validate . && ./tests/engine-test.sh`.
