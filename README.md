# snn-lora-arena

Code for building the deterministic code-arena, generating LoRA training
data from replay/anchors, training, and evaluating the adapter.

## Files
- `b2fix_arena_ladder.py`: deterministic arena instance ladder generator.
- `b2fix_arena_eval.py`, `b2fix_arena_calib.py`: eval instances, scoring, calibration.
- `b2fix_arena_realcanary.py`: real-canary pipeline (grader/prompt replay).
- `b2fix_arena_step7.py`: training/eval driver (base model + LoRA, replay rows).
- `b2fix_arena_step7_anchors.py` (+ `b2fix_arena_step7_anchors_cfg.json`): anchors variant of step7; `b2fix_arena_step7_config.json` is the step7 config template.
- `b2fix_arena_lora.py`, `canary_world_eval.py`, `phase_b_sleep.py`, `sponge_idle_loop.py`, `sponge_sandbox.py`, `sponge_scheduler.py`: LoRA helpers, world-eval/canary scoring, generation, sandbox/grader.
- `b2fix_arena_trace_build.py`: trace builder (imports step7, lora, ladder, sandbox).
- `s7_anchor_build.py`: anchor builder (config + anchor rows).
- `s7_audit.py`: audit / lenient parser.

## Run
```
python3 b2fix_arena_step7.py --config b2fix_arena_step7_config.json
python3 b2fix_arena_step7_anchors.py --config b2fix_arena_step7_anchors_cfg.json --anchors
python3 b2fix_arena_realcanary.py
python3 b2fix_arena_trace_build.py
python3 s7_anchor_build.py
```

## Data / deps
Datasets, `runs/`, adapters/checkpoints and jsonl outputs are excluded; regenerate via the scripts/config (configs point to `runs/*.jsonl`, produced by calib/step7/realcanary runs). Deps: `pip install -r requirements.txt` (see also `phase_b_sleep.py` / `sponge_idle_loop.py` for optional bench imports).

## Model — standalone char-level SNN, not Qwen-coupled (`model/`)
- Entry file: `model/grow6_cortical.py` (unified flagship: 2 vertical stages × 4 parallel event blocks = 8 cortical micro-columns).
- Blocks: event-driven sparse routing, self-excluding lateral inhibition, ~25% homeostatic duty-cycle, SEW-ResNet readout highway, sibling block spawning, HOPGATE/ATAN surrogate.
- `model/core.py`: shared local module (`ATan` surrogate, LIF/Lin helpers), only transitive local import.
- Run: `cd model && python3 grow6_cortical.py [STEPS]` (env knobs: N, STAGES, BLOCKS, SEED, THR, TRAIN_COST; defaults 200 steps).
- Needs `data/shakespeare.txt` relative to cwd (dataset not included); deps: torch (`requirements.txt`).

## Qwen-coupled columns (`model_qwen/`)
- `milestone4_gate1/residual_col.py`: `Bottleneck` (LayerNorm + down/up, zero-init up), `ResidualColumn`, `ResidualColumnBank` forward hooks on Qwen decoder layers (defaults 14/21/27, rank 64).
- `milestone5/b2fix_stage2_column.py`: `GatedSideColumn` + `ColumnBridge` hook zero-init gated bottlenecks into Qwen3-1.7B decoder layer outputs (position-masked); plus training/eval helpers.
- Copied with its transitive local imports (`milestone4_gate1/`, `milestone5/`); requires torch, transformers, peft, Qwen3-1.7B.
- Arena `b2fix_arena_step7.py` / `sponge_idle_loop.py` train a PEFT LoRA adapter on frozen Qwen only; no column/SNN module is attached there (columns are milestone5 experiments, not the arena pipeline).
