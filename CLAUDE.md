# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

TravelUAV is a UAV vision-language navigation (VLN) project built on AirSim ("Towards Realistic UAV Vision-Language Navigation", arXiv 2410.07087). LLaMA-UAV (a Vicuna-7B MLLM, forked from LLaMA-VID) predicts a 4-dim waypoint (unit direction ×3 + scale) from multi-view camera images + a natural-language instruction; a separate trajectory-completion model (`VisionTrajectoryGenerator`) expands it into 7×3 flyable sub-waypoints in world coordinates.

Active research work: adding a **memory module** for long-horizon navigation (details below). The user communicates in Chinese; code comments are mixed Chinese/English.

## Repository Layout

- `Model/LLaMA-UAV/` — installable `llamavid` package (LLaMA-UAV MLLM), training scripts, `model_zoo/` (Vicuna-7B, EVA-ViT-G, QFormer weights), `work_dirs/` (checkpoints)
- `src/` — closed-loop pipeline: `vlnce_src/` (eval/dagger entry points, env, assist), `model_wrapper/` (`TravelModelWrapper`), `common/param.py` (all CLI args)
- `airsim_plugin/` — simulator server/client tools (msgpack-rpc)
- `scripts/` — eval/dagger/metric shell scripts + `instruction_splitting/` (Qwen-based instruction → units)
- `utils/` — metrics, env helpers
- `data/` — **symlink** to `/data6/shared/TravelUAV_data_json/data` (dataset split JSONs + meta); raw dataset at `/data6/shared/TravelUAV/`

## Commands

Environment: conda env `llamauav_origin` (python 3.10, torch 2.0.1+cu118, flash-attn 2.5.9.post1). Setup: `cd Model/LLaMA-UAV && pip install -e .` then `pip install -r requirement.txt` (from repo root). No test suite or linter is configured.

```bash
# 1. Simulator server (must run before eval/dagger; edits env paths env_exec_path_dict in AirVLNSimulatorServerTool.py)
cd airsim_plugin && python AirVLNSimulatorServerTool.py --port 30000 --root_path /path/to/envs

# 2. Closed-loop evaluation (batchSize 2, seen_valset.json; dataset/model paths are edited in the .sh)
bash scripts/eval.sh

# 3. Metrics (NE/SPL etc. over eval results dirs; edit ANALYSIS_LIST/ROOT_DIR inside)
bash scripts/metric.sh

# DAgger data collection
bash scripts/dagger_NYC.sh

# Train UAV navigation LLM (deepspeed zero2, 8 GPUs, LoRA r64)
bash Model/LLaMA-UAV/scripts/llm/train_uav_llm.sh

# Train trajectory completion model
bash Model/LLaMA-UAV/scripts/traj/train_traj_completion.sh

# Dataset preprocessing (merged_data.json per episode, image tensors)
python Model/LLaMA-UAV/tools/generate_merged_json.py --root_dir <dataset>
python Model/LLaMA-UAV/tools/preprocess_image2tensor.py --root_dir <dataset>

# Instruction → memory units via Qwen API (needs DASHSCOPE_API_KEY; writes instruction_units.json)
python scripts/instruction_splitting/qwen_task_template_formatter.py --input <input.json> --template scripts/instruction_splitting/instruction_unit_template.json --output <out.json>
```

Shell scripts hardcode absolute paths (`root_dir`, `dataset_path`, `model_path`) — check them before running.

## Architecture

### Closed-loop evaluation flow

`src/vlnce_src/eval.py` → per minibatch: `EvalBatchState` (closeloop_util.py) resets `AirVLNENV` (env_uav.py) → per step t (up to maxWaypoints):
1. `TravelModelWrapper.prepare_inputs(episodes, target_positions, instructions_units, assist_notices)` builds the prompt: `Stage:{notice}\n\nPrevious displacement:{delta}\n\nCurrent position:{pos}\n\nCurrent image:<image>\n\nInstruction:{...}`
2. LLM forward → 4-dim waypoint (with NaN guard/fallback)
3. Traj model → 7 world waypoints → `env.makeActions()` flies ≤5 sub-frames in AirSim → `env.get_obs()` returns 5 new obs
4. `Assist` (depth + GroundingDINO) checks collision and picks next stage notice; `DinoMonitor.predict_done` (target detected <18 m) decides stop
5. Episode ends on: success (predicted done + distance ≤20 m), collision, stuck (distance increasing 10 frames), or maxWaypoints. Finished episodes saved under `eval_save_path/{success_,oracle_,}<seq>` — already-saved sequences are skipped on rerun.

### Key components

- **`LlavaLlamaAttForCausalLM`** (`Model/LLaMA-UAV/llamavid/model/language_model/llava_llama_uav.py`): Vicuna-7B + EVA-ViT-G + prompt-conditioned QFormer (LLaMA-VID style token compression: `his_token` for history frames `[-55:-5]`, `vis_token` for current frames `[-5:]`). Waypoint head reads the hidden state at the `WAYPOINT_LABEL_TOKEN` position. Loss = L1 on scale + cosine on direction. `llava_llama_uav_origin.py` is the pre-memory copy.
- **Special tokens** (`llamavid/constants.py`): `<wp>`/`<his>` are real tokenizer tokens added at load (travel_util.py `load_model`); sentinel label ids `WAYPOINT_LABEL_TOKEN=-777`, `PROGRESS_LABEL_TOKEN=-888` (newly added, placeholder for progress prediction); `WAYPOINT_INPUT_TOKEN=1`. Embedding splicing happens in `llamavid_arch.py::prepare_inputs_labels_for_multimodal`.
- **Eval model loading** (`travel_util.py:load_model` → `llamavid/model/builder.py`): auto-detects checkpoint format. Full checkpoints (have `pytorch_model.bin.index.json`, e.g. `llama-uav-lora32-merged` or memory-training outputs; pass NO `--model_base`): loaded via `from_pretrained` **without** `low_cpu_mem_usage` (meta-init leaves raw Parameters like MHA `in_proj` as uninitialized memory → NaN), bf16. `vision_tower`/`vlm_att_*` modules don't exist at `from_pretrained` time (created lazily after) — their weights are restored by `vision_tower.load_model()` (model_zoo, bit-equal) and `initialize_attention_modules`'s for_eval branch (reads them from the index shards; `weight_type` follows main-model dtype — was hardcoded fp16, which damaged bf16 weights' denormals). LoRA-format dirs (`adapter_config.json` present): old PeftModel + `non_lora_trainables.bin` + `mm_projector.bin` path. `batch_size` (from `--batchSize`) flows through `load_pretrained_model` into the model `__init__`, which asserts it — the memory module is sized by it.
- **Simulator** (`airsim_plugin/`): server launches UE map binaries (one port+gpu per scene, round-robin, settings template with 5×256px RGB/depth cams + 2×1024px record cams, ClockSpeed 10, external physics); client tool wraps `airsim.MultirotorClient` per scene.
- **Training** (`llamavid/train/train_uav/train_uav_notice.py`): dataset/collator live inline here (`LazySupervisedDataset`, waypoint supervision). Training does not use instruction units yet.
- **`--gpu_id`** selects the sim rendering GPU; `CUDA_VISIBLE_DEVICES` selects the model GPU.

### Memory module (work in progress)

Design (4 stages): **store → compress (optional) → retrieve → fuse**. Because navigation is long-horizon with many redundant frames, only key memories correlated with the task instruction are stored — at **memory points (mp)**: landmarks (e.g. a dog, a red car) or intersections where the UAV must decide which way to fly. A dedicated memory benchmark is being built with four task types: **Sequence, Counting, Pos-Env-Act, Prospective** (not yet in the repo).

- **`MemoryModule`** (`llamavid/model/memory/memory_module.py`): old v0 design, superseded by `MemorySmall` (`memory_small.py`, model attribute `memory_module`): every_frame + waypoint_feat working memory; per-slot banks `[T,1,D]` (reshape to `[1,T,D]` for batch_first MHA); fusion `q + gate·attn(q, bank)` with zero-init gate (identity at init, no LayerNorm); stores RAW (pre-fusion) detached features. Unified reset via `slot_ids`/`slot_starts` in `forward()` (training: collator derives slot_starts from `frame==1`; eval: wrapper derives from `len(ep)==1`).
- **Streaming episode training** (`train_uav_notice.py`, `--group_by_episode True`): `build_episode_schedule` (offline slot-pool simulation, episode-level shuffle, ragged tail truncated to full-width steps), `EpisodeStepDataset` (one item = one step of num_slots frames; subclasses LazySupervisedDataset reusing `_build_frame_item`; must not shuffle list_data_dict), `EpisodeStepCollator`, DDP min-steps allreduce, `LLaVATrainer.get_train_dataloader` override (DataLoader batch_size=1; `per_device_train_batch_size` means num_slots). Memory training config: `--freeze_backbone True --tune_mm_mlp_adapter False --tune_waypoint_predictor True --tune_memory_module True --lora_enable False`.
- **`tools/merge_lora_checkpoint.py`**: one-time tool that converts the LoRA-format lora32 checkpoint into `work_dirs/llama-uav-lora32-merged` (from_pretrained-able full model: base+LoRA merged, heads/vlm_att from bins). Built-in forward-equivalence verification vs the eval load path (PASS at bf16 noise level). Pitfalls encoded in the script: no `low_cpu_mem_usage` (meta-init skips raw Parameters → NaN in MHA in_proj), `cfg.vocab_size` must be reset to base's 32000 before load, verify namespace needs `compress_type="mean"`.
- **Old design notes** (`memory_module.py`): instruction-unit cosine retrieval (threshold 0.7, monotonic mem_progress), gated cross-attention fusion — kept for reference; instruction_units.json plumbing still wired through env_uav/closeloop_util/travel_llm but no files exist in datasets.
- **Integration in `forward()`** (llava_llama_uav.py:224–264) is currently **commented out**; the intended flow: `reset_memory` (episode start) encodes instruction units via `encode_instruction_units` (base Llama mean-pool, L2-norm) → `retrieve_memory(raw_waypoints_feat)` before the waypoint head → `store_memory(raw_waypoints_feat)`.
- **Instruction units data flow**: `instruction_units.json` next to each episode's `merged_data.json` (schema: `{id, corresponding_id, text, position, environment, action}` from the Qwen splitter; `corresponding_id` links anaphoric units like "go back to where you turned right") → `env_uav.py:143–150` extracts `[unit['environment']]` → `EvalBatchState.instructions_units` → `TravelModelWrapper.prepare_inputs` tokenizes (`max_length=32`) and sets `reset_memory = (len(episodes[0]) == 1)` → model forward. **No `instruction_units.json` files exist in the dataset yet**, so units default to `None` end-to-end.

## Gotchas

- `reset_memory` is derived from `episodes[0]` only but applied batch-wide; memory module state lives on the model instance across steps, so batch slot ↔ episode mapping must stay stable.
- `scripts/eval.sh` points at the `-reproduce` checkpoint; `scripts/traj/train_traj_completion.sh` has a stale `root_dir` from another machine.
- A DashScope API key is committed in `scripts/instruction_splitting/qwen_task_template_formatter.py`'s usage docstring — do not copy it into new files or docs.
- `dagger.py`/training paths expect the raw replay dataset layout (`replay_data_log0.1_image0.5/`), separate from the eval dataset path.
