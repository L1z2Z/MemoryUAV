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
- **Special tokens** (`llamavid/constants.py`): `<wp>`/`<his>` are real tokenizer tokens added at load (travel_util.py `load_model`); sentinel label ids `WAYPOINT_LABEL_TOKEN=-777`, `PROGRESS_LABEL_TOKEN=-888`, `OBS_LABEL_TOKEN=-999` (positions whose hidden states feed the memory bank in key_frame mode); `WAYPOINT_INPUT_TOKEN=1`. Embedding splicing happens in `llamavid_arch.py::prepare_inputs_labels_for_multimodal`.
- **Eval model loading** (`travel_util.py:load_model` → `llamavid/model/builder.py`): auto-detects checkpoint format. Full checkpoints (have `pytorch_model.bin.index.json`, e.g. `llama-uav-lora32-merged` or memory-training outputs; pass NO `--model_base`): loaded via `from_pretrained` **without** `low_cpu_mem_usage` (meta-init leaves raw Parameters like MHA `in_proj` as uninitialized memory → NaN), bf16. `vision_tower`/`vlm_att_*` modules don't exist at `from_pretrained` time (created lazily after) — their weights are restored by `vision_tower.load_model()` (model_zoo, bit-equal) and `initialize_attention_modules`'s for_eval branch (reads them from the index shards; `weight_type` follows main-model dtype — was hardcoded fp16, which damaged bf16 weights' denormals). LoRA-format dirs (`adapter_config.json` present): old PeftModel + `non_lora_trainables.bin` + `mm_projector.bin` path. `batch_size` (from `--batchSize`) flows through `load_pretrained_model` into the model `__init__`, which asserts it — the memory module is sized by it.
- **Simulator** (`airsim_plugin/`): server launches UE map binaries (one port+gpu per scene, round-robin, settings template with 5×256px RGB/depth cams + 2×1024px record cams, ClockSpeed 10, external physics); client tool wraps `airsim.MultirotorClient` per scene.
- **Training** (`llamavid/train/train_uav/train_uav_notice.py`): dataset/collator live inline here (`LazySupervisedDataset`, waypoint supervision). Memory training additionally consumes `instruction_units.json` / `counting_meta.json` per episode (is_mp/unit_id/count labels, see memory module section).
- **`--gpu_id`** selects the sim rendering GPU; `CUDA_VISIBLE_DEVICES` selects the model GPU.

### Memory module (active research)

Long-horizon memory for the **TravelUAV_memory benchmark** (4 tasks: **Sequence / Counting / Pos-Env-Act (PEA) / Prospective**; data at `/data6/shared/TravelUAV_memory` as `{map}/{task}_{seq}/` with `merged_data.json` + `instruction_units.json` + `counting_meta.json` + `objects_info.json` per episode; split JSONs + meta at `data_memory/`; metrics `utils/memory_metric.py` + `scripts/memory_metric.sh` — RMPR/reached/OOR/nDTW (sequence), CE/exact/legal_stop + conditional CE_fail/signed_fail (counting), SRR (PEA), SR/FR/NT (prospective); illegal stops (stuck-kill/collision/timeout cut points) are gated out by a stationary-stop recheck). All memory tasks eval with `--blind_position True` (prompt position hardcoded 0,0,0 + history re-anchored to window start) — the answer ("how many landmarks passed" / "where was X seen") is unobservable from the current frame, so stored past observation is the only information channel.

**Two-arm family** (single ablation variable = memory + history window; both from shared blind base `work_dirs/baseline_B2_nohist_blind-merged`):
- **Control arm B2_nohist**: LoRA r64 α16 d0.05 lr5e-4 + trainable head ("会飞" recipe), `--memory_mode none` (EpisodeStepDataset attach_slots=False → no slot fields → original no-memory forward branch), `--history_window 1`.
- **Memory arm memB2/prog\***: frozen trunk (`--freeze_backbone True`) + tuned `memory_module` + head, `--history_window 50`, `--lora_enable False`.
- B2 training outputs peft format; merge with `tools/merge_b2_lora.py` (auto-detects v2 head; ctor must NOT pass memory_type — prog module shapes depend on it).

**Component inventory, organized by ablation axis** (all in `MemorySmall` `llamavid/model/memory/memory_small.py` + `LlavaLlamaAttForCausalLM`; live per-step flow in the key_frame branch, llava_llama_uav.py:536–624: units encode/cache → reset new-episode slots → gate logit → retrieve → fuse + direct-proj → waypoint head → store → readout heads). Every new module is flag-gated and persisted to config for eval reconstruction (old checkpoints lack the keys → zero-init identity fallbacks in train script / travel_util keep behavior bit-equal):

*Inference-time components:*
1. **Bank (store-all)** — per-slot `bank` of pooled frame means `[T,1,D]`, detached (token-level banks OOM'd at 900-frame episodes; pooling keeps every frame). Parallel `bank_scores` (detached per-frame soft-gate w). Synthetic tail frames (`episode_tail_steps`) never stored (`store_mask`). Reset via `slot_ids`/`slot_starts`. Also `bank_gt` (is_mp frames only) for teacher forcing.
2. **Unit conditioning** — `encode_instruction_units` (frozen LLM mean-pool; offline cache `unit_embed_cache*.pt`, md5-keyed) + `set_units` per episode. Task-conditioning signal for gate/retrieval; units come from `instruction_units.json` (schema `{id, corresponding_id, text, position, environment, action}`, Qwen-split; `traj_idx` maps a unit to its GT trajectory row → is_mp/unit_id/count labels).
3. **Soft-gate scorer** (`scorer` MLP + `align_gate_scale` λ) — per-frame landmark logit `MLP([obs_mean; instr_mean]) + λ·max_u cos(W_mem·obs, W_unit·unit)`; BCE vs soft is_mp labels (`gate_loss_weight`). Doubles as the **counting sensor**: `cnt_sum = Σ_t w_t` (`bank_count_feats`).
4. **Retrieval + bias** (`memory_attn` nn.MHA + `align_scale` β + `w_scale` γ, both zero-init) — attention over the bank with additive bias `β·max_u align + γ·log(w)`.
5. **Fusion gate** (`gate`, warm-init 0.05; per-frame volume w) — `fused = q + gate·w·retrieved`.
6. **wp_mem_proj** — zero-init direct connection `retrieved → waypoint head input` (bypasses the gate·w ≈0.4% suppression; without it the head that decides flight is effectively blind to memory).
7. **Readout heads** — `progress_head` [progress, done] on concat[fused, retrieved]; `goal_head` current→episode-end displacement on retrieved alone (structurally memory-only signal); `count_head` on `[fused, retrieved, cnt_sum]` → count_pred (L1 vs count_label, collator-built from counting_meta `mp_traj_indices_used`).
8. **stop_gate execution** (`stop_gate_mlp`) — `σ(MLP([count_pred, cnt_sum, n]))`; executed scale = raw×gate (direction channel untouched); last layer zero-init + bias 4 → σ(4)≈0.982 identity start. Eval injects `count_targets` n from episode meta (`travel_llm._get_count_target`) and returns the gated copy (llava_llama_uav.py:839–841). **This is the stop mechanism** — converts "counted n landmarks" into "cut throttle".

*Training-only machinery (no params; ablate via flags):*
9. **Supervision split** — non-tail rows supervise RAW scale (gradient identical to healthy pre-prog recipe; no row ever pushes scale down → collapse-to-0 mathematically impossible); tail rows supervise `detach(raw)×gate` with `tail_waypoint_weight 0.0` (head zero-exposure to stop gradients; stop-gate BCE is the gate's only teacher).
10. **Dense auxiliary supervision** — stop-gate BCE (`stop_gate_bce_weight`; per-frame target = count<n — no σ-saturation, label independent of count_pred quality), gate BCE with soft mp targets (mp=1, neighborhood decay 0.2–0.6), InfoNCE `alignment_loss` (frame ↔ its unit).
11. **GT-bank teacher forcing** (`gt_bank_ratio_floor` 0.3, annealed by trainer) — retrieval learns on clean is_mp-only banks first, then weans to the self bank.
12. **Row weighting / tail synthesis** — `mp_loss_boost` 10 (decision frames weighted), `episode_tail_steps` 25 (repeat last frame with GT scale 0 = the no-memory arm's only stop supervision).
13. **Head health (recipe, not memory)** — `--waypoint_head_v2` (head_norm LN front + GELU) + `--revive_waypoint_head` (reinit from dead heads; dead-ReLU heads inherited from baseline_B2_blind caused the all-hover incident); `lr_multi` head ×10 / memory ×2.

**Observed effect per increment** (counting valset 57 eps, legal-stop gated; each failure mode was diagnosed with per-frame probes before the next fix):
- **prog4** (1–6 + healthy head): flies the route correctly (all 57 pass the target <20 m) but never stops — scale≈2.0 constant → exact=0 / legal_stop=0. Memory alone can fly but not stop.
- **prog5** (count head on averaged features + product-law tail supervision): head collapsed to scale 0, gate frozen at σ(4) — all 57 hover at spawn.
- **prog6** (adds 9–11): head survives but count_loss stuck 2.8 (retrieval/fusion are weighted averages — averaging destroys cardinality) and gate stuck at 0.21 (BCE ↔ product-L1 equilibrium with constant count_pred).
- **prog7** (adds cnt_sum Σw into count head input + 3-dim gate input, tail×0): **exact 0.351 / legal_stop 0.860 / CE_mean 1.982 / CE_fail 3.054** — first model that both flies and stops; all failures one-sided (stopped early, never overshot).
- **B2 control**: 0.947 on old data was a shortcut artifact (K==N + stuck-kill lag ≈ R); proper control `B2_counting_blind_nohist` on regenerated data (K>N, randomized spacing) pending as of 2026-10-14.

**Changes vs baseline** (`llava_llama_uav.py`, `llava_llama_uav_origin.py` is the pre-memory copy):
- `forward()` has live memory branches gated on `slot_ids` (llava_llama_uav.py:484–624; the old commented-out integration is gone). Eval early-return returns the gated exec copy; batches without slot fields take the original branch unchanged (bit-equal).
- New flag-gated modules: `memory_module` (MemorySmall: memory_attn/gate/scorer/W_mem/W_unit/align_scale/w_scale/align_gate_scale), `head_norm`, `wp_mem_proj`, `progress_head`, `goal_head`, `count_head`, `stop_gate_mlp`.
- Waypoint loss block: row-level weighting (mp boost × tail weight) + the supervision split (9).
- Collator emits `slot_ids/slot_starts/is_tail/is_mp/gate_targets/unit_ids/count_labels/count_targets`; diagnostics `_last_loss_components` (waypoint/gate/align/progress/done/goal/count/stopbce losses + head_alive/mem_mag/w_mean/wp_proj_mag) feed wandb — head_alive ≈0 = dead-head alarm, w_mean = scorer health.
- Eval side: `travel_llm` injects slot fields only when the checkpoint config has `memory_type`; stationary-stop termination for memory tasks; scale_watchdog hover alarm.

**Streaming episode training** (`train_uav_notice.py`, `--group_by_episode True`): `build_episode_schedule` (offline slot-pool simulation, episode-level shuffle, ragged tail truncated to full-width steps), `EpisodeStepDataset` (one item = one step of num_slots frames; subclasses LazySupervisedDataset reusing `_build_frame_item`; must not shuffle list_data_dict; `attach_slots` False under memory_mode none), `EpisodeStepCollator`, DDP min-steps allreduce, `LLaVATrainer.get_train_dataloader` override (DataLoader batch_size=1; `per_device_train_batch_size` means num_slots).

**Checkpoints / merge tools**: `tools/merge_lora_checkpoint.py` (one-time, lora32 → `llama-uav-lora32-merged`); `tools/merge_b2_lora.py` (B2 arms; v2-head auto-detect; strips memory fields from config so eval takes the no-memory branch). Recipe snapshot (prog7, `scripts/llm/blind/train_memB2_counting_prog7_blind.sh`): memory_type hidden_states + memory_mode key_frame, base = prog4, lr 5e-5 + lr_multi head×10/memory×2, 3 epochs streaming, gt_bank_ratio_floor 0.3, gate_loss 1.0 / align 0.5 / count 1.0 / stopbce 1.0 / progress 0.5 / done 1.0 / goal 0.5.

## Gotchas

- Memory module state lives on the model instance across steps; slot ↔ episode mapping must stay stable within a batch (`slot_ids` are positions, `MemorySmall` builds per-slot banks sized by `batch_size` — batches larger than `batchSize` silently collapse). Reset happens inside forward via `slot_starts` (training: collator derives from `frame==1`; eval: `travel_llm` derives from `len(ep)==1`), only when the checkpoint config has `memory_type`.
- `scripts/eval.sh` points at the every_frame memory checkpoint (`/data2/.../every_frame_hidden_states--TravelUAV--memory_module`), not baseline; `scripts/traj/train_traj_completion.sh` has a stale `root_dir` from another machine.
- Checkpoint genealogy (verified 2026-10-20): `work_dirs/llama-vid-7b-pretrain-224-uav-full-data-lora32` **is the paper's official released weights** (HF `wangxiangyu0814/llama-uav-7b`); `llama-uav-lora32-merged` is its merge product; `-reproduce` is a local June-2026 retrain with no archived metrics. The B2/memB2/blind family trains from `vicuna-7b-v1.5` from scratch (NOT on lora32); only the kf/every_frame arms build on `lora32-merged`.
- Paper L1/L3 calibers = `always_help`×`use_gt` combos (L3 = both False → judge_helps-gated rule notices). The `no_help+avoidance_help` combo (Sept 2026, memory work) is a harder caliber the paper never reported — under it every model (incl. baseline ckpts) scores ≈0; don't compare those numbers to 6.31/17.45.
- `scripts/instruction_splitting/qwen_task_template_formatter.py` once had a DashScope API key hardcoded in its usage docstring (leaked on the public remote; removed 2026-10-21 and scrubbed from history with git-filter-repo). The script reads `DASHSCOPE_API_KEY` from the environment — never commit keys; the old key should be treated as compromised and rotated.
- Claude Code history/memory backup for server migration lives in `claude_history/` (transcripts + memory, tokens redacted). After cloning on a new machine: `bash claude_history/restore.sh`.
- `dagger.py`/training paths expect the raw replay dataset layout (`replay_data_log0.1_image0.5/`), separate from the eval dataset path.
