#!/bin/bash
# E1' 对照（2026-10-20 考古后定位已变）：-reproduce = 2026-06-08 本地复现 run
# （非论文权重，本仓无其指标存档）；lora32 原版才是论文官方权重（HF
# wangxiangyu0814/llama-uav-7b，README.md:69-71），-merged 即其 merge 产物。
# 本脚本与本 run（440 ep SR=0.23，1 oracle，净位移中位 224m）使用的
# no_help+avoidance_help 是 9 月记忆工作自造口径——论文 L3 = always_help False +
# use_gt False（规则 left/right 提示，assist.py:249-267），两者不可比；该口径下
# 一切模型 ≈0。E1/E1' 的数字不构成对 ckpt 的定罪，重测请用
# eval_orig_base_lora32_L3.sh（lora32 本体 + 论文口径）。原判读树：
#   ≈6.31   → 管线洗清 + lora32(-merged) 底座定罪 → merge -reproduce 为完整
#             ckpt（E1'' 复验）→ B1 训练底座切换（见 plans/e1-100...md 步骤4）；
#   ≈0      → 管线/环境问题（非底座）→ 步骤5 深查（dino 判停链路/口径矩阵）；
#   2-4%    → 底座弱 + 疑似小口径偏差 → 仍换底座，记录口径疑点。
# 与 E1 脚本 diff：model_path（peft 格式）+ 加 --model_base（peft 加载必需，
# builder 从 base 建模型再挂 adapter/non_lora/mm_projector）+ save 目录 + 端口。
# 该 ckpt config 无 memory_type → eval 走无记忆分支；加载日志出现
# wp_mem_proj 缺键零化打印属预期（travel_util 兜底），不影响 baseline 行为。
# 判停口径同 E1（Dino 开 + stationary 关，baseline 时代口径显式化）。

root_dir=/home/hhl/TravelUAV/TravelUAV
model_dir=$root_dir/Model/LLaMA-UAV

CUDA_VISIBLE_DEVICES=0 python -u $root_dir/src/vlnce_src/eval.py \
    --run_type eval \
    --name TravelLLM \
    --gpu_id 7 \
    --simulator_tool_port 30022 \
    --DDP_MASTER_PORT 80092 \
    --batchSize 2 \
    --no_help True \
    --avoidance_help True \
    --dino_stop True \
    --stationary_window 99999 \
    --maxWaypoints 200 \
    --dataset_path /data6/shared/TravelUAV \
    --eval_save_path /data2/shared/xrf/TravelUAV/eval_results/original/base_reproduce_L3 \
    --model_path $model_dir/work_dirs/llama-vid-7b-pretrain-224-uav-full-data-lora32-reproduce \
    --model_base $model_dir/model_zoo/vicuna-7b-v1.5 \
    --vision_tower $model_dir/model_zoo/LAVIS/eva_vit_g.pth \
    --image_processor $model_dir/llamavid/processor/clip-patch14-224 \
    --traj_model_path $model_dir/work_dirs/traj_predictor_bs_128_drop_0.1_lr_5e-4 \
    --eval_json_path $root_dir/data/uav_dataset/seen_valset.json \
    --map_spawn_area_json_path $root_dir/data/meta/map_spawnarea_info.json \
    --object_name_json_path $root_dir/data/meta/object_description.json \
    --groundingdino_config $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
    --groundingdino_model_path $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino_swint_ogc.pth

# 前置 server（用户管理，复用 30022；先停掉仍在跑的 E1 再起本脚本——同端口
# 不能并行）：
#   cd airsim_plugin && python AirVLNSimulatorServerTool.py --port 30022 --root_path /data6/shared/TravelUAV_env
# 判读：bash scripts/metric.sh（ANALYSIS_LIST 加 base_reproduce_L3）；
# ~100 ep 即可初判（0 vs 6% 没有混淆空间）。
