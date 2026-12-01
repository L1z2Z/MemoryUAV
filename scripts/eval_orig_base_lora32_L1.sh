#!/bin/bash
# E2-L1：lora32 原版（论文官方权重，peft 格式）本体、L1 口径（always_help True +
# use_gt True）——与 baseline 时代已提交 eval.sh（e879e7e/e937144）完全同款 help
# 旗标（那两个脚本即以 -reproduce/reproduce 为 model_path 的 L1 配置）。
# 判据：论文 L1 SR full/easy/hard = 17.45 / 20.26 / 14.02。
# 判读（与 E2-L3 组成管线试金石，~150 ep 初判）：
#   L1≈17 且 L3≈6   → 管线+权重全清（E1/E1'≈0 归因 no_help 口径）→ E3 验 merge；
#   L1≈17 而 L3≈0   → L3 rule-notice 路径回归或口径猜测有误 → worktree@e937144；
#   L1≈0            → 加载/管线/环境回归 → worktree 老代码 + lora32 复跑隔离。
# 与 eval_orig_base_lora32_L3.sh 仅 help 旗标 / 端口 / save 目录不同。

root_dir=/home/hhl/TravelUAV/TravelUAV
model_dir=$root_dir/Model/LLaMA-UAV

CUDA_VISIBLE_DEVICES=6 python -u $root_dir/src/vlnce_src/eval.py \
    --run_type eval \
    --name TravelLLM \
    --gpu_id 7 \
    --simulator_tool_port 30023 \
    --DDP_MASTER_PORT 80094 \
    --batchSize 2 \
    --always_help True \
    --use_gt True \
    --dino_stop True \
    --stationary_window 99999 \
    --maxWaypoints 200 \
    --dataset_path /data6/shared/TravelUAV \
    --eval_save_path /data2/shared/xrf/TravelUAV/eval_results/original/base_lora32_L1 \
    --model_path $model_dir/work_dirs/llama-vid-7b-pretrain-224-uav-full-data-lora32 \
    --model_base $model_dir/model_zoo/vicuna-7b-v1.5 \
    --vision_tower $model_dir/model_zoo/LAVIS/eva_vit_g.pth \
    --image_processor $model_dir/llamavid/processor/clip-patch14-224 \
    --traj_model_path $model_dir/work_dirs/traj_predictor_bs_128_drop_0.1_lr_5e-4 \
    --eval_json_path $root_dir/data/uav_dataset/seen_valset.json \
    --map_spawn_area_json_path $root_dir/data/meta/map_spawnarea_info.json \
    --object_name_json_path $root_dir/data/meta/object_description.json \
    --groundingdino_config $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
    --groundingdino_model_path $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino_swint_ogc.pth

# 前置 server（用户管理；L1 需另起一个端口，与 L3 并行）：
#   cd airsim_plugin && python AirVLNSimulatorServerTool.py --port 30023 --root_path /data6/shared/TravelUAV_env
# 判读：bash scripts/metric.sh（ANALYSIS_LIST=base_lora32_L1）；~150 ep 初判。
