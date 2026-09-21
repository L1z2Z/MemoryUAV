#!/bin/bash
# B2_prospective_nohist_blind（baseline_B2_nohist_blind-merged 底座 + prospective 任务
# LoRA 微调，训练时 history_window=1 + blind_position）的 eval。必须与训练一致使用
# history_window 1 和 --blind_position True。
# avoidance_help=False：prospective 低空出生点（中位 2.1m）会触发 L3 冻结+下潜，
# 与 memB2_blind 脚本同步关闭，公平对比。
# prospective 的 Dino 判停自动关闭（eval.py 按任务门控）。
# ⚠ 前置 1：需先完成 B2_prospective_blind 训练。
# ⚠ 前置 2：LoRA 产物需先合并（一次性）：
#   cd Model/LLaMA-UAV && CUDA_VISIBLE_DEVICES=<空闲卡> python tools/merge_b2_lora.py \
#       --base work_dirs/baseline_B2_nohist_blind-merged \
#       --ckpt /data2/shared/xrf/TravelUAV/workdirs/B2_prospective_blind--TravelUAV_memory \
#       --out /data2/shared/xrf/TravelUAV/workdirs/B2_prospective_blind-merged
#   （--base 必须用训练时的实际底座 baseline_B2_nohist_blind-merged；验证报错可加 --skip_verify）

root_dir=/home/hhl/TravelUAV/TravelUAV
model_dir=$root_dir/Model/LLaMA-UAV

CUDA_VISIBLE_DEVICES=6 python -u $root_dir/src/vlnce_src/eval.py \
    --run_type eval \
    --name TravelLLM \
    --gpu_id 7 \
    --simulator_tool_port 30024 \
    --DDP_MASTER_PORT 80046 \
    --batchSize 2 \
    --no_help True \
    --avoidance_help False \
    --history_window 1 \
    --blind_position True \
    --maxWaypoints 650 \
    --dataset_path /data6/shared/TravelUAV_memory \
    --eval_save_path /data2/shared/xrf/TravelUAV/eval_results/memory_prospective/B2_prospective_nohist_blind \
    --model_path /data2/shared/xrf/TravelUAV/workdirs/B2_prospective_blind-merged \
    --vision_tower $model_dir/model_zoo/LAVIS/eva_vit_g.pth \
    --image_processor $model_dir/llamavid/processor/clip-patch14-224 \
    --traj_model_path $model_dir/work_dirs/traj_predictor_bs_128_drop_0.1_lr_5e-4 \
    --eval_json_path $root_dir/data_memory/memory_dataset/prospective/valset.json \
    --map_spawn_area_json_path $root_dir/data_memory/meta/map_spawnarea_info.json \
    --object_name_json_path $root_dir/data_memory/meta/object_description.json \
    --groundingdino_config $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
    --groundingdino_model_path $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino_swint_ogc.pth

# 指标：bash scripts/memory_metric.sh /data2/shared/xrf/TravelUAV/eval_results/memory_prospective/B2_prospective_nohist_blind prospective
# 前置 server：cd airsim_plugin && python AirVLNSimulatorServerTool.py --port 30024 --root_path /data6/shared/TravelUAV_env
