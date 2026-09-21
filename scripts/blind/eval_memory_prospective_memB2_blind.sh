#!/bin/bash
# memB2_prospective_blind（v4 记忆配方 blind 版 + history_window 50，基座=memB2_blind）
# 在 TravelUAV_memory prospective 任务上的 eval。必须与训练一致使用 history_window 50
# 和 --blind_position True。
# avoidance_help=False：prospective 出生高度中位仅 2.1m（48 eps 跨 5 图），down<4m /
# 前方植被<8m 极易触发 L3 的"冻结水平位移+下潜"，counting 已实证该模式出生即全灭。
# B2_nohist_blind 脚本同步关闭，任务内公平。
# prospective 的 Dino 判停自动关闭（eval.py 按任务门控）。
# 任务终点 = trajectory.json 末点（merged_data 即由它生成，返航段不在 GT 内）。
# ⚠ 前置：需先完成 memB2_prospective_blind 训练（输出目录根为完整模型）。

root_dir=/home/hhl/TravelUAV/TravelUAV
model_dir=$root_dir/Model/LLaMA-UAV

CUDA_VISIBLE_DEVICES=4 python -u $root_dir/src/vlnce_src/eval.py \
    --run_type eval \
    --name TravelLLM \
    --gpu_id 5 \
    --simulator_tool_port 30023 \
    --DDP_MASTER_PORT 80045 \
    --batchSize 2 \
    --no_help True \
    --avoidance_help False \
    --history_window 50 \
    --blind_position True \
    --maxWaypoints 650 \
    --dataset_path /data6/shared/TravelUAV_memory \
    --eval_save_path /data2/shared/xrf/TravelUAV/eval_results/memory_prospective/memB2_prospective_blind \
    --model_path /data2/shared/xrf/TravelUAV/workdirs/memB2_prospective_blind--TravelUAV_memory \
    --vision_tower $model_dir/model_zoo/LAVIS/eva_vit_g.pth \
    --image_processor $model_dir/llamavid/processor/clip-patch14-224 \
    --traj_model_path $model_dir/work_dirs/traj_predictor_bs_128_drop_0.1_lr_5e-4 \
    --eval_json_path $root_dir/data_memory/memory_dataset/prospective/valset.json \
    --map_spawn_area_json_path $root_dir/data_memory/meta/map_spawnarea_info.json \
    --object_name_json_path $root_dir/data_memory/meta/object_description.json \
    --groundingdino_config $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
    --groundingdino_model_path $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino_swint_ogc.pth

# 指标：bash scripts/memory_metric.sh /data2/shared/xrf/TravelUAV/eval_results/memory_prospective/memB2_prospective_blind prospective
# 前置 server：cd airsim_plugin && python AirVLNSimulatorServerTool.py --port 30023 --root_path /data6/shared/TravelUAV_env
