#!/bin/bash
# memB2_v4（key_frame 记忆模块 + history_window 50，B2 hist 底座）在 TravelUAV_memory
# PEA 任务上的 eval。注意：必须与训练一致使用 history_window 50（不要带 1）。
# L3 级 assist（仅避障，动作层）；no_help 保持（两者正交）。
# PEA 的 Dino 判停自动关闭（任务路径识别）；终点=回访点=GT 轨迹末点。
# 需先起 simulator server（见文件尾部注释），并确认所用 GPU 与在训/在评任务不冲突。

root_dir=/home/hhl/TravelUAV/TravelUAV
model_dir=$root_dir/Model/LLaMA-UAV

CUDA_VISIBLE_DEVICES=5 python -u $root_dir/src/vlnce_src/eval.py \
    --run_type eval \
    --name TravelLLM \
    --gpu_id 6 \
    --simulator_tool_port 30010 \
    --DDP_MASTER_PORT 80032 \
    --batchSize 2 \
    --no_help True \
    --avoidance_help True \
    --history_window 50 \
    --maxWaypoints 650 \
    --dataset_path /data6/shared/TravelUAV_memory \
    --eval_save_path /data2/shared/xrf/TravelUAV/eval_results/memory_pea/memory_on_B2_hist_v4_avoid \
    --model_path /data2/shared/xrf/TravelUAV/workdirs/memory_key_frame--on_B2_hist_v4--TravelUAV_memory \
    --vision_tower $model_dir/model_zoo/LAVIS/eva_vit_g.pth \
    --image_processor $model_dir/llamavid/processor/clip-patch14-224 \
    --traj_model_path $model_dir/work_dirs/traj_predictor_bs_128_drop_0.1_lr_5e-4 \
    --eval_json_path $root_dir/data_memory/memory_dataset/position_env_action/valset.json \
    --map_spawn_area_json_path $root_dir/data_memory/meta/map_spawnarea_info.json \
    --object_name_json_path $root_dir/data_memory/meta/object_description.json \
    --groundingdino_config $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
    --groundingdino_model_path $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino_swint_ogc.pth

# 前置 server（端口与本脚本一致；多 eval 并行时每个用各自端口）：
#   cd airsim_plugin && python AirVLNSimulatorServerTool.py --port 30000 --root_path /data6/shared/TravelUAV_env
