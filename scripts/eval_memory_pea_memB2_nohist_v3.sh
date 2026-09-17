#!/bin/bash
# memory-on-B2（key_frame+hidden_states 记忆模块，B2 底座）在 TravelUAV_memory PEA 任务上的 eval。
# L3 级 assist（仅避障，动作层）；no_help 保持（两者正交）。
# PEA 的 Dino 判停自动关闭（任务路径识别）；终点=回访点=GT 轨迹末点。

root_dir=/home/hhl/TravelUAV/TravelUAV
model_dir=$root_dir/Model/LLaMA-UAV

CUDA_VISIBLE_DEVICES=1 python -u $root_dir/src/vlnce_src/eval.py \
    --run_type eval \
    --name TravelLLM \
    --gpu_id 3 \
    --simulator_tool_port 30000 \
    --DDP_MASTER_PORT 80026 \
    --batchSize 2 \
    --no_help True \
    --avoidance_help True \
    --history_window 1 \
    --maxWaypoints 650 \
    --dataset_path /data6/shared/TravelUAV_memory \
    --eval_save_path /data2/shared/xrf/TravelUAV/eval_results/memory_pea/memory_on_B2_nohist_v3_avoid \
    --model_path /data2/shared/xrf/TravelUAV/workdirs/memory_key_frame--on_B2_nohist_v3--TravelUAV_memory \
    --vision_tower $model_dir/model_zoo/LAVIS/eva_vit_g.pth \
    --image_processor $model_dir/llamavid/processor/clip-patch14-224 \
    --traj_model_path $model_dir/work_dirs/traj_predictor_bs_128_drop_0.1_lr_5e-4 \
    --eval_json_path $root_dir/data_memory/memory_dataset/position_env_action/valset.json \
    --map_spawn_area_json_path $root_dir/data_memory/meta/map_spawnarea_info.json \
    --object_name_json_path $root_dir/data_memory/meta/object_description.json \
    --groundingdino_config $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
    --groundingdino_model_path $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino_swint_ogc.pth

# 前置 server：
#   cd airsim_plugin && python AirVLNSimulatorServerTool.py --port 30016 --root_path /data6/shared/TravelUAV_env
