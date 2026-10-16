#!/bin/bash
# every_frame + waypoint_feat 记忆模型（stage-1 checkpoint，原始 TravelUAV 数据训练）
# 在原始 TravelUAV 数据集上的 eval。L3 级 assist（仅避障，动作层）；no_help。

root_dir=/home/hhl/TravelUAV/TravelUAV
model_dir=$root_dir/Model/LLaMA-UAV

CUDA_VISIBLE_DEVICES=6 python -u $root_dir/src/vlnce_src/eval.py \
    --run_type eval \
    --name TravelLLM \
    --gpu_id 6 \
    --simulator_tool_port 30022 \
    --DDP_MASTER_PORT 80088 \
    --batchSize 2 \
    --no_help True \
    --avoidance_help True \
    --maxWaypoints 200 \
    --dataset_path /data6/shared/TravelUAV \
    --eval_save_path /data2/shared/xrf/TravelUAV/eval_results/original/every_frame_waypoint_feat_avoid \
    --model_path /data2/shared/xrf/TravelUAV/workdirs/every_frame_waypoint_feat--TravelUAV--memory_module \
    --vision_tower $model_dir/model_zoo/LAVIS/eva_vit_g.pth \
    --image_processor $model_dir/llamavid/processor/clip-patch14-224 \
    --traj_model_path $model_dir/work_dirs/traj_predictor_bs_128_drop_0.1_lr_5e-4 \
    --eval_json_path $root_dir/data/uav_dataset/seen_valset.json \
    --map_spawn_area_json_path $root_dir/data/meta/map_spawnarea_info.json \
    --object_name_json_path $root_dir/data/meta/object_description.json \
    --groundingdino_config $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
    --groundingdino_model_path $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino_swint_ogc.pth

# 前置 server：
#   cd airsim_plugin && python AirVLNSimulatorServerTool.py --port 30013 --root_path /data6/shared/TravelUAV_env
