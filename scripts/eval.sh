#!/bin/bash
# change the dataset_path to your own path

# --no_help True              # 完全不提供任何帮助（notices 全 None，prompt 走默认 stage）
# --memory_help True          # 用记忆点进度词表替代目标导航 5 词表
# --memory_help_radius 10.0   # 记忆点"已抵达"判定半径（米），默认 15

root_dir=. # TravelUAV directory
model_dir=$root_dir/Model/LLaMA-UAV


CUDA_VISIBLE_DEVICES=1 python -u $root_dir/src/vlnce_src/eval.py \
    --run_type eval \
    --name TravelLLM \
    --gpu_id 0 \
    --simulator_tool_port 60000 \
    --DDP_MASTER_PORT 80005 \
    --batchSize 2 \
    --always_help True \
    --use_gt True \
    --maxWaypoints 200 \
    --dataset_path /data6/shared/TravelUAV \
    --eval_save_path /data2/shared/xrf/TravelUAV/eval_results/every_frame_hidden_states--TravelUAV--memory_module \
    --model_path /data2/shared/xrf/TravelUAV/workdirs/every_frame_hidden_states--TravelUAV--memory_module \
    --vision_tower $model_dir/model_zoo/LAVIS/eva_vit_g.pth \
    --image_processor $model_dir/llamavid/processor/clip-patch14-224 \
    --traj_model_path $model_dir/work_dirs/traj_predictor_bs_128_drop_0.1_lr_5e-4 \
    --eval_json_path $root_dir/data/uav_dataset/seen_valset.json \
    --map_spawn_area_json_path $root_dir/data/meta/map_spawnarea_info.json \
    --object_name_json_path $root_dir/data/meta/object_description.json \
    --groundingdino_config $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
    --groundingdino_model_path $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino_swint_ogc.pth 