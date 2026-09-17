#!/bin/bash
# 原始模型（无 memory_module）在 TravelUAV_memory sequence 任务上的 eval。
# 前置：simulator server 已启动（见文件底部注释）。每任务/每模型独立结果目录。

root_dir=/home/hhl/TravelUAV/TravelUAV # TravelUAV directory
model_dir=$root_dir/Model/LLaMA-UAV

CUDA_VISIBLE_DEVICES=6 python -u $root_dir/src/vlnce_src/eval.py \
    --run_type eval \
    --name TravelLLM \
    --gpu_id 7 \
    --simulator_tool_port 30010 \
    --DDP_MASTER_PORT 80015 \
    --batchSize 2 \
    --no_help True \
    --avoidance_help True \
    --history_window 1 \
    --maxWaypoints 400 \
    --dataset_path /data6/shared/TravelUAV_memory \
    --eval_save_path /data2/shared/xrf/TravelUAV/eval_results/memory_pea/baseline_B2_nohist_avoid \
    --model_path /home/hhl/TravelUAV/TravelUAV/Model/LLaMA-UAV/work_dirs/baseline_B2_nohist-merged \
    --vision_tower $model_dir/model_zoo/LAVIS/eva_vit_g.pth \
    --image_processor $model_dir/llamavid/processor/clip-patch14-224 \
    --traj_model_path $model_dir/work_dirs/traj_predictor_bs_128_drop_0.1_lr_5e-4 \
    --eval_json_path $root_dir/data_memory/memory_dataset/position_env_action/valset.json \
    --map_spawn_area_json_path $root_dir/data_memory/meta/map_spawnarea_info.json \
    --object_name_json_path $root_dir/data_memory/meta/object_description.json \
    --groundingdino_config $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
    --groundingdino_model_path $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino_swint_ogc.pth

# 前置 server（另开终端，保持运行）：
#   cd airsim_plugin && python AirVLNSimulatorServerTool.py --port 30000 --root_path /data6/shared/TravelUAV_env
# 注：
#  - 五张地图二进制已就位（London_Street 经注册表别名映射），全量 87 episodes。
#  - 换记忆模型跑对比时：换 --model_path（其 config 带 memory_type 会自动走记忆分支）
#    并换 --eval_save_path（如 memory_sequence/key_frame_v2）。
