#!/bin/bash
# key_frame + hidden_states 记忆模型（原始 TravelUAV 数据重训）的 eval。
# L3 级 assist（仅避障，动作层干预）；no_help。
# 对照 baseline 论文数字：L3 SR full/easy/hard = 6.31 / 9.55 / 2.36。

root_dir=/home/hhl/TravelUAV/TravelUAV
model_dir=$root_dir/Model/LLaMA-UAV

CUDA_VISIBLE_DEVICES=5 python -u $root_dir/src/vlnce_src/eval.py \
    --run_type eval \
    --name TravelLLM \
    --gpu_id 7 \
    --simulator_tool_port 30022 \
    --DDP_MASTER_PORT 80088 \
    --batchSize 2 \
    --no_help True \
    --avoidance_help True \
    --maxWaypoints 200 \
    --dataset_path /data6/shared/TravelUAV \
    --eval_save_path /data2/shared/xrf/TravelUAV/eval_results/original/kf_hidden_states_avoid \
    --model_path /data4/shared/xrf/TravelUAV/workdirs/key_frame_hidden_states--TravelUAV--memory_module \
    --vision_tower $model_dir/model_zoo/LAVIS/eva_vit_g.pth \
    --image_processor $model_dir/llamavid/processor/clip-patch14-224 \
    --traj_model_path $model_dir/work_dirs/traj_predictor_bs_128_drop_0.1_lr_5e-4 \
    --eval_json_path $root_dir/data/uav_dataset/seen_valset.json \
    --map_spawn_area_json_path $root_dir/data/meta/map_spawnarea_info.json \
    --object_name_json_path $root_dir/data/meta/object_description.json \
    --groundingdino_config $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
    --groundingdino_model_path $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino_swint_ogc.pth

# 前置 server（用户启动）：
#   cd airsim_plugin && python AirVLNSimulatorServerTool.py --port 30022 --root_path /data6/shared/TravelUAV_env
# 启动后核对 eval 日志必含（RC1 复发防火墙，缺失=记忆分支被静默关闭）：
#   [eval] memory branch ENABLED: memory_type=hidden_states, memory_mode=key_frame
