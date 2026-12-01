#!/bin/bash
# key_frame + hidden_states 记忆模型（原始 TravelUAV 数据重训）的 eval。
# L1 级 assist：always_help + use_gt（GT 引导的 stage notice）——与 baseline 论文
# L1 数字（SR full/easy/hard = 17.45 / 20.26 / 14.02）及旧 every_frame 记忆模型
# L1 run（22.57，记忆分支开启时）同一配置。注意不要用 --no_help 当 L1。
# history_window (50) / blind_position (False) 用 eval 默认，与训练一致。
# 判停口径（2026-10-16 对齐 baseline 时代）：原始数据集 = Dino 判停（--dino_stop
# True）+ stationary-stop 关停（--stationary_window 99999；它是记忆 benchmark 时代
# 新增的全任务终止，baseline 数字产生时不存在）。

root_dir=/home/hhl/TravelUAV/TravelUAV
model_dir=$root_dir/Model/LLaMA-UAV

CUDA_VISIBLE_DEVICES=6 python -u $root_dir/src/vlnce_src/eval.py \
    --run_type eval \
    --name TravelLLM \
    --gpu_id 7 \
    --simulator_tool_port 30023 \
    --DDP_MASTER_PORT 80089 \
    --batchSize 2 \
    --always_help True \
    --use_gt True \
    --dino_stop True \
    --stationary_window 99999 \
    --maxWaypoints 200 \
    --dataset_path /data6/shared/TravelUAV \
    --eval_save_path /data2/shared/xrf/TravelUAV/eval_results/original/kf_hidden_states_L1 \
    --model_path /data4/shared/xrf/TravelUAV/workdirs/key_frame_hidden_states--TravelUAV--memory_module \
    --vision_tower $model_dir/model_zoo/LAVIS/eva_vit_g.pth \
    --image_processor $model_dir/llamavid/processor/clip-patch14-224 \
    --traj_model_path $model_dir/work_dirs/traj_predictor_bs_128_drop_0.1_lr_5e-4 \
    --eval_json_path $root_dir/data/uav_dataset/seen_valset.json \
    --map_spawn_area_json_path $root_dir/data/meta/map_spawnarea_info.json \
    --object_name_json_path $root_dir/data/meta/object_description.json \
    --groundingdino_config $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
    --groundingdino_model_path $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino_swint_ogc.pth

# 前置 server（用户启动；与 L3 并行时各占一个端口+GPU）：
#   cd airsim_plugin && python AirVLNSimulatorServerTool.py --port 30023 --root_path /data6/shared/TravelUAV_env
# 启动后核对 eval 日志必含（RC1 复发防火墙，缺失=记忆分支被静默关闭）：
#   [eval] memory branch ENABLED: memory_type=hidden_states, memory_mode=key_frame
