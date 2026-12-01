#!/bin/bash
# 修复方案 B1（noInject 重训）副本的 L1 eval：always_help + use_gt（GT 引导
# stage notice），对照 baseline 论文 L1 SR full/easy/hard = 17.45 / 20.26 / 14.02
# 与旧 every_frame 记忆模型 L1（22.57，记忆分支开启时）。注意不要用 --no_help。
# history_window (50) / blind_position (False) 用 eval 默认，与训练一致。
# 判停口径（2026-10-16 对齐 baseline 时代）：Dino 开 + stationary-stop 关
# （--stationary_window 99999，见 eval_orig_kf_hidden_states_L3.sh 头注）。
# 与 eval_orig_kf_noInj_L3.sh 仅 help 旗标 / 端口 / save 目录不同。

root_dir=/home/hhl/TravelUAV/TravelUAV
model_dir=$root_dir/Model/LLaMA-UAV

CUDA_VISIBLE_DEVICES=6 python -u $root_dir/src/vlnce_src/eval.py \
    --run_type eval \
    --name TravelLLM \
    --gpu_id 7 \
    --simulator_tool_port 30025 \
    --DDP_MASTER_PORT 80091 \
    --batchSize 2 \
    --always_help True \
    --use_gt True \
    --dino_stop True \
    --stationary_window 99999 \
    --maxWaypoints 200 \
    --dataset_path /data6/shared/TravelUAV \
    --eval_save_path /data2/shared/xrf/TravelUAV/eval_results/original/kf_hidden_states_noInj_L1 \
    --model_path /data4/shared/xrf/TravelUAV/workdirs/key_frame_hidden_states--noInj--TravelUAV--memory_module \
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
