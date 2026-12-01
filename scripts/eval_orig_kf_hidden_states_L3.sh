#!/bin/bash
# key_frame + hidden_states 记忆模型（kf_orig，原始 TravelUAV 数据重训）的 eval。
# 2026-10-21 口径修正：论文 L3 = always_help False + use_gt False（judge_helps
# 门控 + 规则提示），非 no_help（no_help 是自造更难口径，其下一切模型 ≈0；
# 旧结果保留在 kf_hidden_states_avoid/）。本 run 同时是 B1 前提的对照实验：
# kf_orig（wp_mem_proj 可训）在正确口径下 ≥ lora32 本体（≈2.83）⇒ 注入无害，
# B2 全冻兜底可永久关闭；< 2.83 ⇒ 注入有害实锤，B1 冻 wp 决策获直接证据。
# 对照：lora32 本体同口径 scripts/eval_orig_base_lora32_L3.sh（≈2.83，论文 6.31）。
# 判停口径：Dino 判停开 + stationary 关（baseline 时代行为）。

root_dir=/home/hhl/TravelUAV/TravelUAV
model_dir=$root_dir/Model/LLaMA-UAV

CUDA_VISIBLE_DEVICES=0 python -u $root_dir/src/vlnce_src/eval.py \
    --run_type eval \
    --name TravelLLM \
    --gpu_id 7 \
    --simulator_tool_port 30022 \
    --DDP_MASTER_PORT 80088 \
    --batchSize 2 \
    --always_help False \
    --use_gt False \
    --dino_stop True \
    --stationary_window 99999 \
    --maxWaypoints 200 \
    --dataset_path /data6/shared/TravelUAV \
    --eval_save_path /data2/shared/xrf/TravelUAV/eval_results/original/kf_hidden_states_paperL3 \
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
