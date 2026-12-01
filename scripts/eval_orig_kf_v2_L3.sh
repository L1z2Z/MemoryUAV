#!/bin/bash
# kf v2（train_uav_kf_hidden_states_orig_v2.sh 产物：kf_orig 续训 1 epoch +
# wp_mem_proj 解冻 + lr×10 强化直连通路）的 L3 eval，论文口径（always_help
# False + use_gt False，dino 判停开 + stationary 关）。
# 目标：full SR ≥6.31（论文 baseline）。判读分解：SR=抵达×转化，kf_orig 起点
# 5.08%（抵达 7.11% × 转化 71%，197 集前缀配对）——v2 判读与 kf_orig/noInj
# 在共同前缀配对（/tmp/paired_l3.py 模式扩到四方），≥150 集初判（噪声 ±1.5%）。
# 迭代：SR ≥5.5 且转化 ≥75% → 续训第 2 epoch；SR <5 → 按抵达×转化分解定位。
# 判停口径与 kf_orig/noInj/base 三方完全一致（dino_stop True + stationary 99999）。

root_dir=/home/hhl/TravelUAV/TravelUAV
model_dir=$root_dir/Model/LLaMA-UAV

CUDA_VISIBLE_DEVICES=0 python -u $root_dir/src/vlnce_src/eval.py \
    --run_type eval \
    --name TravelLLM \
    --gpu_id 7 \
    --simulator_tool_port 30022 \
    --DDP_MASTER_PORT 80095 \
    --batchSize 2 \
    --always_help False \
    --use_gt False \
    --dino_stop True \
    --stationary_window 99999 \
    --maxWaypoints 200 \
    --dataset_path /data6/shared/TravelUAV \
    --eval_save_path /data2/shared/xrf/TravelUAV/eval_results/original/kf_hidden_states_v2_L3 \
    --model_path /data4/shared/xrf/TravelUAV/workdirs/key_frame_hidden_states--v2--TravelUAV--memory_module \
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
# 判读：bash scripts/metric.sh（ANALYSIS_LIST 换 kf_hidden_states_v2_L3）。
