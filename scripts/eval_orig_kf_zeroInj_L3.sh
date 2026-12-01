#!/bin/bash
# 修复方案 A（零训练注入关断）：kf_orig 副本置零 memory_module.gate +
# wp_mem_proj.weight（tools/zero_injection_copy.py 产物）的 L3 eval。
# 目的：验证"关断注入 ⇒ 飞行通路与底座逐位一致 ⇒ SR 回到底座本体水平"。
# 2026-10-21 口径修正（论文 L3 = 双 False，非 no_help）后，底座本体水平 =
# lora32 ≈2.83（E2 实测）而非 E1=0（E1 是 no_help 口径下的废数字）。
# gate=0 且 wp_proj=0 → 冻结头输入不受 retrieved 影响；读出头/检索通路保留
# （memory 分支仍开启，日志必含 [eval] memory branch ENABLED）。
# 与 eval_orig_kf_hidden_states_L3.sh 仅 model_path / eval_save_path 不同；
# 判停口径同款（Dino 开 + stationary-stop 关，见该脚本头注）。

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
    --eval_save_path /data2/shared/xrf/TravelUAV/eval_results/original/kf_hidden_states_zeroInj \
    --model_path /data4/shared/xrf/TravelUAV/workdirs/kf_hidden_states--zeroInj--TravelUAV_memory \
    --vision_tower $model_dir/model_zoo/LAVIS/eva_vit_g.pth \
    --image_processor $model_dir/llamavid/processor/clip-patch14-224 \
    --traj_model_path $model_dir/work_dirs/traj_predictor_bs_128_drop_0.1_lr_5e-4 \
    --eval_json_path $root_dir/data/uav_dataset/seen_valset.json \
    --map_spawn_area_json_path $root_dir/data/meta/map_spawnarea_info.json \
    --object_name_json_path $root_dir/data/meta/object_description.json \
    --groundingdino_config $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
    --groundingdino_model_path $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino_swint_ogc.pth

# 前置 server（用户启动，可与 E1 共用 30022 —— 但两个 eval 不能同时跑同一端口，
# 串行：E1 完 → 本脚本，或各自换端口+GPU 并行）：
#   cd airsim_plugin && python AirVLNSimulatorServerTool.py --port 30022 --root_path /data6/shared/TravelUAV_env
# 启动后核对 eval 日志必含（RC1 复发防火墙，缺失=记忆分支被静默关闭）：
#   [eval] memory branch ENABLED: memory_type=hidden_states, memory_mode=key_frame
# 判读：bash scripts/metric.sh（ANALYSIS_LIST 加 kf_hidden_states_zeroInj）。
# 预期 = E1（base_lora32merged_L3）；显著低于 E1 ⇒ 置零通路有残余（查探针）。
