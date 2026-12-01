#!/bin/bash
# 修复方案 B1（noInject 重训，train_uav_kf_hidden_states_orig_noInject.sh 产物）
# 的 L3 eval（2026-10-21 口径修正：论文 L3 = always_help False + use_gt False，
# 非 no_help——自造口径下一切模型 ≈0，旧口径判读作废）。B1 = 与 prog7 同一个
# 记忆模块：gate 0.05·×10 照训（waypoint+progress 双老师）、检索/读出照训，
# 唯一人为差异 = wp_mem_proj 冻结于零。成功判据 = SR ≥ 2.83（lora32 本体同口径
# 实测，scripts/eval_orig_base_lora32_L3.sh；论文 6.31）；仍 < 底座 ⇒ 启动 B2
# 全冻兜底（gate 0 + wp 0，见训练脚本头注）。
# 训后先跑探针：CKPT=<本产物> PROBE_RECIPE=orig python /tmp/probe_kf_orig_eval_load.py
# 与 eval_orig_kf_zeroInj_L3.sh 仅 model_path / eval_save_path 不同；
# 判停口径同款（Dino 开 + stationary-stop 关，见 eval_orig_kf_hidden_states_L3.sh 头注）。

root_dir=/home/hhl/TravelUAV/TravelUAV
model_dir=$root_dir/Model/LLaMA-UAV

CUDA_VISIBLE_DEVICES=6 python -u $root_dir/src/vlnce_src/eval.py \
    --run_type eval \
    --name TravelLLM \
    --gpu_id 4 \
    --simulator_tool_port 30025 \
    --DDP_MASTER_PORT 80090 \
    --batchSize 2 \
    --always_help False \
    --use_gt False \
    --dino_stop True \
    --stationary_window 99999 \
    --maxWaypoints 200 \
    --dataset_path /data6/shared/TravelUAV \
    --eval_save_path /data2/shared/xrf/TravelUAV/eval_results/original/kf_hidden_states_noInj \
    --model_path /data4/shared/xrf/TravelUAV/workdirs/key_frame_hidden_states--noInj--TravelUAV--memory_module \
    --vision_tower $model_dir/model_zoo/LAVIS/eva_vit_g.pth \
    --image_processor $model_dir/llamavid/processor/clip-patch14-224 \
    --traj_model_path $model_dir/work_dirs/traj_predictor_bs_128_drop_0.1_lr_5e-4 \
    --eval_json_path $root_dir/data/uav_dataset/seen_valset.json \
    --map_spawn_area_json_path $root_dir/data/meta/map_spawnarea_info.json \
    --object_name_json_path $root_dir/data/meta/object_description.json \
    --groundingdino_config $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
    --groundingdino_model_path $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino_swint_ogc.pth

# 前置 server（用户启动，可与 E1/zeroInj 串行共用 30022 —— 不能同时跑同一端口）：
#   cd airsim_plugin && python AirVLNSimulatorServerTool.py --port 30022 --root_path /data6/shared/TravelUAV_env
# 启动后核对 eval 日志必含（RC1 复发防火墙，缺失=记忆分支被静默关闭）：
#   [eval] memory branch ENABLED: memory_type=hidden_states, memory_mode=key_frame
# 判读：bash scripts/metric.sh（ANALYSIS_LIST 加 kf_hidden_states_noInj）。
# 预期 ≥ E1/baseline；显著低于 ⇒ gate·retrieved 融合通路也需监督 → 跑 B2。
