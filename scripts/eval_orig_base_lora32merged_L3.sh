#!/bin/bash
# E1 对照：kf_orig 的底座 llama-uav-lora32-merged（lora32 原版 merge）本体 L3。
# 背景：kf_orig（该底座 + 冻结 trunk/头只训记忆）L3 160 ep 仅 0.6% SR。
# 2026-10-20 更正：-merged 是论文官方权重 lora32（HF wangxiangyu0814/
# llama-uav-7b）的 merge 产物（此前"论文数字出自 -reproduce"为误载）；但本 run
# 用的 no_help+avoidance_help 是自造口径（论文 L3 = 双 False 规则提示），该口径
# 下一切模型 ≈0，故 E1=0 不定罪底座。merge 无损性待 E3（-merged + 论文口径）判定。
#   ≈6-7%   → 底座健康 + 管线无误 → kf_orig 崩溃归因记忆注入（wp_mem_proj），走 A/B；
#   ≈0.5-2% → 底座本体 L3 弱（merged ≠ -reproduce 质量）→ B 换 -reproduce 底座重训；
#   3-5%    → 混合（底座略弱 + 注入有害）→ B 仍换底座。
# 与 kf L3 脚本仅 model_path / eval_save_path 不同；判停口径同款（Dino 开 +
# stationary-stop 关，见 eval_orig_kf_hidden_states_L3.sh 头注）。
# 该 ckpt 无 memory_type → eval 自动走无记忆分支（不注入 slot 字段）。

root_dir=/home/hhl/TravelUAV/TravelUAV
model_dir=$root_dir/Model/LLaMA-UAV

CUDA_VISIBLE_DEVICES=0 python -u $root_dir/src/vlnce_src/eval.py \
    --run_type eval \
    --name TravelLLM \
    --gpu_id 7 \
    --simulator_tool_port 30022 \
    --DDP_MASTER_PORT 80088 \
    --batchSize 2 \
    --no_help True \
    --avoidance_help True \
    --dino_stop True \
    --stationary_window 99999 \
    --maxWaypoints 200 \
    --dataset_path /data6/shared/TravelUAV \
    --eval_save_path /data2/shared/xrf/TravelUAV/eval_results/original/base_lora32merged_L3 \
    --model_path $model_dir/work_dirs/llama-uav-lora32-merged \
    --vision_tower $model_dir/model_zoo/LAVIS/eva_vit_g.pth \
    --image_processor $model_dir/llamavid/processor/clip-patch14-224 \
    --traj_model_path $model_dir/work_dirs/traj_predictor_bs_128_drop_0.1_lr_5e-4 \
    --eval_json_path $root_dir/data/uav_dataset/seen_valset.json \
    --map_spawn_area_json_path $root_dir/data/meta/map_spawnarea_info.json \
    --object_name_json_path $root_dir/data/meta/object_description.json \
    --groundingdino_config $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
    --groundingdino_model_path $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino_swint_ogc.pth

# 前置 server（用户启动，可复用 kf L3 用的 30022，eval 已停）：
#   cd airsim_plugin && python AirVLNSimulatorServerTool.py --port 30022 --root_path /data6/shared/TravelUAV_env
# 判读：bash scripts/metric.sh（ANALYSIS_LIST 加 base_lora32merged_L3）；
# ~100 ep 即可初判（1% vs 6% 没有混淆空间）。
