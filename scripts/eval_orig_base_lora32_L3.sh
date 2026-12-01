#!/bin/bash
# E2-L3：lora32 原版（论文官方权重，HF wangxiangyu0814/llama-uav-7b，peft 格式）
# 本体、论文 L3 口径。2026-10-20 考古定案：
#   ① lora32 = 论文发布权重（README.md:69-71）；-merged 是它当天 merge 的产物；
#     此前"E1 头注：论文数字出自 -reproduce"为错误记载（-reproduce 只是
#     2026-06 本地复现 run，本仓无其指标存档）。
#   ② 论文 L1/L2/L3 = always_help×use_gt 组合（baseline 时代 param.py 仅这两个
#     开关，assist.py:249-267）。L3 = 双 False：judge_helps 门控 + 规则 left/right
#     提示——不是"无提示"。no_help+avoidance_help 是 9 月记忆工作自造的更难口径，
#     该口径下一切模型 ≈0（-reproduce 0.23% / -merged 0% / kf_orig 0.6% / 健康
#     记忆臂 2.5%），与论文 6.31 不可比。
# 判读（lora32 = 管线试金石，~150 ep 初判）：
#   ≈6.31（9.55/2.36 easy/hard）→ 管线+权重全清，E1/E1'≈0 归因 no_help 口径；
#   ≈0 而 E2-L1≈17  → assist 规则提示路径回归或口径猜测有误 → worktree@e937144 对照；
#   L1 也 ≈0        → 加载/管线/环境回归 → worktree 老代码 + lora32 复跑隔离。
# 与 eval_orig_base_lora32_L1.sh 仅 help 旗标 / 端口 / save 目录不同。

root_dir=/home/hhl/TravelUAV/TravelUAV
model_dir=$root_dir/Model/LLaMA-UAV

CUDA_VISIBLE_DEVICES=0 python -u $root_dir/src/vlnce_src/eval.py \
    --run_type eval \
    --name TravelLLM \
    --gpu_id 7 \
    --simulator_tool_port 30022 \
    --DDP_MASTER_PORT 80093 \
    --batchSize 2 \
    --always_help False \
    --use_gt False \
    --dino_stop True \
    --stationary_window 99999 \
    --maxWaypoints 200 \
    --dataset_path /data6/shared/TravelUAV \
    --eval_save_path /data2/shared/xrf/TravelUAV/eval_results/original/base_lora32_L3 \
    --model_path $model_dir/work_dirs/llama-vid-7b-pretrain-224-uav-full-data-lora32 \
    --model_base $model_dir/model_zoo/vicuna-7b-v1.5 \
    --vision_tower $model_dir/model_zoo/LAVIS/eva_vit_g.pth \
    --image_processor $model_dir/llamavid/processor/clip-patch14-224 \
    --traj_model_path $model_dir/work_dirs/traj_predictor_bs_128_drop_0.1_lr_5e-4 \
    --eval_json_path $root_dir/data/uav_dataset/seen_valset.json \
    --map_spawn_area_json_path $root_dir/data/meta/map_spawnarea_info.json \
    --object_name_json_path $root_dir/data/meta/object_description.json \
    --groundingdino_config $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
    --groundingdino_model_path $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino_swint_ogc.pth

# 前置 server（用户管理；30022 已在跑则直接用）：
#   cd airsim_plugin && python AirVLNSimulatorServerTool.py --port 30022 --root_path /data6/shared/TravelUAV_env
# 与 L1 并行时各占一端口+GPU（本脚本 30022/CUDA0，L1 30023/CUDA6）。
# 判读：bash scripts/metric.sh（ANALYSIS_LIST=base_lora32_L3）；~150 ep 初判。
