#!/bin/bash
# B2_counting_blind_nohist（无记忆对照臂，新 counting 数据重训版）的 eval。
# 对照 memB2_counting_prog7（scripts/blind/eval_memory_counting_memB2_blind.sh，
# 同 valset 57 ep / 同终止判据 / 同 stationary-stop 口径），差值 = 记忆模块的
# 真实贡献。必须与训练一致使用 history_window 1 和 --blind_position True
# （训练时 w1+blind，eval 二者缺一不可）。
# ⚠ 旧模型 /data2/.../B2_counting_blind-merged 与旧 eval 目录
#   memory_counting/B2_counting_nohist_blind 是 2026-09-26 数据重做前的产物，
#   与新 valset 不可比（本目录换新名 B2_counting_blind_nohist 避免按目录跳过）。
# avoidance_help=False：与 memB2 版脚本对齐（任务内公平；沿袭旧 ModularPark 实证
# 出生点植被触发 L3 冻结位移致全灭）。
# counting 的 Dino 判停自动关闭（eval.py 按任务门控）；终止靠 stationary-stop。
# 预期现象：B2 无记忆且盲位置（w1）下无计数信息源 → 沿路线匀速飞过头被
# stuck-kill（CE 高 / legal_stop 低）。它败得"体面"即对照有效；若 B2 能停在
# 目标附近，说明新数据仍有无记忆捷径（K==N 残留），prog7 优势的解释要重审。
# ⚠ 前置：B2_counting_blind_nohist 训练产物是 peft/LoRA 格式，需先合并（merge
#   工具已支持 v2 头自动探测，2026-10-13）：
#   cd Model/LLaMA-UAV && CUDA_VISIBLE_DEVICES=<空闲卡> python tools/merge_b2_lora.py \
#       --base work_dirs/baseline_B2_nohist_blind-merged \
#       --ckpt /data2/shared/xrf/TravelUAV/workdirs/B2_counting_blind_nohist--TravelUAV_memory \
#       --out /data2/shared/xrf/TravelUAV/workdirs/B2_counting_blind_nohist-merged
#   （--base 必须用训练时的实际底座 baseline_B2_nohist_blind-merged；报错可加 --skip_verify）

root_dir=/home/hhl/TravelUAV/TravelUAV
model_dir=$root_dir/Model/LLaMA-UAV

CUDA_VISIBLE_DEVICES=6 python -u $root_dir/src/vlnce_src/eval.py \
    --run_type eval \
    --name TravelLLM \
    --gpu_id 6 \
    --simulator_tool_port 30022 \
    --DDP_MASTER_PORT 80044 \
    --batchSize 2 \
    --no_help True \
    --avoidance_help False \
    --history_window 1 \
    --blind_position True \
    --maxWaypoints 300 \
    --dataset_path /data6/shared/TravelUAV_memory \
    --eval_save_path /data2/shared/xrf/TravelUAV/eval_results/memory_counting/B2_counting_blind_nohist \
    --model_path /data2/shared/xrf/TravelUAV/workdirs/B2_counting_blind_nohist-merged \
    --vision_tower $model_dir/model_zoo/LAVIS/eva_vit_g.pth \
    --image_processor $model_dir/llamavid/processor/clip-patch14-224 \
    --traj_model_path $model_dir/work_dirs/traj_predictor_bs_128_drop_0.1_lr_5e-4 \
    --eval_json_path $root_dir/data_memory/memory_dataset/counting/valset.json \
    --map_spawn_area_json_path $root_dir/data_memory/meta/map_spawnarea_info.json \
    --object_name_json_path $root_dir/data_memory/meta/object_description.json \
    --groundingdino_config $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
    --groundingdino_model_path $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino_swint_ogc.pth

# 指标：bash scripts/memory_metric.sh /data2/shared/xrf/TravelUAV/eval_results/memory_counting/B2_counting_blind_nohist counting
# 前置 server（端口与本脚本一致；与其他 eval 并行时各用各的端口）：
#   cd airsim_plugin && python AirVLNSimulatorServerTool.py --port 30022 --root_path /data6/shared/TravelUAV_env
