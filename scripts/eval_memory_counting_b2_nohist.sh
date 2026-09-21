#!/bin/bash
# B2_counting_nohist（baseline_B2-merged 底座 + counting 任务 LoRA 微调，训练时
# history_window=1）的 eval。必须与训练一致使用 history_window 1。
# avoidance_help=False：counting 固定出生点前方 4.71m/下方 1.96m 有植被，L3 避障
# 必然冻结水平位移并触发下潜，任何模型都无法起飞（与 memB2 脚本同步关闭，公平对比）。
# counting 的 Dino 判停自动关闭（eval.py 按任务门控）。
# ⚠ 前置：B2_counting 训练产物是 peft/LoRA 格式，需先合并成完整模型（一次性）：
#   cd Model/LLaMA-UAV && CUDA_VISIBLE_DEVICES=<空闲卡> python tools/merge_b2_lora.py \
#       --base work_dirs/baseline_B2_nohist-merged \
#       --ckpt /data2/shared/xrf/TravelUAV/workdirs/B2_counting--TravelUAV_memory \
#       --out /data2/shared/xrf/TravelUAV/workdirs/B2_counting-merged
#   （--base 必须用训练时的实际底座 baseline_B2_nohist-merged，见 train_B2_counting.sh；验证报错可加 --skip_verify）

root_dir=/home/hhl/TravelUAV/TravelUAV
model_dir=$root_dir/Model/LLaMA-UAV

CUDA_VISIBLE_DEVICES=2 python -u $root_dir/src/vlnce_src/eval.py \
    --run_type eval \
    --name TravelLLM \
    --gpu_id 3 \
    --simulator_tool_port 30012 \
    --DDP_MASTER_PORT 80034 \
    --batchSize 2 \
    --no_help True \
    --avoidance_help False \
    --history_window 1 \
    --maxWaypoints 200 \
    --dataset_path /data6/shared/TravelUAV_memory \
    --eval_save_path /data2/shared/xrf/TravelUAV/eval_results/memory_counting/B2_counting_nohist \
    --model_path /data2/shared/xrf/TravelUAV/workdirs/B2_counting-merged \
    --vision_tower $model_dir/model_zoo/LAVIS/eva_vit_g.pth \
    --image_processor $model_dir/llamavid/processor/clip-patch14-224 \
    --traj_model_path $model_dir/work_dirs/traj_predictor_bs_128_drop_0.1_lr_5e-4 \
    --eval_json_path $root_dir/data_memory/memory_dataset/counting/valset.json \
    --map_spawn_area_json_path $root_dir/data_memory/meta/map_spawnarea_info.json \
    --object_name_json_path $root_dir/data_memory/meta/object_description.json \
    --groundingdino_config $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
    --groundingdino_model_path $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino_swint_ogc.pth

# 指标：bash scripts/memory_metric.sh /data2/shared/xrf/TravelUAV/eval_results/memory_counting/B2_counting_nohist counting
# 前置 server：cd airsim_plugin && python AirVLNSimulatorServerTool.py --port 30012 --root_path /data6/shared/TravelUAV_env
