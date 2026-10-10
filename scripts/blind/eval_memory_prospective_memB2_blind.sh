#!/bin/bash
# memB2_prospective_prog3（v3：baseline_blind → B2w50 → v5(seq+pea) → prospective
# finetune + waypoint 头记忆直连 + goal-vector 辅助损失）在 TravelUAV_memory
# prospective 任务上的 eval。
# ⚠ eval 侧记忆接线已修（2026-10-08）：travel_llm.py 原来读 model_args.
# model_name_or_path（eval 侧不存在 → AttributeError 被吞）→ slot_ids 从未传入
# → 此前所有 memB2 eval（SR=0/NT=86.5% 等）实际都是无记忆分支跑的。修复后
# 记忆真正参与 eval，本结果是"记忆开"的第一个数字，与旧数字不可直接比较。
# 终止路径：predict_done 不接线（Dino 对 prospective 按任务门控关闭）；
# stationary-stop（25 子帧 <2m）→ dones=True → legal_stop 同窗口判定。
# 若训练最终保存因磁盘满失败：改用输出目录下最后一个 checkpoint-*（save_steps
# 400，~1.3k 步 → ckpt-1200 基本等价于最终模型）。
# 必须与训练一致使用 history_window 50 和 --blind_position True。
# avoidance_help=False：prospective 出生高度中位仅 2.1m，down<4m/前方植被<8m 极易
# 触发 L3"冻结水平位移+下潜"，counting 已实证该模式出生即全灭。任务内公平。
# 任务终点 = trajectory.json 末点（merged_data 即由它生成，返航段不在 GT 内）。

root_dir=/home/hhl/TravelUAV/TravelUAV
model_dir=$root_dir/Model/LLaMA-UAV

# GPU 分配（与 counting 训练并行）：训练占 0,1,2,3,5,7 → 模型用 4（CUDA_VISIBLE_
# DEVICES），sim 渲染用 6（--gpu_id）。若训练未跑可改回任意空闲卡。
CUDA_VISIBLE_DEVICES=4 python -u $root_dir/src/vlnce_src/eval.py \
    --run_type eval \
    --name TravelLLM \
    --gpu_id 6 \
    --simulator_tool_port 30023 \
    --DDP_MASTER_PORT 80045 \
    --batchSize 2 \
    --no_help True \
    --avoidance_help False \
    --history_window 50 \
    --blind_position True \
    --maxWaypoints 650 \
    --dataset_path /data6/shared/TravelUAV_memory \
    --eval_save_path /data2/shared/xrf/TravelUAV/eval_results/memory_prospective/memB2_prospective_prog3_v5 \
    --model_path /data2/shared/xrf/TravelUAV/workdirs/memB2_prospective_prog3--on_v5--TravelUAV_memory \
    --vision_tower $model_dir/model_zoo/LAVIS/eva_vit_g.pth \
    --image_processor $model_dir/llamavid/processor/clip-patch14-224 \
    --traj_model_path $model_dir/work_dirs/traj_predictor_bs_128_drop_0.1_lr_5e-4 \
    --eval_json_path $root_dir/data_memory/memory_dataset/prospective/valset.json \
    --map_spawn_area_json_path $root_dir/data_memory/meta/map_spawnarea_info.json \
    --object_name_json_path $root_dir/data_memory/meta/object_description.json \
    --groundingdino_config $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
    --groundingdino_model_path $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino_swint_ogc.pth

# 指标：bash scripts/memory_metric.sh /data2/shared/xrf/TravelUAV/eval_results/memory_prospective/memB2_prospective_prog3_v5 prospective
# 前置 server：cd airsim_plugin && python AirVLNSimulatorServerTool.py --port 30023 --root_path /data6/shared/TravelUAV_env
