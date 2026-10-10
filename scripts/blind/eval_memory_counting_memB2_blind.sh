#!/bin/bash
# memB2_counting_prog3（v3：v5 记忆配方 + waypoint 头记忆直连 + goal-vector
# 辅助损失，counting finetune）在 TravelUAV_memory counting 任务上的 eval。
# ⚠ eval 侧记忆接线已修（2026-10-08）：此前 travel_llm.py 读错字段致 slot_ids
# 从未传入，所有 memB2 eval 实际跑的无记忆分支；本结果为"记忆开"的第一个数字。
# ⚠ valset 已随数据重做更换（2026-10-08）：旧 ModularPark 19 ep（固定出生点退化，
# 数据已删）→ BrushifyUrban 57 ep。与旧 ModularPark valset 上的历史结果
# （B2_nohist_blind 等）不可直接对比，如需公平对比需在新 valset 上重跑基线。
# 必须与训练一致使用 history_window 50 和 --blind_position True
# （blind 系模型 eval 二者缺一不可，否则 train/eval 输入分布不一致）。
# avoidance_help=False：沿袭旧 ModularPark 实证（出生点植被触发 L3 冻结位移致全灭）；
# 新 BrushifyUrban 出生点已多样化，但保持关闭以与 B2_nohist_blind 脚本对齐，任务内公平。
# counting 的 Dino 判停自动关闭（同类多实例会误停，eval.py 按任务门控）；终止仍靠
# stationary-stop，与 prospective 版一致。
# 注意：done/progress/goal 头是通用读出，counting 的显式计数评估不依赖它——counting 的
# metric 是数地标访问次数，模型行为变化（在正确地标间巡访）才是头带来的间接收益。
# 模型：memB2_counting_prog3--TravelUAV_memory 根目录（完整模型，from_pretrained 直接加载）。
# 需先起 simulator server（见文件尾部注释），GPU/端口与在训/在评任务错开。

root_dir=/home/hhl/TravelUAV/TravelUAV
model_dir=$root_dir/Model/LLaMA-UAV

CUDA_VISIBLE_DEVICES=0 python -u $root_dir/src/vlnce_src/eval.py \
    --run_type eval \
    --name TravelLLM \
    --gpu_id 6 \
    --simulator_tool_port 30020 \
    --DDP_MASTER_PORT 80043 \
    --batchSize 2 \
    --no_help True \
    --avoidance_help False \
    --history_window 50 \
    --blind_position True \
    --maxWaypoints 300 \
    --dataset_path /data6/shared/TravelUAV_memory \
    --eval_save_path /data2/shared/xrf/TravelUAV/eval_results/memory_counting/memB2_counting_prog3 \
    --model_path /data2/shared/xrf/TravelUAV/workdirs/memB2_counting_prog3--on_v5--TravelUAV_memory \
    --vision_tower $model_dir/model_zoo/LAVIS/eva_vit_g.pth \
    --image_processor $model_dir/llamavid/processor/clip-patch14-224 \
    --traj_model_path $model_dir/work_dirs/traj_predictor_bs_128_drop_0.1_lr_5e-4 \
    --eval_json_path $root_dir/data_memory/memory_dataset/counting/valset.json \
    --map_spawn_area_json_path $root_dir/data_memory/meta/map_spawnarea_info.json \
    --object_name_json_path $root_dir/data_memory/meta/object_description.json \
    --groundingdino_config $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
    --groundingdino_model_path $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino_swint_ogc.pth

# 指标：bash scripts/memory_metric.sh /data2/shared/xrf/TravelUAV/eval_results/memory_counting/memB2_counting_prog3 counting
# 与非 blind 版（memB2_counting，里程捷径 0.947）对比即得"关闭捷径后记忆模块的真实贡献"
# 前置 server（端口与本脚本一致；与其他 eval 并行时各用各的端口）：
#   cd airsim_plugin && python AirVLNSimulatorServerTool.py --port 30020 --root_path /data6/shared/TravelUAV_env
