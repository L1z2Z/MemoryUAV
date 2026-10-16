#!/bin/bash
# memB2_counting_prog7（结构化计数先验 cnt_sum=Σw + 门 BCE 单老师 + 监督通路
# 拆分）在 TravelUAV_memory counting 任务上的 eval。prog6 eval 未跑（训练 620 步
# 被判失败中断：count_loss 恒 2.8、门卡 0.21 无信息均衡、head_alive 0.09 但
# raw≈2.0 常数仍会飞）。prog7 给 count 头/门接上 Σw 结构计数特征后取数。
# 判读要点：末段应出现减速（门关断 → sub-frame 步长从 0.44m 收窄）→
# stationary-stop 合法终止；若悬停（5 action 终止）→ 头塌了（拆分未生效）；
# 若匀速飞过头 → 门/计数未学会（查 count_loss/stopbce 训练曲线；eval 后用
# /tmp/probe_prog5_eval.py 式逐帧探针查 _last_cnt_sum 与 w 尖峰是否真判别）。
# ⚠ prog3/prog4 的 eval 结果保留在同目录 memB2_counting_prog3/prog4 下（换
# model_path 时记得同步换 eval_save_path，已保存序列会按目录跳过、不会重跑）。
# ⚠ eval 侧记忆接线已修（2026-10-08）：此前 travel_llm.py 读错字段致 slot_ids
# 从未传入，所有 memB2 eval 实际跑的无记忆分支；prog3+ 均为"记忆开"。
# ⚠ valset 已随数据重做更换（2026-10-08）：旧 ModularPark 19 ep（固定出生点退化，
# 数据已删）→ BrushifyUrban 57 ep。与旧 ModularPark valset 上的历史结果
# （B2_nohist_blind 等）不可直接对比，如需公平对比需在新 valset 上重跑基线。
# 必须与训练一致使用 history_window 50 和 --blind_position True
# （blind 系模型 eval 二者缺一不可，否则 train/eval 输入分布不一致）。
# avoidance_help=False：沿袭旧 ModularPark 实证（出生点植被触发 L3 冻结位移致全灭）；
# 新 BrushifyUrban 出生点已多样化，但保持关闭以与 B2_nohist_blind 脚本对齐，任务内公平。
# counting 的 Dino 判停自动关闭（同类多实例会误停，eval.py 按任务门控）；终止仍靠
# stationary-stop，与 prospective 版一致。
# 模型：memB2_counting_prog7--TravelUAV_memory 根目录（完整模型，from_pretrained
# 直接加载；config 落盘 use_count_head=True → eval 自动建 count 头（2D+1）与
# 3 输入门并从 wrapper 注入的 n 接线，counting_meta.json 缺失则不接门走旧路径）。
# 需先起 simulator server（见文件尾部注释），GPU/端口与在训/在评任务错开。

root_dir=/home/hhl/TravelUAV/TravelUAV
model_dir=$root_dir/Model/LLaMA-UAV

CUDA_VISIBLE_DEVICES=6 python -u $root_dir/src/vlnce_src/eval.py \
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
    --eval_save_path /data2/shared/xrf/TravelUAV/eval_results/memory_counting/memB2_counting_prog7 \
    --model_path /data2/shared/xrf/TravelUAV/workdirs/memB2_counting_prog7--on_prog4--TravelUAV_memory \
    --vision_tower $model_dir/model_zoo/LAVIS/eva_vit_g.pth \
    --image_processor $model_dir/llamavid/processor/clip-patch14-224 \
    --traj_model_path $model_dir/work_dirs/traj_predictor_bs_128_drop_0.1_lr_5e-4 \
    --eval_json_path $root_dir/data_memory/memory_dataset/counting/valset.json \
    --map_spawn_area_json_path $root_dir/data_memory/meta/map_spawnarea_info.json \
    --object_name_json_path $root_dir/data_memory/meta/object_description.json \
    --groundingdino_config $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
    --groundingdino_model_path $root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino_swint_ogc.pth

# 指标：bash scripts/memory_metric.sh /data2/shared/xrf/TravelUAV/eval_results/memory_counting/memB2_counting_prog7 counting
# 与非 blind 版（memB2_counting，里程捷径 0.947）对比即得"关闭捷径后记忆模块的真实贡献"
# 前置 server（端口与本脚本一致；与其他 eval 并行时各用各的端口）：
#   cd airsim_plugin && python AirVLNSimulatorServerTool.py --port 30020 --root_path /data6/shared/TravelUAV_env
