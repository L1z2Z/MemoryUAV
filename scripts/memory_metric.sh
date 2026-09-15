#!/bin/bash
# TravelUAV_memory 记忆指标（RMPR/CE/BRD/SRR/nDTW），独立于旧 metric.sh（NE/SR/OSR/SPL 两者并行使用）
# 用法: bash scripts/memory_metric.sh <eval结果目录> <task>
#   task ∈ {sequence, counting, position_env_action, prospective}

python -u utils/memory_metric.py --eval_dir "$1" --task "$2"
