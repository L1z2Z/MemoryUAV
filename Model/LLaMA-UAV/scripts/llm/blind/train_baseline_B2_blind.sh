#!/bin/bash
# B2_blind（history=50）：baseline_blind-merged 底座上 seq+pea 混合训练的"有历史无记忆"
# 基线。与 train_baseline_B2_nohist_blind.sh（w1）唯一差异 = --history_window 50。
#
# 为什么需要这一版：memB2_blind 训练用 w50，此前底座却是 w1 的 B2_nohist_blind——
# head（waypoints_fc）在 w50 特征分布上 warm-start 错配，首层 ReLU 全死会把 gate/
# 检索参数的主损失梯度整体切断。先训 w50 的 B2，memB2 再在其上训练，两臂唯一分叉
# 才真正只剩记忆模块（且与父代 baseline_blind 的 w50 窗口一致，血缘更干净）。
# ⚠ 前置：train_baseline_blind.sh 已训练并 merge 出 work_dirs/baseline_blind-merged。
# ⚠ 训练完成后合并（一次性）：
#   cd Model/LLaMA-UAV && CUDA_VISIBLE_DEVICES=<空闲卡> python tools/merge_b2_lora.py \
#       --base work_dirs/baseline_blind-merged \
#       --ckpt /data2/shared/xrf/TravelUAV/workdirs/baseline_B2_blind_lora64--TravelUAV_memory \
#       --out work_dirs/baseline_B2_blind-merged
#   （随后必须为新底座重算 unit 嵌入缓存，见 train_memB2_blind.sh 头部前置 2）

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.9

root_dir=/home/hhl/TravelUAV/TravelUAV # TravelUAV directory
model_dir=$root_dir/Model/LLaMA-UAV
deepspeed \
    --include localhost:0,1,2,3,4,5,6,7 \
    --master_port 29202 \
    $model_dir/llamavid/train/train_uav/train_uav_notice.py \
    --data_path $root_dir/data_memory/memory_dataset/sequence+pea/trainset.json \
    --dataset_path /data6/shared/TravelUAV_memory/ \
    --output_dir /data2/shared/xrf/TravelUAV/workdirs/baseline_B2_blind_lora64--TravelUAV_memory \
    --deepspeed $model_dir/scripts/zero2_offload.json \
    --model_name_or_path $model_dir/work_dirs/baseline_blind-merged \
    --version imgsp_uav \
    --freeze_backbone True \
    --is_multimodal True \
    --vision_tower $model_dir/model_zoo/LAVIS/eva_vit_g.pth \
    --image_processor $model_dir/llamavid/processor/clip-patch14-224 \
    --mm_projector_type mlp2x_gelu \
    --tune_mm_mlp_adapter False \
    --tune_waypoint_predictor True \
    --tune_memory_module False \
    --memory_type "waypoint_feat" \
    --memory_mode "none" \
    --history_window 50 \
    --blind_position True \
    --mp_loss_boost 10.0 \
    --episode_tail_steps 25 \
    --group_by_episode True \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --video_fps 1 \
    --bert_type "qformer_pretrain_freeze" \
    --num_query 32 \
    --pretrain_qformer $model_dir/model_zoo/LAVIS/instruct_blip_vicuna7b_trimmed.pth \
    --compress_type "mean" \
    --bf16 True \
    --num_train_epochs 2 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 800 \
    --save_total_limit 2 \
    --learning_rate 5e-4 \
    --lr_multi "memory_module:2.0" \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 8 \
    --lazy_preprocess True \
    --report_to wandb \
    --lora_enable True \
    --lora_r 64 \
    --lora_alpha 16 \
    --lora_dropout 0.05 \
    --lora_bias none \
