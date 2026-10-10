#!/bin/bash
# B2_counting_blind：在 seq+pea 预训练的 B2_nohist_blind 上以同款 LoRA 配方继续训练
# counting 任务（blind 家族对照组，对应 train_B2_counting.sh + --blind_position True）。
# 数据规模小（175 ep / 11595 帧 ≈ 90 步/epoch@8卡），num_train_epochs 16 使总步数
# (~1.5k) 与家族其他运行同量级。
# ⚠ 前置：train_baseline_B2_nohist_blind.sh 已训练并 merge 出
#   work_dirs/baseline_B2_nohist_blind-merged。
# ⚠ 训练完成后合并（一次性）：
#   cd Model/LLaMA-UAV && CUDA_VISIBLE_DEVICES=<空闲卡> python tools/merge_b2_lora.py \
#       --base work_dirs/baseline_B2_nohist_blind-merged \
#       --ckpt /data2/shared/xrf/TravelUAV/workdirs/B2_counting_blind--TravelUAV_memory \
#       --out /data2/shared/xrf/TravelUAV/workdirs/B2_counting_blind-merged

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.9

root_dir=/home/hhl/TravelUAV/TravelUAV # TravelUAV directory
model_dir=$root_dir/Model/LLaMA-UAV
deepspeed \
    --include localhost:0,1,2,3,4,5,6,7 \
    --master_port 29205 \
    $model_dir/llamavid/train/train_uav/train_uav_notice.py \
    --data_path $root_dir/data_memory/memory_dataset/counting/trainset.json \
    --dataset_path /data6/shared/TravelUAV_memory/ \
    --output_dir /data2/shared/xrf/TravelUAV/workdirs/B2_counting_blind--TravelUAV_memory \
    --deepspeed $model_dir/scripts/zero2_offload.json \
    --model_name_or_path $model_dir/work_dirs/baseline_B2_nohist_blind-merged \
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
    --episode_tail_steps 25 \
    --history_window 1 \
    --blind_position True \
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
    --num_train_epochs 16 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 800 \
    --save_total_limit 1 \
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
