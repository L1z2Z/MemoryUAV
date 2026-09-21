#!/bin/bash
# B2_blind（hist）：baseline_blind-merged 底座上 seq+pea 混合训练的"有历史无记忆"基线
# （对应非 blind 的 train_uav_memory_baseline_B2.sh，配方原封不动 + --blind_position
# True）。history_window 50（默认）：盲化后 historys 是"最近 50 帧相对窗口首帧"的局部
# 轨迹形状（~100m 短程里程），无起点系累积信息——长 episode 的全局进度必须靠记忆。
# 本模型是 memB2_blind（v4 配方）的底座，对应非 blind 世界里 v4 基于 baseline_B2-merged
# 的血缘；不做 2×2 消融时也可只训 nohist 版（见 train_baseline_B2_nohist_blind.sh）。
# ⚠ 前置：train_baseline_blind.sh 已训练并 merge 出 work_dirs/baseline_blind-merged。
# ⚠ 训练完成后合并（一次性）：
#   cd Model/LLaMA-UAV && CUDA_VISIBLE_DEVICES=<空闲卡> python tools/merge_b2_lora.py \
#       --base work_dirs/baseline_blind-merged \
#       --ckpt /data2/shared/xrf/TravelUAV/workdirs/baseline_B2_blind_lora64_llm_head--TravelUAV_memory \
#       --out work_dirs/baseline_B2_blind-merged

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.9

root_dir=/home/hhl/TravelUAV/TravelUAV # TravelUAV directory
model_dir=$root_dir/Model/LLaMA-UAV
deepspeed \
    --include localhost:0,2,4,5,6,7 \
    --master_port 29203 \
    $model_dir/llamavid/train/train_uav/train_uav_notice.py \
    --data_path $root_dir/data_memory/memory_dataset/sequence+pea/trainset.json \
    --dataset_path /data6/shared/TravelUAV_memory/ \
    --output_dir /data2/shared/xrf/TravelUAV/workdirs/baseline_B2_blind_lora64_llm_head--TravelUAV_memory \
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
