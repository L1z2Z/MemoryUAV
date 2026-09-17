#!/bin/bash
# change the root_dir and dataset_path to your own path

# memB2_v4：baseline_B2-merged 底座（hist 训练）+ history_window 50（history 模块启用、
# 不训练——backbone 冻结即覆盖）+ v3 记忆配方原封不动（逐帧音量 w / align 证据 λ /
# pw=1 BCE / gate 暖启 0.05 / GT 库退火到 0）。
# 与 v3（nohist）唯一差异 = history，保证 v3/v4 与 B2_nohist/B2 构成干净的 2×2 消融。

# 512 核机器上不限制 OMP 会导致每 rank 540 线程的池同步开销吞掉 CPU（GPU<10%、主进程 300%CPU 的元凶）
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

# 只开主动缓存回收（不设 max_split_size_mb：小块化才是之前的灾难源）。
# 显存近满时提前释放空闲缓存块，避免"reserved 有富余却 OOM"。
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.9

root_dir=/home/hhl/TravelUAV/TravelUAV/ # TravelUAV directory
model_dir=$root_dir/Model/LLaMA-UAV
deepspeed \
    --include localhost:0,1,2,3,4,5,6,7 \
    --master_port 29107 \
    $model_dir/llamavid/train/train_uav/train_uav_notice.py \
    --data_path $root_dir/data_memory/memory_dataset/sequence+pea/trainset.json \
    --dataset_path /data6/shared/TravelUAV_memory/ \
    --output_dir /data2/shared/xrf/TravelUAV/workdirs/memory_key_frame--on_B2_hist_v4--TravelUAV_memory \
    --deepspeed $model_dir/scripts/zero2_offload.json \
    --model_name_or_path /home/hhl/TravelUAV/TravelUAV/Model/LLaMA-UAV/work_dirs/baseline_B2-merged \
    --version imgsp_uav \
    --freeze_backbone True \
    --is_multimodal True \
    --vision_tower $model_dir/model_zoo/LAVIS/eva_vit_g.pth \
    --image_processor $model_dir/llamavid/processor/clip-patch14-224 \
    --mm_projector_type mlp2x_gelu \
    --tune_mm_mlp_adapter False \
    --tune_waypoint_predictor True \
    --tune_memory_module True \
    --memory_type "hidden_states" \
    --memory_mode "key_frame" \
    --episode_tail_steps 25 \
    --history_window 50 \
    --mp_loss_boost 10.0 \
    --memory_gate_init 0.05 \
    --gt_bank_ratio_floor 0.0 \
    --gate_loss_weight 0.5 \
    --align_loss_weight 0.5 \
    --unit_embed_cache_path /data2/shared/xrf/TravelUAV/workdirs/unit_embed_cache_B2.pt \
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
    --learning_rate 5e-5 \
    --lr_multi "memory_module:2.0\\memory_module.gate:20.0\\memory_module.align_scale:20.0\\memory_module.align_gate_scale:20.0\\memory_module.w_scale:20.0" \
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
    --lora_enable False \
    --lora_r 64 \
    --lora_alpha 16 \
    --lora_dropout 0.05 \
    --lora_bias none \
