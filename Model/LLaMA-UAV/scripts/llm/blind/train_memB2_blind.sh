#!/bin/bash
# memB2_blind（v4 配方 blind 版）：baseline_B2_nohist_blind-merged 底座（seq+pea LoRA
# 适配后的 blind 底座，与基线臂共享同一前两级——两臂唯一分叉 = 记忆模块+history 窗口，
# 消融归因干净）+ history_window 50 + v3/v4 记忆配方原封不动（逐帧音量 w / align 证据 λ /
# pw=1 BCE / gate 暖启 0.05 / GT 库退火到 0），唯一差异 = --blind_position True。
# v4 冻结 LLM（lora off + freeze_backbone），nohist 底座的 LoRA 合并权重即冻结后的 LLM。
# w1 底座→w50 记忆训练无窗口跳变问题：historys 只进 waypoint head（v4 里本就重训），
# LLM 的 prompt 侧输入两种窗口下完全一致。与非 blind v4（基于 seq+pea 适配的
# baseline_B2-merged）血缘结构对齐。
# 遗留不对称（沿袭非 blind 家族设计，方向对基线有利=保守）：任务 finetune 阶段 B2 继续
# LoRA 适配 LLM 而 memB2 全程冻结 LLM。
# ⚠ 前置 1：train_baseline_B2_nohist_blind.sh 已训练并 merge 出
#   work_dirs/baseline_B2_nohist_blind-merged。
# ⚠ 前置 2：换底座必须重算 unit 嵌入缓存（一次性，LLM 冻结、嵌入只取决于底座权重）：
#   cd Model/LLaMA-UAV && CUDA_VISIBLE_DEVICES=<空闲卡> python tools/precompute_unit_embeddings.py \
#       --model_path work_dirs/baseline_B2_nohist_blind-merged \
#       --dataset_root /data6/shared/TravelUAV_memory/ \
#       --output /data2/shared/xrf/TravelUAV/workdirs/unit_embed_cache_blind_alltasks.pt \
#       --gpu 0
#   （工具会扫描 dataset_root 下全部任务的 instruction_units.json，含 counting/prospective，
#    是 B2 缓存的超集——后续 memB2_counting_blind / memB2_prospective_blind 复用同一份）

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.9

root_dir=/home/hhl/TravelUAV/TravelUAV/ # TravelUAV directory
model_dir=$root_dir/Model/LLaMA-UAV
deepspeed \
    --include localhost:0,1,2,3,4,5,6,7 \
    --master_port 29204 \
    $model_dir/llamavid/train/train_uav/train_uav_notice.py \
    --data_path $root_dir/data_memory/memory_dataset/sequence+pea/trainset.json \
    --dataset_path /data6/shared/TravelUAV_memory/ \
    --output_dir /data2/shared/xrf/TravelUAV/workdirs/memory_key_frame--on_B2_blind_v4--TravelUAV_memory \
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
    --tune_memory_module True \
    --memory_type "hidden_states" \
    --memory_mode "key_frame" \
    --episode_tail_steps 25 \
    --history_window 50 \
    --blind_position True \
    --mp_loss_boost 10.0 \
    --memory_gate_init 0.05 \
    --gt_bank_ratio_floor 0.0 \
    --gate_loss_weight 0.5 \
    --align_loss_weight 0.5 \
    --unit_embed_cache_path /data2/shared/xrf/TravelUAV/workdirs/unit_embed_cache_blind_alltasks.pt \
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
