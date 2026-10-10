#!/bin/bash
# memB2_blind（v5 = v4 配方 + w50 底座对齐）：baseline_B2_blind-merged 底座（w50 的
# B2_blind，与基线臂同底座同窗口——两臂唯一分叉 = 记忆模块，消融归因干净）+
# v3/v4 记忆配方原封不动（逐帧音量 w / align 证据 λ / pw=1 BCE / gate 暖启 0.05 /
# GT 库退火到 0 / blind_position True）。
# 相对 v4（w1 底座直跳 w50，head warm-start 错配、首层 ReLU 全死 → gate/检索梯度断流）
# 的变化：① 底座换成 w50 训练版；② gate/β/γ/λ 标量 lr 倍率 20×→10×（Adam 下标量
# 参数对 lr 敏感）；③ 训练日志新增 head_alive（ReLU 存活率）/ mem_mag / w_mean 仪表，
# head 再死会第一步现形；④ 合成尾巴帧不入库、不进 BCE/对齐监督。
# v4 冻结 LLM（lora off + freeze_backbone），B2 底座的 LoRA 合并权重即冻结后的 LLM。
# 遗留不对称（沿袭家族设计，方向对基线有利=保守）：任务 finetune 阶段 B2 继续 LoRA
# 适配 LLM 而 memB2 全程冻结 LLM。
# ⚠ 前置 1：train_baseline_B2_blind.sh 已训练并 merge 出 work_dirs/baseline_B2_blind-merged。
# ⚠ 前置 2：换底座必须重算 unit 嵌入缓存（一次性，LLM 冻结、嵌入只取决于底座权重）：
#   cd Model/LLaMA-UAV && CUDA_VISIBLE_DEVICES=<空闲卡> python tools/precompute_unit_embeddings.py \
#       --model_path work_dirs/baseline_B2_blind-merged \
#       --dataset_root /data6/shared/TravelUAV_memory/ \
#       --output /data2/shared/xrf/TravelUAV/workdirs/unit_embed_cache_B2w50_blind_alltasks.pt \
#       --gpu 0
#   （扫描 dataset_root 下全部任务的 instruction_units.json，含 counting/prospective，
#    后续 memB2_counting_blind / memB2_prospective_blind 复用同一份）

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.9

root_dir=/home/hhl/TravelUAV/TravelUAV/ # TravelUAV directory
model_dir=$root_dir/Model/LLaMA-UAV
deepspeed \
    --include localhost:0,1,2,4,6,7 \
    --master_port 29204 \
    $model_dir/llamavid/train/train_uav/train_uav_notice.py \
    --data_path $root_dir/data_memory/memory_dataset/sequence+pea/trainset.json \
    --dataset_path /data6/shared/TravelUAV_memory/ \
    --output_dir /data2/shared/xrf/TravelUAV/workdirs/memory_key_frame--on_B2w50_blind_v5--TravelUAV_memory \
    --deepspeed $model_dir/scripts/zero2_offload.json \
    --model_name_or_path $model_dir/work_dirs/baseline_B2_blind-merged \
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
    --unit_embed_cache_path /data2/shared/xrf/TravelUAV/workdirs/unit_embed_cache_B2w50_blind_alltasks.pt \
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
    --save_total_limit 1 \
    --learning_rate 5e-5 \
    --lr_multi "memory_module:2.0\\memory_module.gate:10.0\\memory_module.align_scale:10.0\\memory_module.align_gate_scale:10.0\\memory_module.w_scale:10.0" \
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
