#!/bin/bash
# kf v2：从 kf_orig 续训 1 epoch，强化 wp_mem_proj 直连通路（2026-10-21）。
#
# 依据（197 集共同前缀配对，论文 L3 口径）：
#   kf_orig SR 5.08% = 抵达 7.11% × 转化 71%；base 2.54% = 6.09% × 42%；
#   noInj（wp 冻零）2.54% = 7.61% × 33%。三者抵达率相当，SR 差异全在"抵达后
#   停下"——wp_mem_proj 直连是转化通路主角（noInj 冻 wp 后 gate 被优化器
#   0.05→0.0145 压死、退化为 base，反向证明直连是记忆影响行为的主通道）。
#   "wp 有害"旧定罪推翻（其证据是 no_help 口径废数字），B2 全冻兜底永久关闭。
# 与 kf_orig（train_uav_kf_hidden_states_orig.sh）/ B1（noInj 脚本）diff：
#   1) 底座 = kf_orig 产物（续训；全格式含 memory_type，直接可载）；
#   2) wp_mem_proj 恢复可训（B1 的 --freeze_injection_parts 移除）；
#   3) lr_multi 与 kf_orig 完全相同（wp_mem_proj 留默认组 1×=5e-5）——
#      ⚠ wp_mem_proj:10.0 已被 25 步冒烟否决（2026-10-22）：Adam 归一化更新
#      使每元素首步即走 ±lr，训练值量级仅 3.5e-4，lr 5e-4 = 每步 1.5× 量级
#      随机扰动 → 3 步 ||ΔW||≈3.5 > 训练范数 1.945 → 权重随机化 → wp 输出
#      爆 4-10、wp_loss 2-27（kf_orig 全程 max 0.804）。杠杆=续训而非快 lr；
#   4) --memory_gate_init -1（新增哨兵：保持 ckpt 加载的 gate=0.097，不重置——
#      默认行为会无条件重置回 0.05 清掉 kf_orig 的学习成果）；
#   5) 1 epoch（kf_orig 已 2 epoch，新 schedule 短 warmup）+ output/port。
# 预期效果：通道沿 kf_orig 均衡继续精修（gate 续长、wp 输出稳在 ~0.85-1.3
#   健康区）→ 抵达 7.1%→7.5-8.5%（主攻）→ SR 5.1→5.7-6.5（目标 ≥6.31；
#   转化受感知上限约束，见 /tmp/probe_oracle_conversion.py 结论）。
# 冒烟判据（25 步单卡）：wp_proj_mag ≤1.9（kf_orig 全程 max）且 wp_loss ≤0.8
#   （证明权重未被 lr 扰动破坏）；gate 从 ~0.097 起步（-1 哨兵生效）；
#   wp00 漂移 ≤1e-4（5e-5 lr 下 Adam 归一化步幅=15% 权重量级，安全）。
# 训练监控闸：waypoint_loss>0.5 或 wp_proj_mag>3（注入放大失控）→ 停。
# eval：scripts/eval_orig_kf_v2_L3.sh（论文 L3 口径，目标 full SR ≥6.31）。

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.9

root_dir=/home/hhl/TravelUAV/TravelUAV/ # TravelUAV directory
model_dir=$root_dir/Model/LLaMA-UAV
# GPU 1,2,3,4,6,7（0 留给 eval、5 被 sim Carla 渲染占 4.3G 余量不足）。
deepspeed \
    --include localhost:1,2,3,4,6,7 \
    --master_port 29303 \
    $model_dir/llamavid/train/train_uav/train_uav_notice.py \
    --data_path $root_dir/data/uav_dataset/trainset.json \
    --dataset_path /data6/shared/TravelUAV/ \
    --output_dir /data4/shared/xrf/TravelUAV/workdirs/key_frame_hidden_states--v2--TravelUAV--memory_module \
    --deepspeed $model_dir/scripts/zero2.json \
    --model_name_or_path /data4/shared/xrf/TravelUAV/workdirs/key_frame_hidden_states--TravelUAV--memory_module \
    --version imgsp_uav \
    --freeze_backbone True \
    --is_multimodal True \
    --vision_tower $model_dir/model_zoo/LAVIS/eva_vit_g.pth \
    --image_processor $model_dir/llamavid/processor/clip-patch14-224 \
    --mm_projector_type mlp2x_gelu \
    --tune_mm_mlp_adapter False \
    --tune_waypoint_predictor False \
    --tune_memory_module True \
    --memory_type "hidden_states" \
    --memory_mode "key_frame" \
    --memory_gate_init -1 \
    --history_window 50 \
    --blind_position False \
    --use_progress_head True \
    --progress_loss_weight 0.5 \
    --done_loss_weight 1.0 \
    --use_goal_head True \
    --goal_loss_weight 0.5 \
    --use_count_head False \
    --gate_loss_weight 0.5 \
    --align_loss_weight 0.5 \
    --gt_bank_ratio_floor 0.0 \
    --episode_tail_steps 0 \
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
    --num_train_epochs 1 \
    --per_device_train_batch_size 8 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 2 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 1600 \
    --save_total_limit 2 \
    --learning_rate 5e-5 \
    --lr_multi "progress_head:10.0\\goal_head:10.0\\memory_module:2.0\\memory_module.gate:10.0" \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --report_to wandb \
    --lora_enable False \
    --lora_r 64 \
    --lora_alpha 16 \
    --lora_dropout 0.05 \
    --lora_bias none
