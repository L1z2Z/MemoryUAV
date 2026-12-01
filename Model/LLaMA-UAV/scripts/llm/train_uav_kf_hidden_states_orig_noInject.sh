#!/bin/bash
# key_frame + hidden_states 记忆模块在原始 TravelUAV 数据上的 noInject 重训
# （修复方案 B，2026-10-16）。
#
# 背景：kf_orig（前作 train_uav_kf_hidden_states_orig.sh 产物）L3 崩溃 0.6% SR
# （baseline 6.31）。定罪：wp_mem_proj 直接注入 + 融合门在冻结 trunk/头 下成为
# 降 waypoint loss 的唯一通路 → wp_proj_mag 0→1.29；训练 bank=专家轨迹帧、
# eval bank=自身游荡轨迹（OOD）→ 注入污染冻结头输入，闭环正反馈放大。
# 160 ep 失败形态全部"自信乱飞不悬停"（净位移中位 218m，stuck-kill）。
#
# 本脚本 = B1(noInject)（2026-10-21 基座定案修订）：底座 lora32-merged =
# 论文官方权重 lora32（HF wangxiangyu0814/llama-uav-7b）的 merge 产物。
# 基锚（E2 实测，scripts/eval_orig_base_lora32_L3.sh）：lora32 本体在论文 L3
# 口径（always_help False + use_gt False，非 no_help）full SR≈2.83（291ep 部分值，
# 论文 6.31 的差额属环境/口径残差）。B1 成功判据 = 论文 L3 口径 SR ≥ 2.83
# （底座同口径实测值），冲刺 6.31。
# ⚠ 前提修正（2026-10-21）：kf_orig 0.6% 是在自造 no_help 口径下测的——该口径
# 下一切模型 ≈0（lora32 官方权重同口径也崩），"wp_mem_proj 定罪"的证据基础已弱化。
# 冻结 wp 保留为保守选择（与 prog7 一致、无监督直连风险为零）；对照实验
# kf_orig 论文口径 L3 eval 排队中，若其 ≥2.83 则注入无害、B2 兜底可永久关闭。
# 与 prog7 保持同一个记忆模块，只做两类修改——
#   A. 数据必然（原始 TravelUAV 无 instruction_units/is_mp/counting_meta）：
#      scorer 恒不被调用 w≡1、align β 项不计算、gate BCE/InfoNCE/gt_bank/
#      count/stop 天然闲置（kf_orig 原脚本已如此，本脚本不动这部分）；
#   B. 唯一人为差异：wp_mem_proj 冻结于零（定罪主凶——其唯一老师是冻结头下
#      的 waypoint L1，kf_orig 实测 0→1.29）。
# prog7 ↔ B1 一致性对照：
#   记忆模块结构（bank/memory_attn/融合/读出）= 同一代码同一结构 ✓
#   gate = 0.05 暖启 · lr×10 · 训练（waypoint+progress 双老师）✓ 与 prog7 全同
#   scorer/align/BCE/InfoNCE/gt_bank/count/stop = 数据必然闲置
#   wp_mem_proj = 冻结于零（prog7 训练）← 唯一人为差异
#   底座/头 = lora32-merged 头冻结（kf 系配方，vs prog4 继承链头×10 可训）
# 与 kf_orig 原脚本 diff：
#   1) --freeze_injection_parts "wp_mem_proj"（requires_grad 硬冻结，对任何
#      分组/lr 机制免疫——lr_multi 0.0 组冻结在 DS zero2 真实流程实测失效）；
#   2) lr_multi 新增 \\wp_mem_proj:0.0（冗余保险，requires_grad 已排除无副作用）；
#   3) output_dir / master_port。memory_gate_init 0.05 与 gate×10 与原脚本同。
# 冒烟判据（25 步单卡）：wp_proj_mag≡0.0（25/25）、gate 从 0.05 起有梯度缓慢
# 变化（|gate|<0.3 健康）、waypoint_loss 正常参与（警惕塌缩<0.02）、
# progress/goal 损失正常、live lr=initial 逐位对齐。
# B2 全冻兜底（仅当 B1 eval < baseline 时启用）：
#   --memory_gate_init 0.0 --freeze_injection_parts "gate,wp_mem_proj"
# eval：scripts/eval_orig_kf_noInj_L3.sh / _L1.sh（Dino 判停 + stationary 关，
# 与 baseline 口径对齐）。

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.9

root_dir=/home/hhl/TravelUAV/TravelUAV/ # TravelUAV directory
model_dir=$root_dir/Model/LLaMA-UAV
# GPU 选择（2026-10-21）：0 被 E2-L3 eval 占（~20G），5 被 sim server 的 Carla
# 渲染占 4.3G（余 ~17G < 训练需求 19-21G）→ 用 1,2,3,4,6,7（各余 ~21G；
# GPU 3 上的 CarlaUE4 仅 6M 图形桩）。若后续 sim 需 gpu_id 7 渲染再协调。
deepspeed \
    --include localhost:0,1,2,3,4,5,6,7 \
    --master_port 29302 \
    $model_dir/llamavid/train/train_uav/train_uav_notice.py \
    --data_path $root_dir/data/uav_dataset/trainset.json \
    --dataset_path /data6/shared/TravelUAV/ \
    --output_dir /data4/shared/xrf/TravelUAV/workdirs/key_frame_hidden_states--noInj--TravelUAV--memory_module \
    --deepspeed $model_dir/scripts/zero2.json \
    --model_name_or_path $model_dir/work_dirs/llama-uav-lora32-merged \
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
    --memory_gate_init 0.05 \
    --freeze_injection_parts "wp_mem_proj" \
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
    --num_train_epochs 2 \
    --per_device_train_batch_size 8 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 2 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 1600 \
    --save_total_limit 2 \
    --learning_rate 5e-5 \
    --lr_multi "progress_head:10.0\\goal_head:10.0\\memory_module:2.0\\memory_module.gate:10.0\\wp_mem_proj:0.0" \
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
