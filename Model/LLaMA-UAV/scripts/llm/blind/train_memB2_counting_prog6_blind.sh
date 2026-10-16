#!/bin/bash
# memB2_counting_prog6：监督通路拆分 + 门 BCE + GT-bank 教师强制——prog5 三重失败
# 的修复。prog5 定罪（2026-10-12，训练曲线 + /tmp/probe_prog5_eval.py 逐帧探针）：
# eval 全部 57 集 5 action 悬停出生点；① 门 σ(4)=0.982 饱和 → 乘积损失对门梯度
# σ'(4)≈0.018 ≈ 0 → 1392 步门 b 仅 4.000→3.984（从未被训练）；② tail 权重 1.0
# 恢复后 27% 行"scale→0"梯度全部砸 scale_wp（门接不住）→ 16 步 head_alive
# 0.32→0.17、waypoint_loss 爆到 3.0、scale 输出塌到精确 0（躺平复发且更彻底）；
# ③ count 头没学到（count_pred 恒≈4 常数、count_loss 恒 2.5 先验解）——输入特征
# 里没有数数信息（记忆通路还在萎缩 gate 0.05→0.024）。
# prog6 配方（底座回健康的 prog4，其余同 prog5）：
#   1) 监督通路拆分（模型内）：非尾巴行监督 RAW scale（头的"飞"监督与 prog4
#      健康区完全一致，停止梯度不经乘积打回头——躺平在数学上不可能）；尾巴行
#      监督 detach(raw)×gate（梯度只进 stop_gate/count_head，对头零暴露）；
#   2) --stop_gate_bce_weight 1.0：门直接 BCE（target=count<n 逐帧稠密、GT 标签
#      不依赖 count_pred、BCE-with-logits 非 σ 饱和）——门的学习通路不再依赖
#      乘积损失；与 count L1 共训；
#   3) --gt_bank_ratio_floor 0.3：训练期三成检索来自 GT landmark bank（退火），
#      count 头的训练输入里真有 landmark 帧——内容计数才学得动；
#   4) --tail_waypoint_weight 1.0：语义变为尾巴行门乘积项的行权重（头已不被
#      尾巴行触碰），保持全强度。
# ⚠ 盯 wandb 判据：waypoint_loss 应回 prog4 健康区 1.3~1.8 且 head_alive 稳定
# ≈0.3+（若再塌 = 拆分没生效，立即停）；count_loss 应 <1（teacher forcing 下再
# 学不动 = 记忆特征问题）；stopbce_loss 应下降；stop_gate 训练后期应离开 0.98
# 出现分化。eval 判读：末段 sub-frame 步长收窄（门关断）→ stationary-stop 合法
# 终止；若 count_loss 低但门不分 → 查 /tmp/probe_prog5_eval.py 式探针。
# save_steps 400：防最终保存遇磁盘满丢模型。

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.9

root_dir=/home/hhl/TravelUAV/TravelUAV/ # TravelUAV directory
model_dir=$root_dir/Model/LLaMA-UAV
deepspeed \
    --include localhost:0,1,2,3,5,7 \
    --master_port 29209 \
    $model_dir/llamavid/train/train_uav/train_uav_notice.py \
    --data_path $root_dir/data_memory/memory_dataset/counting/trainset.json \
    --dataset_path /data6/shared/TravelUAV_memory/ \
    --output_dir /data2/shared/xrf/TravelUAV/workdirs/memB2_counting_prog6--on_prog4--TravelUAV_memory \
    --deepspeed $model_dir/scripts/zero2_offload.json \
    --model_name_or_path /data2/shared/xrf/TravelUAV/workdirs/memB2_counting_prog4--on_v5--TravelUAV_memory \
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
    --waypoint_head_v2 True \
    --tail_waypoint_weight 1.0 \
    --use_count_head True \
    --count_loss_weight 1.0 \
    --stop_gate_bce_weight 1.0 \
    --use_progress_head True \
    --progress_loss_weight 0.5 \
    --done_loss_weight 1.0 \
    --use_goal_head True \
    --goal_loss_weight 0.5 \
    --memory_gate_init 0.05 \
    --gt_bank_ratio_floor 0.3 \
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
    --num_train_epochs 3 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 400 \
    --save_total_limit 2 \
    --learning_rate 5e-5 \
    --lr_multi "waypoints_fc:10.0\\waypoints_output:10.0\\head_norm:10.0\\count_head:10.0\\stop_gate_mlp:10.0\\memory_module:2.0\\memory_module.gate:10.0\\memory_module.align_scale:10.0\\memory_module.align_gate_scale:10.0\\memory_module.w_scale:10.0" \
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
    --lora_bias none
