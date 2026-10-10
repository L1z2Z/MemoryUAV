#!/bin/bash
# memB2_prospective_prog3（v3）：prog v2（prog2，检索直连读出头）1.1k 步实测 done/
# progress 仍停在平凡解（done 中位 0.379 vs 全负先验 0.327、progress 0.263 vs 0.25）
# ——检索直连必要但不充分：这两个目标要求的信息（episode 相位/里程、终点相对位
# 置）在 q 与检索加权平均里都无可解码形态；且真正决定飞行的 waypoint 头仍只通过
# gate·w≈0.4% 看记忆（读出仪表修好了，驾驶员仍记忆盲），eval 瓶颈 NT=86.5% 是
# 返航导航而非停止。v3 三件事：
#   1) waypoint 头直连检索：wp_head_in = fused_wp + zero_init_proj(retrieved)
#      ——零初始化严格恒等起步（v5 warm-start 保留），梯度按需打开，waypoint 头
#      从此直接消费记忆（wp_proj_mag 从 0 上升=被打开的判据）；
#   2) goal-vector 辅助损失（新主监督）：goal_head(retrieved-only) 回归"当前帧→
#      episode 终点"位移（方向 cosine+距离 L1，与 waypoint GT 同一目标对齐系，
#      trajectory 免标注逐帧构造）。稠密、无歧义、且原理上当前观测不可解
#      （blind_position+50 帧窗无锚点）→ 只能靠 bank，直接服务返航；
#   3) done/progress 头保留作诊断（v2 配方不动）。
# 基座仍是 v5（prog2 已删，无下游依赖）；unit 缓存不变。
# 监控判据：goal_loss 应从 ~1.5-2 起持续下行（可学性的直接检验）；wp_proj_mag
# 应离开 0 上升；waypoint_loss 维持 ~2 不恶化；done/progress 仅作参考。
# 443 ep / 82283 帧 ≈ 643 步/epoch@8卡，2 epochs ≈ 1.3k 步。
# ⚠ eval 侧 bug 已修（travel_llm.py 读 model_path 而非 model_name_or_path）：
# 此前所有 memB2 eval 实际跑的无记忆分支；prog3 起记忆真正参与 eval。

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.9

root_dir=/home/hhl/TravelUAV/TravelUAV/ # TravelUAV directory
model_dir=$root_dir/Model/LLaMA-UAV
deepspeed \
    --include localhost:0,1,2,3,4,5,6,7 \
    --master_port 29208 \
    $model_dir/llamavid/train/train_uav/train_uav_notice.py \
    --data_path $root_dir/data_memory/memory_dataset/prospective/trainset.json \
    --dataset_path /data6/shared/TravelUAV_memory/ \
    --output_dir /data2/shared/xrf/TravelUAV/workdirs/memB2_prospective_prog3--on_v5--TravelUAV_memory \
    --deepspeed $model_dir/scripts/zero2_offload.json \
    --model_name_or_path /data2/shared/xrf/TravelUAV/workdirs/memory_key_frame--on_B2w50_blind_v5--TravelUAV_memory \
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
    --use_progress_head True \
    --progress_loss_weight 0.5 \
    --done_loss_weight 1.0 \
    --use_goal_head True \
    --goal_loss_weight 0.5 \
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
    --save_steps 400 \
    --save_total_limit 2 \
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
