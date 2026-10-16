#!/bin/bash
# memB2_counting_prog4：死头复活配方。诊断（2026-10-11，/tmp/probe*.py 逐帧实测）：
# prog3 counting/prospective eval 全部 91 集悬停在出生点（26 sub-frame stationary-stop
# 终止，总位移 <1.5m）——waypoint 头早在 B2_blind 训练中段就被打死（head_alive
# 0.167→0.002，wp_loss 1.39→3.9 平台=常数解），v5 底座原样继承（step0 head_alive=0，
# scale 恒 0.11），prog2/prog3 freeze-trunk 只调头 800+ 步无法自愈（wp_loss 平台
# 2.2~3.8）。此前所有"会飞"的模型（B2 counting/prospective、v4 系 memB2）都是
# LoRA r64 + lr 5e-4 打穿 trunk——不是记忆的功劳，是 trunk 适应性的功劳。
# prog4 三板斧（其余与 prog3 完全一致）：
#   1) --revive_waypoint_head True：加载后重置 waypoints_fc/waypoints_output/
#      head_norm（与 _init_weights 同分布），从健康头起步；
#   2) --waypoint_head_v2 True：head_norm(LN) 前置 + ReLU→GELU 防复发（键名不变，
#      老 ckpt 逐位兼容）；
#   3) --tail_waypoint_weight 0.25：counting 尾巴 ~27% 行 GT scale=0、方向零向量
#      （cosine 恒 1 无梯度），是"躺平到 0"的捷径解，降权保主飞行监督；
#   外加 lr_multi 头部 ×10（5e-5→5e-4，对齐会飞的 B2 配方）。
# ⚠ 盯 wandb 判据（前 200 步）：waypoint_loss 应跌破 2.0（B2 系头健康区间 1.3~1.8，
# 死头平台 2.2~3.8）；head_alive ≈0.5（v2 下 LN 后自然半数；持续 <0.1 = 复活失败）。
# 若 200 步仍 >2.5（头复活但 trunk 表征对 counting 不够）→ 逃生门：改
# --lora_enable True（r 16 即可，头部已 5e-4）重跑，对齐 B2 的 trunk 适应性配方。
# unit 缓存沿用 prog3 的 alltasks 版本（含 BrushifyUrban/counting units）。
# save_steps 400：防最终保存遇磁盘满丢模型。

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.9

root_dir=/home/hhl/TravelUAV/TravelUAV/ # TravelUAV directory
model_dir=$root_dir/Model/LLaMA-UAV
deepspeed \
    --include localhost:0,1,2,3,5,7 \
    --master_port 29207 \
    $model_dir/llamavid/train/train_uav/train_uav_notice.py \
    --data_path $root_dir/data_memory/memory_dataset/counting/trainset.json \
    --dataset_path /data6/shared/TravelUAV_memory/ \
    --output_dir /data2/shared/xrf/TravelUAV/workdirs/memB2_counting_prog4--on_v5--TravelUAV_memory \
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
    --revive_waypoint_head True \
    --waypoint_head_v2 True \
    --tail_waypoint_weight 0.25 \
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
    --num_train_epochs 4 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 400 \
    --save_total_limit 2 \
    --learning_rate 5e-5 \
    --lr_multi "waypoints_fc:10.0\\waypoints_output:10.0\\head_norm:10.0\\memory_module:2.0\\memory_module.gate:10.0\\memory_module.align_scale:10.0\\memory_module.align_gate_scale:10.0\\memory_module.w_scale:10.0" \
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
