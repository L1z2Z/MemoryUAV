#!/bin/bash
# key_frame + hidden_states 记忆模块在原始 TravelUAV 数据（单目标导航）上的重训。
#
# 背景：旧 every_frame_waypoint_feat ckpt 的 L3 崩溃（SR 2.49%）是实验伪影——
# 其 config 无 memory_type，现行 eval 门控静默走了无记忆分支（head 消费从未
# 训过的裸特征）；同 ckpt 记忆开启时 L1 为 22.57%（高于 baseline 17.45）。
# 本脚本用现行 key_frame/hidden_states 架构重训，config 持久化 memory 键，
# eval 侧据此开启记忆分支（travel_llm.py 按 checkpoint config 门控注入 slot_ids）。
#
# 配方（用户决策）：冻结 trunk + waypoint 头（base = 产出 baseline 指标的
# llama-uav-lora32-merged，头健康），只训记忆通路（memory_module + wp_mem_proj
# + progress/goal 读出头 ≈91M）。gate 暖启 0.05 + wp_mem_proj 零启 → 未训练时
# ≈ baseline 行为（恒等起步锚点）。mm_projector/vlm_att 泄漏已在现行代码修复。
#
# 原始数据无 instruction_units.json / counting_meta.json → gate/align/count/
# stopbce 损失被 exists 守卫自动跳过（预期行为）；w≡σ(20)≈1 无梯度，检索为
# 无偏置纯 MHA；progress/done/goal 目标由 trajectory/frame 免标注导出，正常训练。
# use_count_head False：count_head/stop_gate_mlp 不构建；且 eval 无 counting_meta
# → 无 count_targets → _pred_exec 恒 None，返回未门控 waypoints（双重安全）。
#
# history_window 50 / blind_position False 与原始数据集 eval 默认一致。
# 输出在 /data4（/data2 空间紧张；每 ckpt ~15G，save_total_limit 2）。

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.9

root_dir=/home/hhl/TravelUAV/TravelUAV/ # TravelUAV directory
model_dir=$root_dir/Model/LLaMA-UAV
deepspeed \
    --include localhost:0,1,2,3,4,5 \
    --master_port 29301 \
    $model_dir/llamavid/train/train_uav/train_uav_notice.py \
    --data_path $root_dir/data/uav_dataset/trainset.json \
    --dataset_path /data6/shared/TravelUAV/ \
    --output_dir /data4/shared/xrf/TravelUAV/workdirs/key_frame_hidden_states--TravelUAV--memory_module \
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
    --lora_bias none \
