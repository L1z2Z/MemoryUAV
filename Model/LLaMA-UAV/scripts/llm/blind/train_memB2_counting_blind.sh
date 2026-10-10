#!/bin/bash
# memB2_counting_prog3（v3）：与 prospective prog3 同配方——(1) waypoint 头直连
# 检索（零初始化投影，warm-start 保留）；(2) goal-vector 辅助损失（goal_head 吃
# retrieved-only，回归当前帧→episode 终点位移，稠密免标注、原理上只能靠 bank 解；
# counting 的终点=数完最后一个地标的轨迹末点，同样成立）；(3) done/progress 头
# 保留作诊断。计数专用读出头（消费 bank 的 count 头）仍是后续实验——若 v3 记忆
# 通路打开后 counting 精度仍不涨再上。
# 基座仍是 v5（无需从头训）：LLM 冻结未变。
# ⚠ 前置 2（2026-10-08）：unit 缓存需含新 BrushifyUrban/counting units——后台
# watcher（/tmp/wait_gpu_encode_units.sh）会在 8 卡训练结束释放显存后自动重算
# unit_embed_cache_B2w50_blind_alltasks.pt；启动本脚本前确认 /tmp/unit_watcher.log
# 出现"已原子替换"。若跳过缓存直接训练也可跑（未命中键在线计算回填），只是首遍
# 遇新 unit 的步骤变慢 + 显存碎片风险。
# 数据（2026-10-08 整体重做）：旧 ModularPark/counting（固定出生点退化）已删除，
# 新数据 BrushifyUrban/counting 600 ep（598 有指令且 valid，573 过 merged+units
# 门槛入划分）。516 train ep / 34544 帧 + 12900 尾巴行 ≈ 494 步/epoch@6卡(96行/步)，
# num_train_epochs 4 → ~1.9k 步（截尾后实际略少；与家族其他运行同量级。此前 16
# epoch 是对 175 ep 小数据的补偿，新数据量大 3.3×，4 epoch 即等预算更多样）。
# save_steps 400：防最终保存遇磁盘满丢模型。
# ⚠ 前置：train_memB2_blind.sh 已完成（输出目录根为完整模型，from_pretrained 直读）。
# gate 热重置 0.05 照旧；盯 w&b 的 gate / done_loss / progress_loss 曲线。

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.9

root_dir=/home/hhl/TravelUAV/TravelUAV/ # TravelUAV directory
model_dir=$root_dir/Model/LLaMA-UAV
deepspeed \
    --include localhost:0,1,2,3,5,7 \
    --master_port 29206 \
    $model_dir/llamavid/train/train_uav/train_uav_notice.py \
    --data_path $root_dir/data_memory/memory_dataset/counting/trainset.json \
    --dataset_path /data6/shared/TravelUAV_memory/ \
    --output_dir /data2/shared/xrf/TravelUAV/workdirs/memB2_counting_prog3--on_v5--TravelUAV_memory \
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
    --num_train_epochs 4 \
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
