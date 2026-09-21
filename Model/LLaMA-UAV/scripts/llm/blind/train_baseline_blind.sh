#!/bin/bash
# baseline_blind：lora32（llama-uav-lora32-merged）的位置盲化复刻——blind 家族的根。
# 配方与产出 lora32 的原始训练（e879e7e 版 train_uav_llm.sh）完全一致：vicuna-7b-v1.5
# 起训、LoRA r64 α16 lr5e-4、tune_mm_mlp_adapter True、2 epochs、原始 TravelUAV 数据。
# 唯一差异 = --blind_position True：
#   prompt "Current position" 恒 "0.0,0.0,0.0"（起点相对坐标=已飞里程，counting 0.947
#   捷径的根源）；historys（window 50）重锚到窗口首帧，只剩局部轨迹形状。
# 为什么必须从原始数据重训而不是在 lora32 上继续微调：lora32 的导航技能本身是
# "看着里程表"学出来的（waypoint head 的 historys 输入即位置读数），盲化后等于换掉
# 核心传感，必须在全量原始数据上重学；且 B2_blind / memB2_blind 需共享同一 blind
# 底座，家族内"有无记忆模块"才是唯一变量。
# ⚠ 训练完成后合并（一次性，merge_lora_checkpoint.py 即当年合并 lora32 的工具）：
#   cd Model/LLaMA-UAV && CUDA_VISIBLE_DEVICES=<空闲卡> python tools/merge_lora_checkpoint.py \
#       --base model_zoo/vicuna-7b-v1.5 \
#       --ckpt /data2/shared/xrf/TravelUAV/workdirs/baseline_blind_lora64--TravelUAV \
#       --out work_dirs/baseline_blind-merged
#   （--verify_data/--dataset_path 默认值即原始数据 dryrun 集，无需改）

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.9

root_dir=/home/hhl/TravelUAV/TravelUAV/ # TravelUAV directory
model_dir=$root_dir/Model/LLaMA-UAV
deepspeed \
    --include localhost:0,1,2,3,4,5,6,7 \
    --master_port 29201 \
    $model_dir/llamavid/train/train_uav/train_uav_notice.py \
    --data_path $root_dir/data/uav_dataset/trainset.json \
    --dataset_path /data6/shared/TravelUAV/ \
    --output_dir /data2/shared/xrf/TravelUAV/workdirs/baseline_blind_lora64--TravelUAV \
    --deepspeed $model_dir/scripts/zero2.json \
    --model_name_or_path $model_dir/model_zoo/vicuna-7b-v1.5/ \
    --version imgsp_uav \
    --is_multimodal True \
    --vision_tower $model_dir/model_zoo/LAVIS/eva_vit_g.pth \
    --image_processor $model_dir/llamavid/processor/clip-patch14-224 \
    --mm_projector_type mlp2x_gelu \
    --tune_mm_mlp_adapter True \
    --tune_waypoint_predictor True \
    --tune_memory_module False \
    --memory_type "waypoint_feat" \
    --memory_mode "none" \
    --history_window 50 \
    --blind_position True \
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
    --save_steps 1111 \
    --save_total_limit 1 \
    --learning_rate 5e-4 \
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
    --lora_enable True \
    --lora_r 64 \
    --lora_alpha 16 \
    --lora_dropout 0.05 \
    --lora_bias none \
