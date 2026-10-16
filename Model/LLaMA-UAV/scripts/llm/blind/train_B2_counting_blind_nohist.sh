#!/bin/bash
# B2_counting_blind_nohist：counting 对照臂（无记忆 B2）在新 counting 数据
# （2026-09-26 重生成，K>N + 间距随机化）上的重训。对照目标 = memB2_counting_
# prog7（同 trainset、同流式调度、同 3 epochs / 6 卡 → 同数据曝光）。
# 与旧 train_B2_counting_blind.sh（175 ep 旧数据 / 16 epochs，产物与 eval 结果
# 均已随数据重做失效）的差异：
#   1) 新数据 516 ep / 34.5k 帧 + 尾巴 25/ep → ~470 步/epoch@6卡×accum4，
#      epochs 16→3（与 prog7 同量级曝光，~1.4k 步）；
#   2) --waypoint_head_v2 True + --revive_waypoint_head True：nohist 底座的头
#      是死的（2026-10-11 定罪：baseline_B2_blind 中段打死 ReLU、v5 原样继承
#      head_alive≈0；旧 B2 任务微调靠 LoRA 5e-4 打穿 trunk 补偿仍会飞，但随机
#      风险在）。v2+revive = 与 prog4/prog7 血缘同一健康头处理，把"头健康"从
#      记忆-vs-无记忆 消融里剔除；
#   3) 8 卡→6 卡（localhost:0,1,2,3,5,7，与 prog 系一致，留 4/6 给 sim/eval），
#      步/epoch 与 prog7 对齐。
# 保留旧配方核心：LoRA r64 α16 d0.05 lr5e-4 + head 可训（"会飞"配方）、
# memory_mode none、history_window 1、blind_position True、尾巴 25 步合成
# （attach_slots=False → 尾巴行不标 is_tail、全权重监督 GT scale=0——B2 的唯一
# "停"监督；无 mp_loss_boost，is_mp 不随槽位注入，与旧 B2 任务微调口径一致）。
# ⚠ 训练完成后合并（merge 工具已支持 v2 头自动探测）：
#   cd Model/LLaMA-UAV && CUDA_VISIBLE_DEVICES=<空闲卡> python tools/merge_b2_lora.py \
#       --base work_dirs/baseline_B2_nohist_blind-merged \
#       --ckpt /data2/shared/xrf/TravelUAV/workdirs/B2_counting_blind_nohist--TravelUAV_memory \
#       --out /data2/shared/xrf/TravelUAV/workdirs/B2_counting_blind_nohist-merged
# ⚠ 判读：B2 无记忆无法数地标（盲位置+w1 下无信息源），预期"沿路线匀速飞过
# 头被 stuck-kill"（CE 高、legal_stop 低）——它败得"体面"即对照有效；若 B2
# 反而能停，说明数据存在无记忆捷径（K==N 残留），prog7 的优势解释要重审。

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.9

root_dir=/home/hhl/TravelUAV/TravelUAV # TravelUAV directory
model_dir=$root_dir/Model/LLaMA-UAV
deepspeed \
    --include localhost:0,1,2,3,5,7 \
    --master_port 29211 \
    $model_dir/llamavid/train/train_uav/train_uav_notice.py \
    --data_path $root_dir/data_memory/memory_dataset/counting/trainset.json \
    --dataset_path /data6/shared/TravelUAV_memory/ \
    --output_dir /data2/shared/xrf/TravelUAV/workdirs/B2_counting_blind_nohist--TravelUAV_memory \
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
    --tune_memory_module False \
    --memory_type "waypoint_feat" \
    --memory_mode "none" \
    --episode_tail_steps 25 \
    --history_window 1 \
    --blind_position True \
    --waypoint_head_v2 True \
    --revive_waypoint_head True \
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
    --learning_rate 5e-4 \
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
    --lora_enable True \
    --lora_r 64 \
    --lora_alpha 16 \
    --lora_dropout 0.05 \
    --lora_bias none
