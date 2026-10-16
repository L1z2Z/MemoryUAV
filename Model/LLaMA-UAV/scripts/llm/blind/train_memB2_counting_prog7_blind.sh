#!/bin/bash
# memB2_counting_prog7：结构化计数先验 + 门单老师——prog6 三处残留失败的修复。
# prog6 定罪（2026-10-12，step 620 曲线 + 均衡点解析）：
# ① count_loss 恒 2.8（620 步不动）——count 头输入 concat[fused, retrieved] 是
#    注意力加权平均，平均必然摧毁基数信息（计数 = 基数函数），且融合通路被
#    waypoint 侧当噪声压死（gate→-0.145、β→-0.266、γ→-0.124 全负）；
# ② stop_gate 卡 0.21——count_pred 是常数 → 门输入无逐帧判别力只能输出每-
#    episode 常数；BCE（多数行要开）与尾巴乘积 L1（梯度∝raw≈2 要关）对拉，
#    解析均衡点 ≈0.2-0.3 与实测吻合；stopbce_loss 卡 1.4-1.5 不降；
# ③ head_alive 0.32→0.09 但【非】prog5 躺平：waypoint_loss 0.65 的算术分解
#    （0.73·|raw−2| + 0.27·|2×0.21| + angle）⇒ raw≈2.0 常数——counting 直线
#    恒速路线上常数头本就是监督最优解（模型会飞），任务分水岭只在"停"。
# prog7 配方（底座仍为健康 prog4）：
#   1) 结构化计数特征 cnt_sum=Σ_t w_t（memory_small.bank_count_feats）：逐帧
#      地标检测器（scorer，is_mp 软标签 BCE 稠密监督=既有 gate_loss）的求和。
#      地标帧 w→1、其余→0 时 Σw 恰为已见地标数；detach 存储 → count L1 只
#      校准读出头标度、不与 BCE 抢 scorer（两路稠密监督各管一头）。count 头
#      输入 [fused, retrieved, cnt_sum]（2D+1），stop_gate 输入 [count_pred,
#      cnt_sum, n]（门 = 比较计数与 n，两个计数估计都给，count 头校准滞后时
#      门仍可直接读 Σw）；
#   2) --tail_waypoint_weight 0.0：尾巴行整行 ×0（头的飞监督不变、乘积项梯度
#      归零），门 BCE 成为唯一老师——消除 0.21 无信息均衡；
#   3) --gate_loss_weight 0.5→1.0：scorer 现在兼任计数传感器（Σw 的被求和项），
#      不只校准检索偏置；冒烟实测 prog4 scorer 现状每帧 w≈0.332 恒定（先验），
#      BCE 需更大权重把 w 磨尖到地标帧；
#   4) 监督通路拆分继承 prog6（非尾行 RAW、头零暴露不变——躺平仍不可能）。
# ⚠ 盯 wandb 判据（与 prog6 不同，重点在计数/门，头不再关键）：
#   count_loss 应明显下探（<1.5，理想 <1；恒 2.5+ = Σw 无判别力，查 w_mean
#   是否被压向 0）；stopbce_loss 应下降；stop_gate 应分化（episode 早期高、
#   尾巴段低，而非全局常数）；w_mean 应随 scorer 判别而下移（非地标帧→0）。
#   waypoint_loss 维持 0.6-1.0 即可（常数 2.0 头 = 直线上的正确飞法）。
# 残余风险：scorer 若不判别，Σw≈T 退化为局部里程表（数据 K==N+固定间距下数字
# 仍可能好看但非真计数——eval 后用逐帧探针查 w 尖峰）。
# save_steps 400：防最终保存遇磁盘满丢模型。
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.9

root_dir=/home/hhl/TravelUAV/TravelUAV/ # TravelUAV directory
model_dir=$root_dir/Model/LLaMA-UAV
deepspeed \
    --include localhost:0,1,2,3,5,7 \
    --master_port 29210 \
    $model_dir/llamavid/train/train_uav/train_uav_notice.py \
    --data_path $root_dir/data_memory/memory_dataset/counting/trainset.json \
    --dataset_path /data6/shared/TravelUAV_memory/ \
    --output_dir /data2/shared/xrf/TravelUAV/workdirs/memB2_counting_prog7--on_prog4--TravelUAV_memory \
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
    --tail_waypoint_weight 0.0 \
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
    --gate_loss_weight 1.0 \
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
