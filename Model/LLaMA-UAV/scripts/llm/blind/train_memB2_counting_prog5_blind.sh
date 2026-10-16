#!/bin/bash
# memB2_counting_prog5：count 头 + stop_gate 执行闭环——counting"停不下来"的根治。
# prog4 eval 定罪（2026-10-12，57 集全量 + /tmp/probe_readout.py 逐帧探针）：
# 模型沿路线飞全对（57/57 路过目标 20m 内）但恒 scale=2.0 匀速 0.44m/sub-frame
# 从不减速，飞过路线尽头 ~19m 被 stuck-kill → 非法停止 → CE=10/exact=0/legal_stop=0。
# 根因是监督结构：73% 非尾巴行 GT scale=2.0 → 恒 2.0 解下 loss≈0 梯度≈0，"停"
# 只剩尾巴行 27%（prog4 又降权 0.25）；读出探针证明 done_prob/goal_scale 是类先验
# 常数（0.276/0.416 平坦、goal_scale-进度相关性 +0.2 错号）——记忆→读出通路没有
# 任何数数信息。停 = 数到第 n 个，盲位置 + 50 帧窗下只能靠记忆，必须显式逼出。
# prog5 配方（其余与 prog4 完全一致）：
#   1) --use_count_head True：count 头回归已见目标类地标数（输入与 progress 头
#      同源 concat[fused_wp, retrieved]），监督由 collator 从 counting_meta.json
#      的 mp_traj_indices_used 免标注构造——逐帧稠密（0,0,1,1,2,...），对记忆通路
#      的压力远大于 done 的稀疏重复合成正例；
#   2) stop_gate 执行接线（模型内，无 CLI）：scale_exec = scale_wp×σ(MLP(
#      [count_pred, n]))，末层零初始化 + bias=4 → σ(4)≈0.982 恒等起步（prog4 的
#      飞行能力完整保留），尾巴行 GT scale=0 的梯度经执行通路端到端拉开；
#   3) --tail_waypoint_weight 1.0：降权是防死头权宜（v2 已结构性防死，prog4
#      head_alive 0.32 稳定），"停"的监督恢复全强度；
#   4) 底座换 prog4（不是 v5）：飞行能力已在（eval 57/57 沿路线），revive 不再
#      需要；lr_multi 加 count_head/stop_gate_mlp ×10（新读出/新门快速学）。
# ⚠ 盯 wandb 判据：count_loss 应明显下降（初始 |pred-0~n|≈2 → <1，理想 <0.5）；
# stop_gate 从 0.982 起步，应出现分化（尾巴段均值下降）；waypoint_loss 不应恶化
# （>2 持续 = 门/计数梯度干扰了飞行，查 count_loss_weight）。若 count_loss 降但
# stop_gate 不动 → n 注入未生效（查 wrapper/collator），探针 /tmp/probe_readout.py。
# eval 侧 travel_llm 自动从 counting_meta.json 注入 n，无 CLI 变化。
# save_steps 400：防最终保存遇磁盘满丢模型。

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.9

root_dir=/home/hhl/TravelUAV/TravelUAV/ # TravelUAV directory
model_dir=$root_dir/Model/LLaMA-UAV
deepspeed \
    --include localhost:0,1,2,3,5,7 \
    --master_port 29208 \
    $model_dir/llamavid/train/train_uav/train_uav_notice.py \
    --data_path $root_dir/data_memory/memory_dataset/counting/trainset.json \
    --dataset_path /data6/shared/TravelUAV_memory/ \
    --output_dir /data2/shared/xrf/TravelUAV/workdirs/memB2_counting_prog5--on_prog4--TravelUAV_memory \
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
