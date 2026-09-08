#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
一次性脚本：把 LoRA 格式的预训练 checkpoint 合并为可 from_pretrained 直接加载的完整模型目录。

产出目录包含：合并 LoRA 后的 LLM 权重 + 预训练 waypoint head / mm_projector / vlm_att /
embed_tokens（来自 mm_projector.bin 与 non_lora_trainables.bin）。

用法（在 Model/LLaMA-UAV 目录下）:
  python tools/merge_lora_checkpoint.py \
      --base model_zoo/vicuna-7b-v1.5 \
      --ckpt work_dirs/llama-vid-7b-pretrain-224-uav-full-data-lora32 \
      --out work_dirs/llama-uav-lora32-merged \
      --verify_data /tmp/traveluav_dryrun/tiny_trainset.json \
      --dataset_path /data6/shared/TravelUAV
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer

sys.path.append(str(Path(__file__).resolve().parents[1]))  # Model/LLaMA-UAV

from llamavid.model.language_model.llava_llama_uav import LlavaLlamaAttForCausalLM  # noqa: E402
from peft import PeftModel  # noqa: E402

BINS = ["mm_projector.bin", "non_lora_trainables.bin"]
# 必须命中的关键预训练权重（防止 strip 前缀后静默失配）
MUST_MATCH = ["waypoint_emb", "waypoints_fc", "waypoints_output", "history_preprocessor", "mm_projector"]


def add_special_tokens(tokenizer, model):
    """复刻 travel_util.smarter_tokenizer_and_embedding_resize（<wp>/<his>）。"""
    tokenizer.add_tokens(["<wp>", "<his>"], special_tokens=True)
    model.resize_token_embeddings(len(tokenizer))
    return tokenizer


def set_special_token_dict(tokenizer, model):
    model.get_special_token_id(
        {
            "<wp>": tokenizer.encode("<wp>")[1],
            "<his>": tokenizer.encode("<his>")[1],
            ",": tokenizer.encode(",")[1],
            ";": tokenizer.encode(";")[1],
        }
    )


def load_bins_into(model, ckpt_dir, strip_prefix=False):
    """把两个 bin 灌入模型；strip_prefix=True 用于非 peft 的普通模型。返回命中统计。"""
    stats = {}
    for bin_name in BINS:
        sd = torch.load(os.path.join(ckpt_dir, bin_name), map_location="cpu")
        if strip_prefix:
            sd = {k.replace("base_model.model.", "", 1): v for k, v in sd.items()}
        hit = {k: v for k, v in sd.items() if k in model.state_dict()}
        missing = [k for k in sd if k not in model.state_dict()]
        model.load_state_dict(hit, strict=False)
        stats[bin_name] = (len(hit), len(sd), missing[:5])
        print(f"  {bin_name}: 命中 {len(hit)}/{len(sd)}"
              + (f"，未命中例: {missing[:3]}" if missing else ""))
    return stats


def merge(args):
    print("=" * 60)
    print("Step 1/4: fp32 加载 base（使用 ckpt 的 config 以保持模块结构一致）")
    cfg = AutoConfig.from_pretrained(args.ckpt)
    base_cfg = AutoConfig.from_pretrained(args.base)
    cfg.vocab_size = base_cfg.vocab_size  # ckpt config 是 resize 后的 32002，直接用会与 base 权重冲突；加载后再正规 resize
    print(f"  ckpt config 关键字段: mm_vision_tower={getattr(cfg, 'mm_vision_tower', None)}, "
          f"bert_type={getattr(cfg, 'bert_type', None)}, num_query={getattr(cfg, 'num_query', None)}")
    tokenizer = AutoTokenizer.from_pretrained(args.base, use_fast=False)
    # 注意：不能用 low_cpu_mem_usage=True —— 其 meta 初始化不会给非 Linear/Embedding 的
    # 原始 Parameter（MHA in_proj、gate）赋值，保存出的 memory 权重是未初始化内存（含 NaN）
    model = LlavaLlamaAttForCausalLM.from_pretrained(
        args.base, batch_size=args.batch_size, config=cfg,
        torch_dtype=torch.float32,
    )
    # 显式保险：确保记忆模块初始化正确（gate 必须精确为 0 → 恒等初始化）
    mm = model.memory_module
    assert torch.isfinite(mm.memory_attn.in_proj_weight).all() and mm.gate.abs().item() == 0.0, \
        "memory_module 初始化异常（in_proj 含非有限值或 gate 非 0）"
    add_special_tokens(tokenizer, model)

    print("Step 2/4: 挂载 LoRA adapter 并 merge 进 base")
    model = PeftModel.from_pretrained(model, args.ckpt)
    model = model.merge_and_unload()

    print("Step 3/5: 初始化 vlm_att 并加载 ckpt 的微调权重（builder for_eval 同款）")
    # 不做这步的话 vlm_att 模块根本不存在 → bins 的 vlm_att 键全部落空 → 保存的分片缺 QFormer
    model.config.model_path = args.ckpt
    model.get_model().initialize_attention_modules(model.config, for_eval=True)
    assert any("vlm_att_encoder" in k for k in model.state_dict()), "vlm_att 未成功加载"

    print("Step 4/5: 灌入预训练 head/projector 权重（strip peft 前缀）")
    stats = load_bins_into(model, args.ckpt, strip_prefix=True)
    for key in MUST_MATCH:
        n_hit = sum(s[0] for s in stats.values())
        assert any(key in k for k in model.state_dict()), key
    # 逐项断言：关键模块的每个权重都必须来自 bin（而非随机初始化）
    ref_keys = set()
    for bin_name in BINS:
        sd = torch.load(os.path.join(args.ckpt, bin_name), map_location="cpu")
        ref_keys |= {k.replace("base_model.model.", "", 1) for k in sd}
    for name, _ in model.named_parameters():
        for key in MUST_MATCH:
            if key in name:
                assert name in ref_keys or "memory_module" in name, f"{name} 未被 bin 覆盖"

    print("Step 5/5: 视觉塔加载 + 转bf16 + 保存")
    vision_tower = model.get_vision_tower()
    if vision_tower is not None and not vision_tower.is_loaded:
        vision_tower.load_model()
    model.to(torch.bfloat16)
    model.config.torch_dtype = torch.bfloat16
    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"  已保存到 {args.out}:")
    for f in sorted(os.listdir(args.out)):
        print(f"    {f}")


@torch.no_grad()
def verify(args):
    """对同一份真实 batch，分别用 eval 原始路径与 merged 路径 forward，比对 waypoint 输出。"""
    print("=" * 60)
    print("Verify: 加载参考模型（复刻 eval 路径: base+adapter+bins, 不 merge）")
    cfg = AutoConfig.from_pretrained(args.ckpt)
    ref_tok = AutoTokenizer.from_pretrained(args.base, use_fast=False)
    ref = LlavaLlamaAttForCausalLM.from_pretrained(
        args.base, batch_size=args.batch_size, config=cfg, low_cpu_mem_usage=True,
        torch_dtype=torch.float32,
    )
    add_special_tokens(ref_tok, ref)
    ref.to(torch.bfloat16)
    ref = PeftModel.from_pretrained(ref, args.ckpt)
    load_bins_into(ref, args.ckpt, strip_prefix=False)  # peft 命名下直接匹配
    set_special_token_dict(ref_tok, ref)
    ref.config.model_path = args.ckpt  # builder.load_pretrained_model 同款：for_eval 加载 vlm_att 时用
    ref.get_model().initialize_attention_modules(ref.config, for_eval=True)
    vt = ref.get_vision_tower()
    if not vt.is_loaded:
        vt.load_model()
    ref.to(torch.bfloat16)  # travel_llm wrapper 同款：统一全部子模块（vlm_att 的 for_eval fp16 转换被覆盖）
    ref.eval()

    print("Verify: 加载 merged 模型（复刻训练加载路径）")
    from types import SimpleNamespace
    root = Path(__file__).resolve().parents[1]  # Model/LLaMA-UAV
    m_tok = AutoTokenizer.from_pretrained(args.out, use_fast=False)
    merged = LlavaLlamaAttForCausalLM.from_pretrained(
        args.out, batch_size=args.batch_size, low_cpu_mem_usage=True, torch_dtype=torch.bfloat16,
    )
    set_special_token_dict(m_tok, merged)
    model_args = SimpleNamespace(
        bert_type="qformer_pretrain_freeze", num_query=32,
        pretrain_qformer=str(root / "model_zoo" / "LAVIS" / "instruct_blip_vicuna7b_trimmed.pth"),
        pretrain_mm_mlp_adapter=None, model_name_or_path=args.out, model_path=args.out,
        vision_tower=str(root / "model_zoo" / "LAVIS" / "eva_vit_g.pth"),
        mm_vision_select_layer=-2, mm_vision_select_feature="patch",
        image_processor=str(root / "llamavid" / "processor" / "clip-patch14-224"),
        compress_type="mean",  # 漏传会导致 token_generation 跳过 grid 池化 → 每图 256 token 而非 16
    )
    merged.get_model().initialize_vision_modules(model_args=model_args)
    merged.get_model().initialize_attention_modules(model_args)
    vt2 = merged.get_vision_tower()
    if not vt2.is_loaded:
        vt2.load_model()
    merged.to(torch.bfloat16)  # 统一 dtype（训练侧由 ③a 的 cast + trainer autocast 承担，验证脚本无 autocast 故显式统一）
    merged.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Verify: 设备 = {device}（两个模型串行上卡，避免 24GB OOM）")

    print("Verify: 构造真实 batch（EpisodeStepDataset/Collator 复用训练管线）")
    from llamavid.train.train_uav.train_uav_notice import (
        EpisodeStepDataset, EpisodeStepCollator, build_episode_schedule,
    )
    data = json.load(open(args.verify_data))
    steps = build_episode_schedule(data, num_slots=args.batch_size, seed=0)[:1]  # 只取 1 个 step
    data_args = SimpleNamespace(
        dataset_path=args.dataset_path, is_multimodal=True, refine_prompt=True,
        input_prompt=None, mm_use_im_start_end=False, image_aspect_ratio="square",
        image_grid_pinpoints=None,
    )
    ref_tok.model_max_length = 2048
    ds = EpisodeStepDataset(data, steps, ref_tok, data_args)
    collator = EpisodeStepCollator(tokenizer=ref_tok)
    batch = collator([ds[0]])
    batch.pop("slot_ids"), batch.pop("slot_starts")  # 验证无记忆路径
    batch = {k: (v.to(device) if torch.is_tensor(v) else
                 [x.to(device) if torch.is_tensor(x) else x for x in v] if isinstance(v, list) else v)
             for k, v in batch.items()}
    batch["return_waypoints"] = True
    batch["use_cache"] = False

    pred_ref = ref.to(device)(**batch)[1].float()  # return_waypoints=True → (loss, predicted)
    ref.to("cpu")
    torch.cuda.empty_cache()
    pred_merged = merged.to(device)(**batch)[1].float()
    merged.to("cpu")
    torch.cuda.empty_cache()
    diff = (pred_ref - pred_merged).abs()
    print(f"  参考输出 (eval 路径):\n{pred_ref.cpu().numpy()}")
    print(f"  merged 输出 (训练加载路径):\n{pred_merged.cpu().numpy()}")
    print(f"  最大绝对差: {diff.max().item():.6f}")
    ok = torch.allclose(pred_ref, pred_merged, atol=0.05, rtol=0.05)
    print(f"  一致性判定: {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="vicuna base 目录")
    ap.add_argument("--ckpt", required=True, help="LoRA 格式预训练 checkpoint 目录")
    ap.add_argument("--out", required=True, help="输出 merged 目录")
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--verify_data", default="/tmp/traveluav_dryrun/tiny_trainset.json")
    ap.add_argument("--dataset_path", default="/data6/shared/TravelUAV/")
    ap.add_argument("--skip_verify", action="store_true")
    ap.add_argument("--skip_merge", action="store_true", help="merged 目录已存在时跳过合并，只跑验证")
    args = ap.parse_args()

    if not args.skip_merge:
        merge(args)
    if not args.skip_verify:
        ok = verify(args)
        if not ok:
            print("!! 验证未通过 —— merged 模型与 eval 路径输出不一致，请勿直接用于训练")
            sys.exit(1)
    print("全部完成。")


if __name__ == "__main__":
    main()
