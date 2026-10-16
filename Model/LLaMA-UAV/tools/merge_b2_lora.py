#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 B2（LoRA 基线）训练产物合并为可 from_pretrained 直接加载的完整模型目录。

B2 产物 = peft 格式（adapter_config/adapter_model.bin + non_lora_trainables.bin，
后者含 11 个 head 参数键，带 base_model.model. 前缀）。基座 = llama-uav-lora32-merged
（已含 head/mm_projector/vlm_att 初始权重）。

流程：base + PeftModel(adapter) → merge_and_unload() → 灌入 non_lora_trainables 的
head 权重 → 保存全量模型。同时从 config 剥除 memory_type/memory_mode（B2 是无记忆
基线，eval 侧按 config 是否含 memory_type 判分支，残留会把 B2 误入记忆路径）。

用法（Model/LLaMA-UAV 目录下，需空闲 GPU 做前向等价验证）：
  CUDA_VISIBLE_DEVICES=1 python tools/merge_b2_lora.py \
      --base work_dirs/llama-uav-lora32-merged \
      --ckpt /data2/.../baseline_B2_lora64_llm_head--TravelUAV_memory \
      --out work_dirs/baseline_B2-merged
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.append(str(Path(__file__).resolve().parents[1]))

from llamavid.model.language_model.llava_llama_uav import LlavaLlamaAttForCausalLM  # noqa: E402
from peft import PeftModel  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, help="已合并的基座（llama-uav-lora32-merged）")
    parser.add_argument("--ckpt", required=True, help="B2 peft 训练目录（根目录即最终 adapter）")
    parser.add_argument("--out", required=True, help="合并输出目录")
    parser.add_argument("--skip_verify", action="store_true", help="跳过前向等价验证")
    args = parser.parse_args()

    # v2 头（LN 前置 + GELU，prog4 起配方）探测：non_lora_trainables 含 head_norm
    # 键说明训练用了 --waypoint_head_v2 True → 基座也必须按 v2 构造，否则
    # head_norm 键未命中（下方 assert 炸）且 GELU/LN 结构与训练不一致。
    sd = torch.load(os.path.join(args.ckpt, "non_lora_trainables.bin"), map_location="cpu")
    use_v2 = any("head_norm" in k for k in sd)
    # ⚠ ctor 不得传 memory_type：prog 模块形状随它变（llava_llama_uav._prog_in_mult
    #   = 2 if memory_type else 1 → progress_head 8192 vs 4096；wp_mem_proj 仅
    #   memory_type 下构造）。merge 侧传了会把这些随机模块以 2×D 形状存盘，而
    #   eval 按 config（已剥 memory 字段）以 1×D 构造 → from_pretrained size
    #   mismatch 直接崩（2026-10-13 eval-load 探针实测）。B2 的 13 个 head 键
    #   与 memory_type 无关，去掉后照样 13/13 命中。
    ctor_kwargs = {}
    if use_v2:
        ctor_kwargs["waypoint_head_v2"] = True
    print(f"  v2 头探测: use_v2={use_v2}（non_lora_trainables "
          f"{'含' if use_v2 else '不含'} head_norm 键）")

    print(f"[1/5] 加载基座 {args.base}")
    model = LlavaLlamaAttForCausalLM.from_pretrained(
        args.base, torch_dtype=torch.bfloat16, batch_size=1, **ctor_kwargs
    )
    model.eval()

    print("[2/5] 挂载 LoRA 并合并")
    peft_model = PeftModel.from_pretrained(model, args.ckpt)
    peft_model = peft_model.merge_and_unload()

    print("[3/5] 灌入 non_lora_trainables（head 权重）")
    hit, missed = [], []
    model_sd = peft_model.state_dict()
    for k, v in sd.items():
        # peft 前缀 base_model.model. → 原名
        tgt = k.replace("base_model.model.", "")
        if tgt in model_sd:
            model_sd[tgt].copy_(v.to(model_sd[tgt].dtype))
            hit.append(tgt)
        else:
            missed.append(tgt)
    print(f"  命中 {len(hit)} / {len(sd)}；未命中: {missed[:5]}")
    assert len(missed) == 0 and len(hit) >= (13 if use_v2 else 11), "head 权重灌入不完整"

    if not args.skip_verify:
        print("[4/5] 前向等价验证（adapter 版 vs 合并版）")
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        toks = AutoTokenizer.from_pretrained(args.base, use_fast=False)
        ids = toks("Using your front as the x-axis, fly straight along the path.",
                   return_tensors="pt").input_ids
        # 串行验证：一次只放一个 14GB 模型上卡（同时放两个会 OOM）
        hs = {}
        peft_model.eval().to(dev)
        with torch.no_grad():
            hs["merged"] = peft_model.model(input_ids=ids.to(dev)).last_hidden_state.float().flatten()
        peft_model.to("cpu")
        torch.cuda.empty_cache()
        ref = LlavaLlamaAttForCausalLM.from_pretrained(
            args.base, torch_dtype=torch.bfloat16, batch_size=1, **ctor_kwargs
        )
        ref = PeftModel.from_pretrained(ref, args.ckpt)
        ref.eval().to(dev)
        with torch.no_grad():
            hs["ref"] = ref.get_base_model().model(input_ids=ids.to(dev)).last_hidden_state.float().flatten().cpu()
        del ref
        torch.cuda.empty_cache()
        cos = float(torch.nn.functional.cosine_similarity(hs["merged"].cpu(), hs["ref"], dim=0))
        print(f"  隐层余弦相似 ref↔merged = {cos:.6f}（>0.999 视为等价；此前用近零均值算相对差是统计量错误）")
        assert cos > 0.999, "合并后前向不等价！"

    print("[5/5] 保存全量模型")
    os.makedirs(args.out, exist_ok=True)
    peft_model.config.memory_type = "waypoint_feat"
    peft_model.config.memory_mode = "none"
    peft_model.save_pretrained(args.out, safe_serialization=False)
    # save_pretrained 之后剥除 config 的 memory 字段（eval 按 config 判分支）
    cfg_path = os.path.join(args.out, "config.json")
    cfg = json.load(open(cfg_path))
    for k in ("memory_type", "memory_mode"):
        cfg.pop(k, None)
    json.dump(cfg, open(cfg_path, "w"), indent=2)
    # tokenizer 一并落盘
    AutoTokenizer.from_pretrained(args.base, use_fast=False).save_pretrained(args.out)
    print(f"完成 → {args.out}（config 已剥除 memory 字段，eval 走原始分支）")


if __name__ == "__main__":
    main()
