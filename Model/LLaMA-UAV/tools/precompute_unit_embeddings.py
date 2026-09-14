"""
离线预计算 instruction units 的 4096-d 嵌入，供 key_frame 记忆训练查表使用。

背景：encode_instruction_units 在训练 forward 内对每个新 episode 跑一次
完整 LlamaModel 前向（约 [11, 32] token），既是 90s/it 的主要耗时来源之一，
也是显存碎片/OOM 的诱因（训练态激活与编码前向交错分配）。LLM 在记忆训练
阶段全程冻结，嵌入只取决于 (底座权重, unit 文本) → 可离线算好缓存。

键 = md5(input_ids + attention_mask 字节)（与 _tokenize_units 同规格 token 化：
padding=max_length, truncation=True, max_length=32），训练侧同 hash 查表。

用法（训练启动前跑一次；换了 model_name_or_path 底座需重跑）：
  python tools/precompute_unit_embeddings.py \
      --model_path <checkpoint_dir> \
      --dataset_root /data6/shared/TravelUAV_memory/ \
      --output /data6/shared/TravelUAV_memory/unit_embed_cache.pt \
      --gpu 0
"""
import os

# 必须在 import torch/llamavid（会拉起 deepspeed 导入链）之前设置，
# 否则 CUDA context 先于设备过滤初始化，可能出现初始化死锁/设备错乱。
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import argparse
import glob
import hashlib
import json

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from transformers import LlamaModel

# 注：曾尝试 llamavid 的 LlavaAttLlamaModel（与训练 self.model 同类），但在
# 非 deepspeed 上下文中首个 forward 死锁（CPU 自旋、GPU 0%）。改用原生
# transformers.LlamaModel + SDPA：均值池化+L2 归一化后的嵌入与 flash-attn
# 路径差异为 bf16 噪声级（~1e-3），对余弦检索无实际影响。


def unit_cache_key(input_ids: torch.Tensor, attention_mask: torch.Tensor) -> str:
    h = hashlib.md5()
    h.update(input_ids.detach().cpu().contiguous().numpy().tobytes())
    h.update(attention_mask.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def log(msg):
    print(msg, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True, help="训练底座 checkpoint（LLM 需冻结）")
    parser.add_argument("--dataset_root", required=True, help="TravelUAV_memory 数据根目录")
    parser.add_argument("--output", default=None, help="缓存输出路径（默认 <root>/unit_embed_cache.pt）")
    parser.add_argument("--max_length", type=int, default=32, help="与训练侧 _tokenize_units 一致")
    parser.add_argument("--gpu", type=str, default="0")
    args = parser.parse_args()

    output = args.output or os.path.join(args.dataset_root, "unit_embed_cache.pt")

    units_files = sorted(glob.glob(os.path.join(args.dataset_root, "*", "*", "*", "instruction_units.json")))
    log(f"发现 {len(units_files)} 个 instruction_units.json")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, model_max_length=args.max_length, padding_side="right", use_fast=False
    )
    model, loading_info = LlamaModel.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, output_loading_info=True
    )
    missing, unexpected = loading_info["missing_keys"], loading_info["unexpected_keys"]
    # 允许 rotary/绑定为空，但主干层权重缺失说明加载失败，必须暴露而不是静默随机初始化
    serious_missing = [k for k in missing if "rotary" not in k]
    log(f"权重加载: missing={len(missing)} (rotary {len(missing) - len(serious_missing)}), "
        f"unexpected={len(unexpected)}")
    if serious_missing:
        log(f"[FATAL] 主干权重缺失前 10 项: {serious_missing[:10]}")
        raise SystemExit(1)
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
        log(f"模型已上 {next(model.parameters()).device}")
    device = next(model.parameters()).device

    cache = {}
    with torch.no_grad():
        for i, path in enumerate(units_files):
            with open(path) as f:
                units = json.load(f)
            if not units:
                continue
            texts = [u["environment"] for u in units]
            enc = tokenizer(
                texts,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=args.max_length,
            )
            input_ids = enc.input_ids.to(device)
            attention_mask = enc.attention_mask.to(device)

            # 与 encode_instruction_units 逐步镜像：last_hidden → mask 均值池化 → L2 归一化
            hidden = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
            )[0]  # [n_u, L, D]
            mask = attention_mask.unsqueeze(-1).to(dtype=hidden.dtype)
            unit_vec = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            unit_vec = F.normalize(unit_vec.to(dtype=torch.bfloat16), dim=-1)

            key = unit_cache_key(enc.input_ids, enc.attention_mask)
            cache[key] = unit_vec.cpu()
            if (i + 1) % 100 == 0:
                log(f"  {i + 1}/{len(units_files)} 已编码")

    torch.save(cache, output)
    n_vec = sum(v.shape[0] for v in cache.values())
    size_mb = os.path.getsize(output) / 1e6
    log(f"完成：{len(cache)} 个 episode 键 / {n_vec} 个 unit 向量，{size_mb:.1f} MB → {output}")


if __name__ == "__main__":
    main()
