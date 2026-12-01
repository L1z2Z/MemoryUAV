"""zero_injection_copy.py — kf_orig 注入关断副本（修复方案 A，零训练）。

背景：kf_orig（冻结 trunk+头只训记忆）L3 崩溃 0.6% SR 的根因 = wp_mem_proj 直接
注入 + 融合门污染冻结头的输入（wp_proj_mag 0→1.29；训练 bank=专家轨迹、eval
bank=自身游荡轨迹 OOD → 闭环正反馈）。本工具把两个注入通路在权重层面精确置零：

  - memory_module.gate        （融合门残差系数，标量 → fused = q + gate·w·retrieved）
  - wp_mem_proj.weight        （retrieved → waypoint 头输入的零初始化直连；Linear
                               无 bias，ckpt 中本就没有 wp_mem_proj.bias）

置零后飞行通路与底座逐位一致（gate=0 且 wp_proj=0 → 头输入不受 retrieved 影响），
读出头（progress/goal）与检索通路保留 —— 用于验证"关断注入 ⇒ SR 回到 E1 水平"。
config/index 原样拷贝（不动原 ckpt）。

用法（CPU 即可，~15G 内存峰值）：
  python tools/zero_injection_copy.py \
      --src /data4/shared/xrf/TravelUAV/workdirs/key_frame_hidden_states--TravelUAV--memory_module \
      --dst /data4/shared/xrf/TravelUAV/workdirs/kf_hidden_states--zeroInj--TravelUAV_memory
"""
import argparse
import os
import shutil

import torch

ZERO_KEYS = ("memory_module.gate", "wp_mem_proj.weight")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="kf_orig 完整 ckpt 目录")
    parser.add_argument("--dst", required=True, help="输出副本目录")
    args = parser.parse_args()

    if os.path.exists(args.dst):
        raise SystemExit(f"dst 已存在， refusing to overwrite: {args.dst}")
    # 只拷根级文件（最终 ckpt ~15G）：跳过 checkpoint-* 中间存档（各 ~45G，
    # 含 optimizer state，eval 用不到）——copytree 全拷会白占 ~90G。
    os.makedirs(args.dst)
    print(f"[copy] {args.src} -> {args.dst}（根级文件，约 15G）")
    for name in sorted(os.listdir(args.src)):
        src_f = os.path.join(args.src, name)
        if os.path.isdir(src_f):
            print(f"  [skip] {name}/（目录）")
            continue
        shutil.copy2(src_f, os.path.join(args.dst, name))

    # 目标张量全部落在含 memory_module/wp_mem_proj 的 shard；按 index 定位，
    # 找不到 index 就退化为扫全部 bin。
    shard = os.path.join(args.dst, "pytorch_model-00002-of-00002.bin")
    index_path = os.path.join(args.dst, "pytorch_model.bin.index.json")
    if os.path.exists(index_path):
        import json
        weight_map = json.load(open(index_path))["weight_map"]
        shards = sorted({weight_map[k] for k in ZERO_KEYS if k in weight_map})
        missing = [k for k in ZERO_KEYS if k not in weight_map]
        if missing:
            raise SystemExit(f"index 中找不到待置零张量: {missing}")
    else:
        shards = [shard]
    print(f"[zero] {ZERO_KEYS} in {shards}")

    for shard_name in shards:
        path = os.path.join(args.dst, shard_name)
        state = torch.load(path, map_location="cpu")
        hit = [k for k in ZERO_KEYS if k in state]
        for k in hit:
            before = state[k].abs().max().item()
            state[k] = state[k].zero_()  # 原地置零，dtype 不变（bf16）
            print(f"  {k}: |max| {before:.6f} -> 0.0  shape={tuple(state[k].shape)}")
        torch.save(state, path)
        del state
    print("[done] 飞行通路已与底座逐位一致；读出头/检索保留")


if __name__ == "__main__":
    main()
