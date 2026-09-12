#!/usr/bin/env python3
"""随机打乱并合并指定任务的 trainset.json / valset.json（episode 级打乱，
同 episode 的帧保持连续，与原始划分文件的块状组织一致——流式训练的
build_episode_schedule 本身会再做一次 episode 级 shuffle，故此处打乱只为
合并均匀与非流式使用）。

用法：修改下方参数后运行：
    python data_process/merge_memory_splits.py
"""

import json
import os
import random
import sys
from collections import defaultdict

# ====== 参数（按需修改） ======
TASKS = ["position_env_action", "sequence"]  # 要合并的任务名称
SPLIT = "trainset"  # "trainset" 或 "valset"
INPUT_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data_memory",
    "memory_dataset",
)  # 各任务划分所在根目录（{INPUT_ROOT}/{task}/{SPLIT}.json）
OUTPUT_NAME = (
    "sequence+pea"  # 合并输出的任务文件夹名 → {INPUT_ROOT}/{OUTPUT_NAME}/{SPLIT}.json
)
SEED = 42  # 打乱随机种子（可复现）
# ==============================


def main():
    merged_episodes = []  # [(rel_json_path, [frame1, frame2, ...]), ...]
    for task in TASKS:
        split_path = os.path.join(INPUT_ROOT, task, f"{SPLIT}.json")
        if not os.path.isfile(split_path):
            sys.exit(f"[错误] 缺划分文件: {split_path}")

        with open(split_path, "r") as f:
            entries = json.load(f)
        by_ep = defaultdict(list)
        for e in entries:
            assert set(e.keys()) == {"json", "frame"}, f"{split_path} 条目键异常: {e}"
            by_ep[e["json"]].append(e["frame"])

        # 校验每个 episode 帧号连续且 1-based，并按序还原
        eps = []
        for rel_json, frames in by_ep.items():
            frames = sorted(frames)
            assert frames == list(
                range(1, len(frames) + 1)
            ), f"{task}/{os.path.basename(os.path.dirname(rel_json))}: 帧号不连续: {frames[:5]}..."
            eps.append((rel_json, frames))

        merged_episodes.extend(eps)
        print(f"{task}/{SPLIT}: {len(eps)} episodes / {len(entries)} frames")

    rng = random.Random(SEED)
    rng.shuffle(merged_episodes)

    merged_entries = [
        {"json": rel_json, "frame": frame}
        for rel_json, frames in merged_episodes
        for frame in frames
    ]

    out_dir = os.path.join(INPUT_ROOT, OUTPUT_NAME)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{SPLIT}.json")
    with open(out_path, "w") as f:
        json.dump(merged_entries, f)
    print(
        f"\n[写入] {out_path}: {len(merged_episodes)} episodes / {len(merged_entries)} frames "
        f"(seed={SEED})"
    )


if __name__ == "__main__":
    main()
