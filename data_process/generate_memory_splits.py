#!/usr/bin/env python3
"""生成 TravelUAV_memory 记忆数据集的数据集划分。

输出格式与原始数据集 data/uav_dataset 完全一致，train/eval 可直接使用：
    [{"json": "<场景>/<任务>/<任务_序号>/merged_data.json", "frame": N}, ...]
    frame 从 1 开始（1-based，与训练管线 _build_frame_item 的取图逻辑一致）

用法示例：
    python data_process/generate_memory_splits.py \
        --root_dir /data6/shared/TravelUAV_memory \
        --scenes BrushifyUrban LondonStreet ModernCityDowntown ModularPark NordicHarbour \
        --tasks position_env_action sequence counting

说明：
- 只扫描形如 {任务名}_{四位序号} 的目录（如 sequence_0000）；
  position_env_action_0 / *_test 这类备用目录不会被误扫入。
- 每条数据的 frame 数 = trajectory/trajectory.json 列表长度（要求 4）。
- 若 episode 已有 merged_data.json，会校验其 trajectory 长度与 trajectory.json 一致，
  不一致则打警告（你的数据生成完成后应保证两者一致，训练读的是 merged_data.json）。
"""

import argparse
import json
import os
import random
import re
import sys


def scan_task(root_dir: str, scene: str, task: str):
    """扫描一个 (scene, task) 下所有合法 episode。

    返回 [(rel_json_path, num_frames), ...]；目录不存在返回 []（场景无该任务属正常）。
    """
    task_dir = os.path.join(root_dir, scene, task)
    if not os.path.isdir(task_dir):
        return []

    episodes = []
    for name in sorted(os.listdir(task_dir)):
        if not re.fullmatch(rf"{re.escape(task)}_\d{{4}}", name):
            continue
        ep_dir = os.path.join(task_dir, name)

        # 完整性门槛：训练/评测实际消费的两个文件必须齐全，缺一不写入划分
        # （曾发生：valset 含缺 merged_data 的 episode → eval 运行中 FileNotFoundError）
        merged_path = os.path.join(ep_dir, "merged_data.json")
        units_path = os.path.join(ep_dir, "instruction_units.json")
        if not os.path.isfile(merged_path) or not os.path.isfile(units_path):
            miss = []
            if not os.path.isfile(merged_path):
                miss.append("merged_data.json")
            if not os.path.isfile(units_path):
                miss.append("instruction_units.json")
            print(
                f"[剔除] 跳过 {scene}/{task}/{name}：缺 {'+'.join(miss)}",
                file=sys.stderr,
            )
            continue
        rgb_path = os.path.join(ep_dir, "rgb_imgs.tensor")
        if not os.path.isfile(rgb_path):
            print(
                f"[警告] {scene}/{task}/{name}：缺 rgb_imgs.tensor（训练需要，eval 不需要）",
                file=sys.stderr,
            )

        traj_json = os.path.join(ep_dir, "trajectory", "trajectory.json")
        if not os.path.isfile(traj_json):
            print(
                f"[警告] 跳过 {scene}/{task}/{name}：缺 trajectory/trajectory.json",
                file=sys.stderr,
            )
            continue
        with open(traj_json, "r") as f:
            num_frames = len(json.load(f))
        if num_frames <= 0:
            print(
                f"[警告] 跳过 {scene}/{task}/{name}：trajectory.json 为空",
                file=sys.stderr,
            )
            continue

        # 一致性校验（merged_data.json 已由上方门槛保证存在）
        with open(merged_path, "r") as f:
            merged_len = len(json.load(f)["trajectory"])
        if merged_len != num_frames:
            print(
                f"[警告] {scene}/{task}/{name}: merged_data trajectory 长度 {merged_len} "
                f"!= trajectory.json 长度 {num_frames}（训练读 merged_data，请核对）",
                file=sys.stderr,
            )

        episodes.append((f"{scene}/{task}/{name}/merged_data.json", num_frames))
    return episodes


def build_split_entries(episodes):
    """episode 列表 → frame 级条目（1-based）。"""
    return [
        {"json": rel_json, "frame": frame}
        for rel_json, num_frames in episodes
        for frame in range(1, num_frames + 1)
    ]


def main():
    parser = argparse.ArgumentParser(description="生成记忆数据集的数据集划分")
    parser.add_argument(
        "--root_dir",
        required=True,
        help="数据集根目录（如 /data6/shared/TravelUAV_memory）",
    )
    parser.add_argument(
        "--scenes", nargs="+", required=True, help="要扫描的场景名称列表"
    )
    parser.add_argument(
        "--tasks", nargs="+", required=True, help="要扫描的任务名称列表"
    )
    parser.add_argument(
        "--output_root",
        default=os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data_memory",
            "memory_dataset",
        ),
        help="输出根目录（默认 <repo>/data_memory/memory_dataset），每个任务一个子文件夹",
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.1,
        help="验证集 episode 比例（0 表示不生成 valset）",
    )
    parser.add_argument("--seed", type=int, default=42, help="episode 级打乱的随机种子")
    args = parser.parse_args()

    rng = random.Random(args.seed)

    for task in args.tasks:
        all_episodes = []
        for scene in args.scenes:
            eps = scan_task(args.root_dir, scene, task)
            print(f"{scene}/{task}: {len(eps)} episodes")
            all_episodes.extend(eps)

        if not all_episodes:
            print(
                f"[跳过] 任务 {task} 在指定场景下没有找到任何 episode", file=sys.stderr
            )
            continue

        # episode 级 shuffle 后按比例切分（保证 train/val 不共享 episode）
        all_episodes = sorted(all_episodes)
        rng.shuffle(all_episodes)
        n_val = round(len(all_episodes) * args.val_ratio) if args.val_ratio > 0 else 0
        val_eps, train_eps = all_episodes[:n_val], all_episodes[n_val:]

        task_out = os.path.join(args.output_root, task)
        os.makedirs(task_out, exist_ok=True)

        train_entries = build_split_entries(train_eps)
        with open(os.path.join(task_out, "trainset.json"), "w") as f:
            json.dump(train_entries, f)
        print(
            f"[写入] {task_out}/trainset.json: {len(train_eps)} episodes / {len(train_entries)} frames"
        )

        if val_eps:
            val_entries = build_split_entries(val_eps)
            with open(os.path.join(task_out, "valset.json"), "w") as f:
                json.dump(val_entries, f)
            print(
                f"[写入] {task_out}/valset.json: {len(val_eps)} episodes / {len(val_entries)} frames"
            )


if __name__ == "__main__":
    main()
