#!/usr/bin/env python3
"""为 TravelUAV_memory 数据集生成 rgb_imgs.tensor（改造自 tools/preprocess_image2tensor.py，
预处理逻辑与原工具逐字一致：CLIP processor resize 224 + center crop + normalize → bf16）。

与原工具的差异（适配 memory 数据集布局）：
- 相机目录在 episode 的 trajectory/ 子目录下（原数据集在 episode 根目录）
- 逐 episode 目录为 {scene}/{task}/{task}_{四位序号}（原数据集为 {map}/{uuid}）
- 生成前校验：5 个相机的 PNG 数量一致且 == trajectory.json 帧数（原工具不校验，
  错位会静默产出错位的训练数据）
- 按实际 PNG 尺寸 reshape（原工具硬编码 256×256；当前 memory 数据实测即 256×256）

训练端消费方式（train_uav_notice._build_frame_item）：
    torch.load(rgb_imgs.tensor)[(frame_num-1)*5 : frame_num*5]   # [5, 3, 224, 224]
即第 t 帧的 5 个相机视图，顺序 = RGB_FOLDER。

用法：修改下方参数后运行：
    python Model/LLaMA-UAV/tools/preprocess_memory_image2tensor.py
"""

import json
import multiprocessing
import os
import re
import sys

import numpy as np
import torch
import tqdm
from PIL import Image
from transformers.models.clip import CLIPImageProcessor

# ["BrushifyUrban", "LondonStreet", "ModernCityDowntown", "ModularPark", "NordicHarbour"]
# ["position_env_action", "sequence", "counting"]

# ====== 路径参数（按需修改） ======
SCENE = "BrushifyUrban"  # 场景名称
TASK = "position_env_action"  # 任务类型名称
DATASET_ROOT = "/data6/shared/TravelUAV_memory"  # 数据集路径
# =================================
WORKERS = 16  # 并行 worker 数
SKIP_EXISTING = True  # 已有 rgb_imgs.tensor 的 episode 跳过

RGB_FOLDER = ["frontcamera", "leftcamera", "rightcamera", "rearcamera", "downcamera"]

# 与原工具完全一致的 CLIP 预处理配置
clip_config = {
    "crop_size": {"height": 224, "width": 224},
    "do_center_crop": True,
    "do_convert_rgb": True,
    "do_normalize": True,
    "do_rescale": True,
    "do_resize": True,
    "image_mean": [0.48145466, 0.4578275, 0.40821073],
    "image_std": [0.26862954, 0.26130258, 0.27577711],
    "resample": 3,
    "rescale_factor": 0.00392156862745098,
    "size": {"shortest_edge": 224},
}
processer = CLIPImageProcessor(**clip_config)


def load_episode_paths(ep_dir):
    """返回按帧分组的图像路径 [[frame0 的 5 相机], [frame1 的 5 相机], ...]（RGB_FOLDER 顺序）。"""
    cam_lists = []
    for camera_name in RGB_FOLDER:
        cam_dir = os.path.join(ep_dir, "trajectory", camera_name)
        if not os.path.isdir(cam_dir):
            return None, f"缺相机目录 trajectory/{camera_name}"
        cam_lists.append(sorted(os.listdir(cam_dir)))
    n = len(cam_lists[0])
    if any(len(lst) != n for lst in cam_lists):
        return None, f"各相机 PNG 数不一致: {[len(lst) for lst in cam_lists]}"
    traj_json = os.path.join(ep_dir, "trajectory", "trajectory.json")
    with open(traj_json, "r") as f:
        traj = json.load(f)
    n_traj = len(traj)
    frames = [
        [
            os.path.join(ep_dir, "trajectory", cam, cam_lists[i][idx])
            for i, cam in enumerate(RGB_FOLDER)
        ]
        for idx in range(n)
    ]
    if n != n_traj:
        # prospective：相机一直录到任务结束后的返航段。trajectory_raw.json 与 PNG 逐帧
        # 1:1（全量验证：493/494 集 PNG 数==raw 行数且 trajectory.json 为其精确前缀；
        # 另有 memory_points 锚点图像像素校验：标注 traj_idx 处差异全局最小）。任务
        # 轨迹 = 前 n_traj 帧，直接截前缀，返航段图像不入训练。
        # PNG 缺帧的集（如 BrushifyUrban/prospective_0025 少 1 帧）不满足 n==n_raw，
        # 继续报错 → 应从数据划分剔除，绝不产生错位张量。
        traj_raw_json = os.path.join(ep_dir, "trajectory", "trajectory_raw.json")
        if os.path.isfile(traj_raw_json):
            with open(traj_raw_json, "r") as f:
                raw = json.load(f)
            if n == len(raw) and n > n_traj and all(
                abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs(a[2] - b[2]) < 0.5
                for a, b in ((traj[0], raw[0]), (traj[-1], raw[n_traj - 1]))
            ):
                return frames[:n_traj], None
        return None, f"PNG 数 {n} != trajectory.json 帧数 {n_traj}"
    return frames, None


def worker(traj_dir):
    """单 episode：trajectory/{camera}/*.png → {episode}/rgb_imgs.tensor [T*5, 3, 224, 224] bf16。

    原子写：先写 .tmp 再 os.replace（同文件系统 rename 原子）。中断最多留下
    无害的 .tmp 残件（恢复运行时被重写/覆盖），不会出现半成品 rgb_imgs.tensor
    被 SKIP_EXISTING 误判为已完成、进而在训练时 torch.load 崩溃的情况。
    """
    out_path = os.path.join(traj_dir, "rgb_imgs.tensor")
    if SKIP_EXISTING and os.path.isfile(out_path):
        return (traj_dir, "skipped")

    frames, err = load_episode_paths(traj_dir)
    if frames is None:
        return (traj_dir, f"error: {err}")

    imgs = []
    for frame_imgs in frames:
        images = [Image.open(p).convert("RGB") for p in frame_imgs]
        imgs.append(np.stack(images, axis=0))  # [5, H, W, 3]
    arr = np.array(imgs).reshape(-1, *imgs[0].shape[1:])  # [T*5, H, W, 3]，按实际尺寸
    pixel_values = processer.preprocess(arr, return_tensors="pt")["pixel_values"].to(
        dtype=torch.bfloat16
    )
    tmp_path = out_path + ".tmp"
    torch.save(pixel_values, tmp_path)
    os.replace(tmp_path, out_path)
    return (traj_dir, f"ok: {tuple(pixel_values.shape)}")


if __name__ == "__main__":
    # 本次补全：counting（ModularPark）+ prospective（全部 5 场景）。
    # SKIP_EXISTING=True 保证已完成任务（sequence/pea）重跑无损。
    RUNS = [
        ("ModularPark", "counting"),
    ] + [
        (scene, "prospective")
        for scene in [
            "BrushifyUrban",
            "LondonStreet",
            "ModernCityDowntown",
            "ModularPark",
            "NordicHarbour",
        ]
    ]
    for SCENE, TASK in RUNS:
        task_dir = os.path.join(DATASET_ROOT, SCENE, TASK)
        if not os.path.isdir(task_dir):
            print(f"[跳过] 数据集任务目录不存在: {task_dir}", file=sys.stderr)
            continue
        ep_dirs = [
            os.path.join(task_dir, n)
            for n in sorted(os.listdir(task_dir))
            if re.fullmatch(rf"{TASK}_\d{{4}}", n)
        ]
        print(f"{SCENE}/{TASK}: {len(ep_dirs)} episodes 待处理")
        with multiprocessing.Pool(WORKERS) as p:
            results = list(tqdm.tqdm(p.imap_unordered(worker, ep_dirs), total=len(ep_dirs)))

        stats = {"ok": 0, "skipped": 0, "error": 0}
        for traj_dir, msg in results:
            key = msg.split(":")[0]
            stats[key] = stats.get(key, 0) + 1
            if key == "error":
                print(f"[失败] {traj_dir}: {msg}", file=sys.stderr)
        print(f"\n[汇总] {SCENE}/{TASK}: {stats}", flush=True)
