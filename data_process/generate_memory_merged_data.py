#!/usr/bin/env python3
"""将 TravelUAV_memory 的 trajectory.json + 任务指令文件合并生成 merged_data.json，
并把 instruction_units 文件复制到 episode 目录（key_frame 训练所需）。

生成的 merged_data.json 与原始数据集 tools/generate_merged_json.py 的产出格式一致：
- trajectory：起始点相对坐标 [dx,dy,dz,Δpitch,Δroll,Δyaw]（坐标系变换逐字复刻原工具，
  含其 (pitch, roll, yaw) 传入 R.from_euler('xyz', ...) 的顺序怪癖——必须保持一致，
  否则训练端 rotation_matrix_from_vector 的重定向语义会错位）
- trajectory_raw / trajectory_raw_detailed：世界坐标状态字典。
  注意：原始格式 orientation 为四元数，此处为欧拉角 [r,p,y]（memory 数据源即欧拉角）；
  训练只读 trajectory，eval 端 env_uav 只用 trajectory_raw_detailed 的 length/position，
  若将来 eval 报错请先检查此处。
- image_feature_path / index / length / conversations 同原始布局。

用法：直接修改下方 6 个路径参数后运行：
    python data_process/generate_memory_merged_data.py
"""

import json
import os
import re
import sys

import numpy as np
from scipy.spatial.transform import Rotation as R

# ====== 6 个路径参数（按需修改，均针对新记忆数据集） ======
# SCENE = "ModularPark"  # 场景名称
# TASK = "sequence"  # 任务类型名称
DATASET_ROOT = "/data6/shared/TravelUAV_memory"  # 数据集路径
INSTRUCTION_ROOT = (
    "/data6/shared/TravelUAV_instructions/input"  # 任务指令路径（{task}/{scene}/{task}_{seq}.json）
)
CHECK_ROOT = "/data6/shared/TravelUAV_instructions/input_raw"  # 检查文件路径（{task}/{scene}/{task}_{seq}.json，status=="valid" 才处理）
UNITS_ROOT = "/data6/shared/TravelUAV_instructions/output"  # instruction_units 路径（{task}/{scene}/{task}_{seq}.json）
# =========================================================

SKIP_EXISTING = False  # 已有 merged_data.json 的 episode 跳过（重建数据时置 False 覆盖）！！！！！！！！！！！！


def euler_to_rotation_matrix(e):
    """与原工具一致：e = (pitch, roll, yaw)，'xyz' 顺序。"""
    return R.from_euler("xyz", e, degrees=False).as_matrix()


def world_rows_to_start_relative(traj_world):
    """[T, 6] 世界坐标 [x,y,z,r,p,y] → 起始点相对 [dx,dy,dz,Δpitch,Δroll,Δyaw]。

    逐字对应原工具 project_this_state2target_state_axis：
    delta_pos = rot.T @ (pos - pos0)，delta_eular = eular - eular0，
    其中 start_eular = (pitch0, roll0, yaw0)。
    """
    arr = np.asarray(traj_world, dtype=np.float64)
    assert arr.ndim == 2 and arr.shape[1] >= 6, f"trajectory 行格式异常: {arr.shape}"
    pos, rpy = arr[:, :3], arr[:, 3:6]
    start_eular = np.array([rpy[0, 1], rpy[0, 0], rpy[0, 2]])  # (pitch, roll, yaw)
    rot = euler_to_rotation_matrix(start_eular)
    delta_pos = (pos - pos[0:1]) @ rot  # (rot.T @ delta)^T 批量化
    delta_eular = rpy - rpy[0:1]
    # 原工具存储顺序：position + (Δpitch, Δroll, Δyaw)
    return np.concatenate([delta_pos, delta_eular[:, [1, 0, 2]]], axis=1).tolist()


def rows_to_state_dicts(traj_world):
    """世界坐标行 → 原始 trajectory_raw 的状态字典格式（orientation 用欧拉角）。"""
    return [
        {
            "position": [float(v) for v in row[:3]],
            "orientation": [float(v) for v in row[3:6]],
        }
        for row in traj_world
    ]


def extract_instruction(obj):
    """从指令文件内容提取指令文本：兼容 str / 常见字段名的 dict。"""
    if isinstance(obj, str) and obj.strip():
        return obj.strip()
    if isinstance(obj, dict):
        for k in ("instruction", "text", "value", "content", "description"):
            v = obj.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
        raise KeyError(f"指令文件中找不到指令文本字段，现有键: {list(obj.keys())}")
    raise TypeError(f"指令文件内容类型异常: {type(obj)}")


def enrich_units_with_traj_idx(units, mp_json_path, tag):
    """units 缺 traj_idx 时，按下标对位从 memory_points.json 注入（unit i ↔ mp i）。

    mp[0] 是起点（is_start，无 traj_idx）→ unit 0（起点描述单元）保持无 traj_idx，
    它不是关键帧，训练端 frame 匹配永远不会命中它，属正常。数量不一致时不注入
    （对位前提被破坏，强行注入会错标）。
    """
    if all(isinstance(u.get("traj_idx"), int) for u in units):
        return units  # 已带 traj_idx（生成器将来直接输出时），原样返回
    if not os.path.isfile(mp_json_path):
        print(f"[警告] {tag}: units 缺 traj_idx 且缺 memory_points.json，无法注入", file=sys.stderr)
        return units
    with open(mp_json_path, "r") as f:
        mps = json.load(f)
    if len(units) == len(mps):
        offset = 0  # 常规：unit i ↔ mp i（unit 0 = 起点描述，traj_idx=None）
    elif len(units) == len(mps) - 1 and mps[0].get("is_start"):
        offset = 1  # counting 的 units 生成器不输出起点单元：unit i ↔ mp[i+1]
    else:
        print(
            f"[警告] {tag}: units({len(units)}) 与 memory_points({len(mps)}) 数量不一致，"
            f"跳过注入（key_frame 标签将缺失）",
            file=sys.stderr,
        )
        return units
    for i, u in enumerate(units):
        if not isinstance(u.get("traj_idx"), int):
            u["traj_idx"] = mps[i + offset].get("traj_idx")  # 起点 mp 为 None
    return units


def validate_units(units, num_frames, tag):
    """instruction_units 的 key_frame 关键字段校验（只警告不中断）。

    unit 0 对应起点 memory point（is_start，无 traj_idx），合法豁免。
    """
    if not isinstance(units, list) or len(units) == 0:
        print(
            f"[警告] {tag}: instruction_units 非空列表缺失，key_frame 辅助监督将不可用",
            file=sys.stderr,
        )
        return
    for i, u in enumerate(units):
        if not isinstance(u.get("environment"), str) or not u["environment"].strip():
            print(
                f"[警告] {tag}: unit 缺 environment 字段（实际被 tokenize 的就是它）",
                file=sys.stderr,
            )
        ti = u.get("traj_idx")
        ok = isinstance(ti, int) and 0 <= ti < num_frames
        if not ok and i == 0:
            continue  # 起点单元无 traj_idx 属正常
        if not ok:
            print(
                f"[警告] {tag}: unit[{i}] traj_idx={ti!r} 非法（需 0 ≤ traj_idx < {num_frames}，"
                f"0-based merged_data 行坐标），key_frame 标签将错位",
                file=sys.stderr,
            )


def main():
    task_dir = os.path.join(DATASET_ROOT, SCENE, TASK)
    if not os.path.isdir(task_dir):
        print(f"[跳过] {SCENE}/{TASK}: 数据集任务目录不存在", file=sys.stderr)
        return

    ep_names = sorted(n for n in os.listdir(task_dir) if re.fullmatch(rf"{TASK}_\d{{4}}", n))
    stats = {"valid": 0, "invalid_status": 0, "missing": 0, "skipped_existing": 0}
    preview_done = False

    for name in ep_names:
        tag = f"{SCENE}/{TASK}/{name}"
        traj_path = os.path.join(task_dir, name, "trajectory", "trajectory.json")
        instr_path = os.path.join(INSTRUCTION_ROOT, TASK, SCENE, f"{name}.json")
        check_path = os.path.join(CHECK_ROOT, TASK, SCENE, f"{name}.json")
        units_src = os.path.join(UNITS_ROOT, TASK, SCENE, f"{name}.json")
        ep_dir = os.path.join(task_dir, name)
        merged_out = os.path.join(ep_dir, "merged_data.json")

        for p, what in [(traj_path, "trajectory"), (check_path, "检查文件")]:
            if not os.path.isfile(p):
                print(f"[跳过] {tag}: 缺{what}", file=sys.stderr)
                stats["missing"] += 1
                break
        else:
            with open(check_path, "r") as f:
                check = json.load(f)
            if check.get("status") != "valid":
                stats["invalid_status"] += 1
                continue

            if SKIP_EXISTING and os.path.isfile(merged_out):
                stats["skipped_existing"] += 1
                continue

            try:
                with open(traj_path, "r") as f:
                    traj_world = json.load(f)
                with open(instr_path, "r") as f:
                    instruction = extract_instruction(json.load(f))
            except FileNotFoundError as e:
                print(f"[跳过] {tag}: 缺指令文件 {e.filename}", file=sys.stderr)
                stats["missing"] += 1
                continue
            if len(traj_world) == 0:
                print(f"[跳过] {tag}: trajectory 为空", file=sys.stderr)
                stats["missing"] += 1
                continue

            merged = {
                "trajectory": world_rows_to_start_relative(traj_world),
                "trajectory_raw": rows_to_state_dicts(traj_world),
                "trajectory_raw_detailed": rows_to_state_dicts(traj_world),
                "image_feature_path": os.path.join(ep_dir, "rgb_imgs.tensor"),
                "index": list(range(len(traj_world))),
                "length": len(traj_world),
                "conversations": [
                    {"from": "human", "value": "<image>\n" + instruction},
                    {"from": "gpt", "value": ""},
                ],
            }
            with open(merged_out, "w") as f:
                json.dump(merged, f)
            stats["valid"] += 1

            # instruction_units 复制 + traj_idx 注入 + 校验（缺失只警告，不阻塞 merged_data）
            if os.path.isfile(units_src):
                with open(units_src, "r") as f:
                    units = json.load(f)
                units = enrich_units_with_traj_idx(
                    units,
                    os.path.join(ep_dir, "memory_points", "memory_points.json"),
                    tag,
                )
                with open(os.path.join(ep_dir, "instruction_units.json"), "w") as f:
                    json.dump(units, f, ensure_ascii=False)
                validate_units(units, len(traj_world), tag)
            else:
                print(f"[警告] {tag}: 缺 instruction_units 文件，未复制", file=sys.stderr)

            if not preview_done:
                print(f"[示例] {tag} 指令: {instruction[:150]}...")
                print(f"[示例] {tag} trajectory[0] (应为全零): {merged['trajectory'][0]}")
                print(
                    f"[示例] {tag} trajectory[-1]: {[round(v, 2) for v in merged['trajectory'][-1]]}"
                )
                preview_done = True

    print(f"\n[汇总] {SCENE}/{TASK}: 共 {len(ep_names)} 条 → {stats}")


if __name__ == "__main__":
    for SCENE in [
        "ModularPark",
        "BrushifyUrban",
        "LondonStreet",
        "ModernCityDowntown",
        "NordicHarbour",
    ]:
        # 本次补全：counting（旧 69 条之外的 131 条）+ prospective（全新 492 条）。
        # sequence/pea 已完备，不重跑（SKIP_EXISTING=False 会整表重写，无谓 churn）。
        for TASK in ["counting", "prospective"]:
            main()
