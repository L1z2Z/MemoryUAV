"""
TravelUAV_memory 记忆基准的过程性评测指标（独立于旧 metric.sh 的 NE/SR/OSR/SPL）。

指标定义（半径 R：主 5m、附 10m 敏感性；碰撞/超时 episode 计 0 分不剔除）：
- RMPR（ Reached Memory Point Ratio）= LIS(按时间序首次进入半径的 mp 编号序列) / K。
  捕捉"按有效顺序到达记忆点"的比例；重复进入只记首次。
- OOR（乱序率）= (去重到达数 - LIS) / K：绕圈重访/乱序浪费的诊断量。
- CE（Counting Error，counting 任务）：停止位置落在某 landmark 半径内时
  CE = |所在编号 - 目标编号|；否则 CE = CE_max(=10)。同时输出 MAE、符号化均值、
  完全正确率。目标编号从指令文本数字解析。
- SRR（PEA）：回访目标 = GT 轨迹末点（任务语义：先按序到访 mp1..mpK，再返回指令
  描述的某个中途 mp——GT 路径为 1..K→…→该点，末点即回访点）。SRR = eval 飞行路径
  **最后一个记录点**是否落在回访点半径内。
- final_dist（PEA）：仅统计未成功回访的 episode（成功回访记 0）。
- nDTW：飞行路径 vs GT 轨迹的规整相似度（标准 VLN 指标，稠密几何锚）。

输入：eval 结果目录（每 episode 一个子目录，log/*.json 含逐 sub-frame 位置）
     + 数据集根目录（merged_data.json / instruction_units.json）。
用法：见 scripts/memory_metric.sh。
"""
import argparse
import glob
import json
import os
import re

import numpy as np

CE_MAX = 10


# ---------------- 通用工具 ----------------

def load_flown_path(episode_dir):
    """eval 结果目录 → 飞行位置序列 [T, 3]（按 sub-frame 时间序）"""
    logs = sorted(glob.glob(os.path.join(episode_dir, "log", "*.json")))
    if not logs:
        return None
    positions = []
    for p in logs:
        with open(p) as f:
            d = json.load(f)
        positions.append(d["sensors"]["state"]["position"])
    return np.array(positions)


def load_gt(episode_dir):
    """从结果目录的 ori_info.json 找回原始 episode 路径，读 GT 三件套"""
    ori_info = os.path.join(episode_dir, "ori_info.json")
    if not os.path.exists(ori_info):
        return None
    with open(ori_info) as f:
        ori_dir = json.load(f)["ori_traj_dir"]
    merged = json.load(open(os.path.join(ori_dir, "merged_data.json")))
    units_path = os.path.join(ori_dir, "instruction_units.json")
    units = json.load(open(units_path)) if os.path.exists(units_path) else None
    return {
        "traj": np.array([p["position"] for p in merged["trajectory_raw_detailed"]]),
        "instruction": merged["conversations"][0]["value"],
        "units": units,
        "ori_dir": ori_dir,
    }


def mp_positions(gt):
    """记忆点位置（按 unit 顺序）与编号：units 中带 traj_idx 的单元"""
    if not gt["units"]:
        return None, 0
    rows = [u["traj_idx"] for u in gt["units"] if u.get("traj_idx") is not None]
    traj = gt["traj"]
    mps = [traj[r] for r in rows if r < len(traj)]
    return np.array(mps) if mps else None, len(mps)


def longest_increasing_subsequence(seq):
    """O(n log n) LIS 长度（严格递增）"""
    import bisect
    tails = []
    for x in seq:
        i = bisect.bisect_left(tails, x)
        if i == len(tails):
            tails.append(x)
        else:
            tails[i] = x
    return len(tails)


def visit_order(flown, mps, radius):
    """按时间序记录首次进入各 mp 半径的 mp 编号序列（0-based，重复只记首次）"""
    if flown is None or mps is None or len(mps) == 0:
        return []
    d = np.linalg.norm(flown[:, None, :] - mps[None, :, :], axis=-1)  # [T, K]
    reached = d.min(axis=0) < radius  # 各 mp 是否曾被进入半径
    order = []
    for k in range(len(mps)):
        if reached[k]:
            t = int(np.argmin(d[:, k] < radius))  # 首次进入时刻
            order.append((t, k))
    order.sort()
    return [k for _, k in order]


def ndtw(flown, gt_traj, penalty=0.001):
    """标准 nDTW（0~1，越大越好）。路径较稠密，先等距降采样到 ~200 点加速。"""
    def downsample(p, n=200):
        if len(p) <= n:
            return p
        idx = np.linspace(0, len(p) - 1, n).astype(int)
        return p[idx]

    a, b = downsample(flown), downsample(gt_traj)
    D = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    # DTW 累积（Euclidean 原 paper 变体）
    acc = np.full_like(D, np.inf)
    acc[0, 0] = D[0, 0]
    for i in range(len(a)):
        for j in range(len(b)):
            if i == 0 and j == 0:
                continue
            prev = np.inf
            if i > 0:
                prev = min(prev, acc[i - 1, j])
            if j > 0:
                prev = min(prev, acc[i, j - 1])
            if i > 0 and j > 0:
                prev = min(prev, acc[i - 1, j - 1])
            acc[i, j] = D[i, j] + prev
    dtw = acc[-1, -1]
    nd = np.exp(-penalty * dtw / len(b))
    return float(nd)


# ---------------- 各任务指标 ----------------

def metrics_sequence(flown, gt, radius):
    mps, K = mp_positions(gt)
    if K == 0:
        return None
    order = visit_order(flown, mps, radius)
    lis = longest_increasing_subsequence(order)
    return {
        "RMPR": lis / K,
        "reached": len(order) / K,
        "OOR": (len(order) - lis) / K,
        "nDTW": ndtw(flown, gt["traj"]),
    }


def parse_counting_target(instruction):
    """从指令文本解析目标 landmark 序号（第一个独立数字，1-based）"""
    nums = re.findall(r"\d+", instruction)
    return int(nums[0]) if nums else None


def metrics_counting(flown, gt, radius):
    """停止位置 = 飞行路径末点（静止终止/maxWaypoints/碰撞后均为最后记录位置）"""
    mps, K = mp_positions(gt)
    if K == 0:
        return None
    target = parse_counting_target(gt["instruction"])
    if target is None:
        return None
    stop = flown[-1]
    d = np.linalg.norm(mps - stop, axis=-1)
    k = int(np.argmin(d))
    if d[k] < radius:
        ce = abs(k + 1 - target)
    else:
        ce = CE_MAX
    return {"CE": ce, "signed": (k + 1 - target) if d[k] < radius else CE_MAX,
            "exact": float(ce == 0)}


def metrics_pea(flown, gt, radius):
    """回访目标 = GT 轨迹末点（= 指令描述的中途记忆点）。

    SRR：飞行路径最后一个记录点是否落在回访点半径内。
    final_dist：成功回访记 0（只在失败项上体现距离，避免与成功率混淆）。"""
    target = gt["traj"][-1]
    d_final = float(np.linalg.norm(flown[-1] - target))
    success = d_final < radius
    return {
        "SRR": float(success),
        "final_dist": 0.0 if success else d_final,
    }


TASK_METRICS = {
    "sequence": metrics_sequence,
    "counting": metrics_counting,
    "position_env_action": metrics_pea,
    "prospective": metrics_pea,  # 占位：任务落地后换 TAR/IE
}


# ---------------- 主流程 ----------------

def evaluate(eval_dir, task, radii=(5.0, 10.0)):
    ep_dirs = sorted(
        d for d in glob.glob(os.path.join(eval_dir, "*")) if os.path.isdir(d)
    )
    # 去重：同一 episode 可能以 sequence_X / oracle_sequence_X / success_sequence_X
    # 多种前缀被重复保存（历史 wrap bug / 多次重跑），只保留最新一次
    by_name = {}
    for d in ep_dirs:
        key = os.path.basename(d).replace("success_", "").replace("oracle_", "")
        if key not in by_name or os.path.getmtime(d) > os.path.getmtime(by_name[key]):
            by_name[key] = d
    ep_dirs = sorted(by_name.values())
    fn = TASK_METRICS[task]
    reports = {}
    for radius in radii:
        rows = []
        for ed in ep_dirs:
            flown = load_flown_path(ed)
            gt = load_gt(ed)
            if flown is None or gt is None:
                continue
            m = fn(flown, gt, radius)
            if m is not None:
                rows.append(m)
        reports[radius] = rows
    return reports


def summarize(rows):
    if not rows:
        return {}
    out = {}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        out[f"{k}_mean"] = float(np.mean(vals))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_dir", required=True, help="eval 结果目录")
    parser.add_argument("--task", required=True,
                        choices=["sequence", "counting", "position_env_action", "prospective"])
    args = parser.parse_args()

    reports = evaluate(args.eval_dir, args.task)
    n = len(reports[5.0])
    print(f"\n===== 记忆指标 | task={args.task} | {args.eval_dir} =====")
    print(f"episodes: {n}（碰撞/超时计 0 分不剔除）")
    for radius, rows in reports.items():
        s = summarize(rows)
        pretty = "  ".join(f"{k}={v:.3f}" for k, v in s.items())
        print(f"[R={radius:g}m] {pretty}")
    print("（RMPR=有序到达比例(LIS/K) OOR=乱序率 nDTW=轨迹相似 BRD=最近回访距离")
    print("  SRR=回访成功率 CE=计数误差(signed=符号化) exact=计数全对率）")


if __name__ == "__main__":
    main()
