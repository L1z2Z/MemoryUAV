"""
TravelUAV_memory 记忆基准的过程性评测指标（独立于旧 metric.sh 的 NE/SR/OSR/SPL）。

指标定义（半径 R：主 20m、附 15m 敏感性；碰撞/超时 episode 计 0 分不剔除）：
- RMPR（ Reached Memory Point Ratio）= LIS(按时间序的 mp 访问事件序列) / K。
  访问事件含重复访问：进入半径后又出了"半径+MP_REVISIT_HYSTERESIS(3m)"
  的范围、再次进入半径即多记一次（滞回带防边缘抖动刷假重复）。LIS 为严格
  递增，同一 mp 最多贡献 1，重复访问可"补救"时序（如 1→0→1 中 0→1 有效）。
- OOR = (去重后到达的 mp 数 - LIS) / K = reached - RMPR：乱序抵达且后续从未
  按正确顺序抵达（被补救）的 mp 比例。GT 中同一 mp 被多次访问会有多个 id，
  抵达该位置时各 id 同时触发；沿 GT 飞行也常顺路先经过靠后 mp——这些事件
  只要后续在正确顺序位置再次抵达即被补救，不计 OOR（完全按 GT 飞行 OOR≡0）。
- reached = 去重后到达过的 mp 比例（≤1）；恒有 OOR + RMPR = reached。
- CE（Counting Error，counting 任务）：停止位置落在某 landmark 半径内时
  CE = |所在编号 - 目标编号|；否则 CE = CE_max(=10)。同时输出 MAE、符号化均值、
  完全正确率、仅失败 ep 的 CE_fail / signed_fail（成功 ep 的 CE 恒 0 会把 MAE
  拉向 0——CE_mean = exact率×0 + (1−exact率)×失败CE均值，频率与严重度混在
  一起；CE_fail 分离"失败时的严重程度"，失败 ep = exact=0，含非法停止的
  CE_MAX；signed_fail 同口径——正=停在目标前(少数了)、负=停过目标(多数了)）。
  目标编号从指令文本数字解析。counting/prospective/PEA 的末点计分
  均要求合法停止（见下条）。
- 停止合法性（LEGAL_STOP_REQUIRED）：stuck-kill/碰撞/超时被 harness 切断的
  末点不是模型的停止决策，不参与计分（counting 记 CE_max；prospective 记 FR
  不记 SR；PEA 不记 SRR/回访成功）。合法停止 = 末 25 个 sub-frame 位置包围盒
  对角线 < 2.0m（与 eval 侧 stationary-stop 同参重算）。
- SRR/final_dist（PEA）有两套定义，由模块级开关 PEA_METRIC_MODE 显式切换
  （定义处见 metrics_pea_legacy / metrics_pea_strict），两套均附带 RMPR：
  * legacy：SRR = 末点是否落在回访点（GT 轨迹末点）半径内；final_dist 全部
    episode 参与，成功回访记 0、失败记真实距离。
  * strict：SRR = 真回访率——进入回访点 PEA_REVISIT_ENTER 内、又离开
    PEA_REVISIT_LEAVE 外、最后一个轨迹点落在 PEA_REVISIT_REENTER 内
    （回访点 = GT 轨迹末点；三个阈值与 R 无关，只输出 R=ENTER 一行）；
    final_dist 只统计"进入过 ENTER 又离开过 LEAVE"的 ep，末点仍在 REENTER
    内记 0、否则记真实距离，其余 ep 记 None 不进均值（早期夭折 ep 的距离
    只反映飞行长度、不反映回访质量）；该过滤的有效样本占比单独输出
    revisit_ratio = final_dist 有效样本数 / 总 ep 数。
- SR/FR/NT（prospective）：任务终点 = GT 轨迹（trajectory.json）末点，
  与返航段（trajectory_raw.json 多出的尾部）无关。三分类互斥完备（均值和恒
  为 1）：SR = 末点在终点半径内结束任务；FR = 曾进入终点半径但最终未在半径
  内结束；NT（未触发率）= 从未进入过终点半径。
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
    """记忆点位置（按 unit 顺序）与编号。优先用 traj_idx 落到 GT 轨迹；无
    traj_idx 的 unit（如 counting K>N 数据里 GT 轨迹之外的 landmark）回退其
    自带 position 字段（须与轨迹同坐标系）。"""
    if not gt["units"]:
        return None, 0
    traj = gt["traj"]
    mps = []
    for u in gt["units"]:
        if u.get("traj_idx") is not None and u["traj_idx"] < len(traj):
            mps.append(traj[u["traj_idx"]])
        else:
            pos = u.get("position")
            # 非 mp 的普通指令段 position 为空列表 []，必须挡掉，只接受 3 元数值坐标
            if isinstance(pos, (list, tuple)) and len(pos) == 3:
                mps.append(np.asarray(pos, dtype=float))
    return (np.array(mps) if mps else None), len(mps)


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


# mp 重复访问判定的滞回带宽度：进入半径后又出了"半径+此值"的范围、再次进入半径，
# 才算一次重复访问（防止在半径边缘抖动刷出大量假重复）
MP_REVISIT_HYSTERESIS = 3.0

# ---- 停止合法性（2026-09-26 counting 0.947 定罪后引入）----
# 旧口径把飞行路径末点无条件当"停止位置"计分，但 stuck-kill（距 GT 终点连续
# 10 个高层 action 上升→强制 done，closeloop_util.py）切断时模型仍在以巡航速度
# 移动：末点是 harness 的切割点（恒在越过目标 +18~21m 处）而非模型的停止决策，
# R=20 恰好吞掉这段滞后 → "沿路直飞永不停"也能拿 exact=1（实测 18/19）。
# 合法停止 = 模型自身静止终止：末 STATIONARY_WINDOW 个 sub-frame 位置包围盒
# 对角线 < STATIONARY_MOVE_THRESH，与 eval 侧 stationary-stop 同参
# （src/common/param.py 默认值 25 / 2.0）从日志位置序列重算复核。
# LEGAL_STOP_REQUIRED=False 可复现旧口径（比较历史数字时用）。
LEGAL_STOP_REQUIRED = True
STATIONARY_WINDOW = 25
STATIONARY_MOVE_THRESH = 2.0


def legal_stop(flown):
    """末点是否为模型自身发起的停止（静止终止重算）；开关关闭时恒 True。"""
    if not LEGAL_STOP_REQUIRED:
        return True
    if flown is None or len(flown) < STATIONARY_WINDOW:
        return False  # 不足一个静止窗口 → 不可能是模型停下的
    pts = flown[-STATIONARY_WINDOW:]
    return float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))) < STATIONARY_MOVE_THRESH


def visit_order(flown, mps, radius):
    """按时间序记录各 mp 的访问事件序列（0-based mp 编号，同一 mp 可重复出现）。

    一次"访问" = 进入 mp 半径。同一 mp 的重复访问 = 进入半径后又出了
    "半径+MP_REVISIT_HYSTERESIS"的范围、之后再次进入半径（滞回带外的往返
    才算真重复）。每个访问事件取该次进入的首个时刻。
    实现：进入沿（inside 的上升沿）为候选访问；一条进入沿要计为重复访问，
    需在其与上一次已计访问之间存在离开沿（outside 的上升沿）。"""
    if flown is None or mps is None or len(mps) == 0:
        return []
    d = np.linalg.norm(flown[:, None, :] - mps[None, :, :], axis=-1)  # [T, K]
    exit_thr = radius + MP_REVISIT_HYSTERESIS
    order = []
    for k in range(len(mps)):
        inside = d[:, k] < radius
        outside = d[:, k] > exit_thr

        def rising_edges(mask):
            # 上升沿：t 时刻 True 且 t-1 时刻 False（t=0 为 True 也算，即首帧已在半径内）。
            # 首次进入时刻必须取首个 True（argmin 找的是首个 False，几乎恒为 t=0，
            # 会把序列变成恒升序 → RMPR≡reached、OOR≡0，曾长期未被发现）
            return np.flatnonzero(mask & ~np.concatenate(([False], mask[:-1])))

        ins_edges = rising_edges(inside)
        out_edges = rising_edges(outside)
        visits = []
        for t in ins_edges:
            if not visits:
                visits.append(int(t))  # 首次进入
            elif ((out_edges > visits[-1]) & (out_edges < t)).any():
                visits.append(int(t))  # 上次访问后离开过滞回带外 → 重复访问
        order.extend((t, k) for t in visits)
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
    order = visit_order(flown, mps, radius)  # 含重复访问事件
    lis = longest_increasing_subsequence(order)
    reached_k = len(set(order))  # 去重：实际到达过的 mp 数
    return {
        "RMPR": lis / K,  # 严格递增 LIS：同一 mp 最多贡献 1，重复访问可"补救"时序
        "reached": reached_k / K,  # 去重：到达过的 mp 比例（≤1）
        # OOR 对事件序列去重后计：重复访问事件只用于 LIS 补救，不再重复扣 OOR。
        # 只数"乱序抵达且后续从未按正确顺序抵达"的 mp——多 id 同位 mp / 顺路
        # 先过靠后 mp 会在正确顺序位置再次触发而被补救 → 按 GT 飞行时 OOR≡0
        "OOR": (reached_k - lis) / K,  # = reached - RMPR ≥ 0
        "nDTW": ndtw(flown, gt["traj"]),
    }


def parse_counting_target(instruction):
    """从指令文本解析目标 landmark 序号（第一个独立数字，1-based）"""
    nums = re.findall(r"\d+", instruction)
    return int(nums[0]) if nums else None


def metrics_counting(flown, gt, radius):
    """停止位置 = 飞行路径末点，但仅当它是合法停止（模型自身静止终止，legal_stop
    重算）才计分；stuck-kill/碰撞/超时被切断的末点不是停止决策，一律 CE=CE_MAX。
    legal_stop 字段 = 该 ep 是否合法停止（0/1），均值即全集合法停止率。"""
    mps, K = mp_positions(gt)
    if K == 0:
        return None
    target = parse_counting_target(gt["instruction"])
    if target is None:
        return None
    if not legal_stop(flown):
        # *_fail 无条件进失败池（exact=0）；成功 ep 的 *_fail 记 None 不进均值
        return {
            "CE": CE_MAX,
            "CE_fail": CE_MAX,
            "signed": CE_MAX,
            "signed_fail": CE_MAX,
            "exact": 0.0,
            "legal_stop": 0.0,
        }
    stop = flown[-1]
    d = np.linalg.norm(mps - stop, axis=-1)
    k = int(np.argmin(d))
    if d[k] < radius:
        ce = abs(k + 1 - target)
        signed = target - (k + 1)
    else:
        ce = CE_MAX
        signed = CE_MAX
    return {
        "CE": ce,
        "CE_fail": ce if ce != 0 else None,
        "signed": signed,
        "signed_fail": signed if ce != 0 else None,
        "exact": float(ce == 0),
        "legal_stop": 1.0,
    }


# ---------------- PEA：SRR/final_dist 两套定义（改 PEA_METRIC_MODE 切换） ----------------

PEA_METRIC_MODE = "strict"  # "legacy" | "strict"


def rmpr(flown, gt, radius):
    """RMPR = LIS(按时间序首次进入半径的 mp 编号序列) / K；无记忆点标注时返回 None。"""
    mps, K = mp_positions(gt)
    if K == 0:
        return None
    order = visit_order(flown, mps, radius)
    return longest_increasing_subsequence(order) / K


def metrics_pea_legacy(flown, gt, radius):
    """旧版（legacy）：回访目标 = GT 轨迹末点。

    SRR = 飞行路径最后一个记录点是否落在回访点半径内。
    final_dist = 全部 episode 参与均值：成功回访记 0，未成功记到回访点的真实距离。
    RMPR = 过程指标（有序到达记忆点比例），无 units 标注的 ep 记 None。"""
    target = gt["traj"][-1]
    d_final = float(np.linalg.norm(flown[-1] - target))
    success = d_final < radius and legal_stop(flown)
    return {
        "SRR": float(success),
        "final_dist": 0.0 if success else d_final,
        "RMPR": rmpr(flown, gt, radius),
    }


# strict 回访判定"进 X → 出 Y → 再进 Z"的三个阈值（与 R 无关，按需在此修改）
PEA_REVISIT_ENTER = 15.0  # 第一次进入回访点半径
PEA_REVISIT_LEAVE = 18.0  # 进入后又"离开"的判定半径
PEA_REVISIT_REENTER = 20.0  # 离开之后再次回到回访点半径


def _revisit_flags(flown, gt):
    """对回访点（GT 轨迹末点）检测"到过又离开过"(entered_left) 与 "离开后停在回访点附近"(returned)。

    entered_left：存在 t1<t2，d(t1)<ENTER 且 d(t2)>LEAVE；
    returned：末点（最后一个轨迹点）d[-1]<REENTER。
    起点即在 ENTER 内视为已进入（PEA 回访点可在起步附近，"离开再回来"即回访）。
    returned 额外要求合法停止（legal_stop）：被 harness 切断在 REENTER 内不算
    真回访——那只是切割点恰好落在了半径里。"""
    target = gt["traj"][-1]
    d = np.linalg.norm(flown - target, axis=-1)
    inside = d < PEA_REVISIT_ENTER
    outside = d > PEA_REVISIT_LEAVE
    if not inside.any():
        return False, False
    t1 = int(np.argmax(inside))  # 首次进入时刻
    out_after = np.nonzero(outside[t1:])[0]
    if len(out_after) == 0:
        return False, False  # 进过但从未离开过
    returned = bool(d[-1] < PEA_REVISIT_REENTER) and legal_stop(flown)
    return True, returned


def metrics_pea_strict(flown, gt, radius):
    """新版（strict）：回访点 = GT 轨迹末点，判定阈值 = PEA_REVISIT_ENTER/LEAVE/REENTER
    三个模块级参数（数值见常量定义处，与 R 无关）。

    SRR = 真回访：进入回访点 ENTER 内、又离开 LEAVE 外、最后一个轨迹点落在
    REENTER 内（要求最终停在回访点附近）。
    final_dist：只统计"进入过 ENTER 又离开过 LEAVE"的 ep（至少完成过一次出发-
    返程结构的 ep）；末点仍在 REENTER 内记 0，否则记末点到回访点的真实距离；
    其余 ep 记 None 不进均值（早期夭折 ep 的距离只反映飞行长度、不反映回访质量）。
    RMPR：单集过程指标（有序到达记忆点比例，含重复访问），无 units 标注时记 None。"""
    entered_left, returned = _revisit_flags(flown, gt)
    target = gt["traj"][-1]
    d_final = float(np.linalg.norm(flown[-1] - target))
    in_reenter = d_final < PEA_REVISIT_REENTER and legal_stop(flown)
    return {
        "SRR": float(returned),
        "final_dist": (0.0 if in_reenter else d_final) if entered_left else None,
        "RMPR": rmpr(flown, gt, radius),
    }


def metrics_pea(flown, gt, radius):
    """按 PEA_METRIC_MODE 分发到 legacy / strict 两套定义之一。"""
    fn = metrics_pea_legacy if PEA_METRIC_MODE == "legacy" else metrics_pea_strict
    return fn(flown, gt, radius)


def metrics_prospective(flown, gt, radius):
    """prospective：任务终点 = GT 轨迹（trajectory.json）末点，与返航段无关。

    三分类（每 ep 三者恰居其一，均值即三种比率，和恒为 1）：
    SR（成功率）= 末点落在终点半径内、且是模型自身静止终止（合法停止）；
    FR（失败率）= 曾进入过终点半径，但最终未以合法停止落在半径内
    （含 stuck-kill/碰撞/超时被切断——harness 切割点不算"结束任务"）；
    NT（未触发率）= 从未进入过终点半径。"""
    target = gt["traj"][-1]
    d = np.linalg.norm(flown - target, axis=-1)
    entered = bool((d < radius).any())
    ended = bool(d[-1] < radius) and legal_stop(flown)
    return {
        "SR": float(ended),
        "FR": float(entered and not ended),
        "NT": float(not entered),
    }


TASK_METRICS = {
    "sequence": metrics_sequence,
    "counting": metrics_counting,
    "position_env_action": metrics_pea,
    "prospective": metrics_prospective,
}


# ---------------- 主流程 ----------------


def evaluate(eval_dir, task, radii=(20.0, 15.0)):
    if task == "position_env_action" and PEA_METRIC_MODE == "strict":
        # strict 的回访判定阈值 ENTER/LEAVE/REENTER 与 R 无关，双半径只会打印
        # 两行完全相同的结果，只保留 R=ENTER 一行
        radii = (PEA_REVISIT_ENTER,)
    ep_dirs = sorted(d for d in glob.glob(os.path.join(eval_dir, "*")) if os.path.isdir(d))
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
        vals = [r[k] for r in rows if r[k] is not None]
        if len(vals) < len(rows):
            out[f"{k}_n"] = len(vals)  # 有效样本数（None 被过滤的 ep 不计入）
        if vals:
            out[f"{k}_mean"] = float(np.mean(vals))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_dir", required=True, help="eval 结果目录")
    parser.add_argument(
        "--task",
        required=True,
        choices=["sequence", "counting", "position_env_action", "prospective"],
    )
    args = parser.parse_args()

    reports = evaluate(args.eval_dir, args.task)
    n = len(next(iter(reports.values())))
    pea_mode = f" | PEA={PEA_METRIC_MODE}" if args.task == "position_env_action" else ""
    print(f"\n===== 记忆指标 | task={args.task}{pea_mode} | {args.eval_dir} =====")
    print(f"episodes: {n}（碰撞/超时计 0 分不剔除）")
    for radius, rows in reports.items():
        s = summarize(rows)
        if args.task == "position_env_action" and PEA_METRIC_MODE == "strict":
            # final_dist_n（有效样本数）改报为 revisit_ratio = final_dist 有效样本数 / 总 ep 数
            s.pop("final_dist_n", None)
            s["revisit_ratio"] = (
                sum(r["final_dist"] is not None for r in rows) / len(rows) if rows else 0.0
            )
        pretty = "  ".join(
            f"{k}={int(v)}" if k.endswith("_n") else f"{k}={v:.3f}" for k, v in s.items()
        )
        print(f"[R={radius:g}m] {pretty}")
    legend = {
        "sequence": "RMPR=有序到达比例(LIS/K) reached=去重到达比例 OOR=乱序且未被补救mp比例(=reached-RMPR) nDTW=轨迹相似",
        "counting": "CE=计数误差 signed=符号化误差 exact=计数全对率 legal_stop=合法停止率(模型自身静止终止) CE_fail=仅失败ep(exact=0)的CE signed_fail=仅失败ep的符号化误差(正=停在目标前)",
        "prospective": "SR=终点半径内结束 FR=曾入终点半径但未在内结束 NT=未触发率(从未进入终点半径)",
        "position_env_action": (
            "SRR=回访成功率(物理末点入半径) RMPR=有序到达比例(LIS/K)"
            # if PEA_METRIC_MODE == "legacy"
            # else f"SRR=真回访率(入{PEA_REVISIT_ENTER:g}m→离{PEA_REVISIT_LEAVE:g}m→末点入{PEA_REVISIT_REENTER:g}m) revisit_ratio=形成出发-返程结构的ep占比 final_dist=仅此类ep的末点距离(在{PEA_REVISIT_REENTER:g}m内记0) RMPR=有序到达比例(LIS/K)"
        ),
    }[args.task]
    print(f"（{legend} _n=过滤后有效样本数）")


if __name__ == "__main__":
    main()
