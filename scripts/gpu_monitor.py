#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
gpu_monitor —— 等卡启动工具

轮询检查 GPU 空闲显存，当候选卡中出现 >= N 张单卡空闲显存 >= x MiB 时：

  1. 从满足条件的卡里选出 N 张
     （优先空闲显存大的，平局取编号小的）；

  2. 改写目标脚本里的显卡编号设置：
       --include localhost:0,1,2
     或
       CUDA_VISIBLE_DEVICES=0,1,2

  3. 在当前终端 / tmux pane 中启动目标脚本；

  4. 使用目标脚本直接替换 gpu_monitor 进程，
     因此训练输出会直接显示在当前 tmux pane 中。

原脚本会备份为：
    <script>.gpu_monitor.bak

备份仅在第一次运行时创建，始终保留最初始版本。

用法：

    python scripts/gpu_monitor

或：

    chmod +x scripts/gpu_monitor
    ./scripts/gpu_monitor

建议在需要的 conda 环境中启动，
目标训练脚本会继承当前环境变量。
"""

import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime

# ================================ 配置区 ================================

# 1. 需要运行的脚本路径
#    .sh 使用 bash 启动
#    .py 使用当前 Python 启动
SCRIPT_PATH = (
    "/home/hhl/TravelUAV/TravelUAV/Model/LLaMA-UAV/" "scripts/llm/blind/train_B2_counting_blind.sh"
)

# 脚本启动参数
# 例如：
# SCRIPT_ARGS = "--run_type eval --name xxx"
SCRIPT_ARGS = ""


# 2. 候选显卡编号
#    触发时只从这些 GPU 中选择
CANDIDATE_GPUS = [0, 1, 2, 3, 4, 5, 6, 7]


# 3. 单卡需要的最低空闲显存
#    单位：MiB
FREE_MEM_NEEDED_MB = 22000


# 4. 需要的 GPU 数量
NUM_GPUS_NEEDED = 8


# 5. GPU 状态轮询间隔
#    单位：秒
POLL_INTERVAL_S = 30


# 6. 启动训练脚本时的工作目录
#
# 当前 gpu_monitor 假设位于：
#   <repo>/scripts/gpu_monitor
#
# 因此向上两级得到仓库根目录：
#   <repo>
#
# 如果实际目录结构不同，可直接写绝对路径。
LAUNCH_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ======================================================================


# 匹配 GPU 编号列表：
#
#   0
#   0,1
#   0, 1, 2
#
# 只匹配数字、逗号、空格和 tab。
GPU_LIST_RE = r"[0-9]+(?:[ \t]*,[ \t]*[0-9]+)*"


def log(msg):
    """带时间戳打印日志。"""
    print(
        f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}",
        flush=True,
    )


def query_gpu_free():
    """
    查询所有 GPU 的空闲显存。

    返回：
        {
            GPU编号: 空闲显存MiB,
            ...
        }
    """

    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
        )

        out = result.stdout.strip()

    except Exception as e:
        sys.exit(f"[gpu_monitor] 调用 nvidia-smi 失败：{e}")

    free = {}

    for line in out.splitlines():
        idx, mem = line.split(",")

        idx = int(idx.strip())
        mem = int(mem.strip())

        free[idx] = mem

    return free


def pick_gpus(free):
    """
    从候选 GPU 中选择 NUM_GPUS_NEEDED 张卡。

    条件：
        空闲显存 >= FREE_MEM_NEEDED_MB

    选择策略：
        1. 优先空闲显存更多的 GPU
        2. 如果显存相同，优先编号较小的 GPU

    最终返回时按 GPU 编号升序排列，
    方便写入训练脚本。

    如果满足条件的 GPU 数不足，返回 None。
    """

    available = [gpu for gpu in CANDIDATE_GPUS if free.get(gpu, 0) >= FREE_MEM_NEEDED_MB]

    if len(available) < NUM_GPUS_NEEDED:
        return None

    # 空闲显存从大到小
    # 显存相同时 GPU 编号从小到大
    available.sort(key=lambda gpu: (-free[gpu], gpu))

    chosen = available[:NUM_GPUS_NEEDED]

    # 写进脚本时按照 GPU 编号排序
    return sorted(chosen)


def rewrite_script(script_path, gpu_ids):
    """
    将目标脚本中的 GPU 编号替换成 gpu_ids。

    支持两种形式：

        --include localhost:0,1,2

    和：

        CUDA_VISIBLE_DEVICES=0,1,2

        CUDA_VISIBLE_DEVICES="0,1,2"

        CUDA_VISIBLE_DEVICES='0,1,2'

    返回：
        changes, found

    changes:
        [
            (旧配置, 新配置),
            ...
        ]

    found:
        是否成功找到至少一个支持的 GPU 配置。

    注意：

    found=True, changes=[] 表示：
        找到了配置，
        但脚本本来的 GPU 编号已经和目标 gpu_ids 完全一致。

    found=False 表示：
        完全没有找到支持的 GPU 配置。
    """

    with open(
        script_path,
        "r",
        encoding="utf-8",
    ) as f:
        content = f.read()

    ids_str = ",".join(map(str, gpu_ids))

    changes = []
    found = False

    def record(match, new_text):
        nonlocal found

        found = True

        old_text = match.group(0)

        if new_text != old_text:
            changes.append(
                (
                    old_text.strip(),
                    new_text.strip(),
                )
            )

        return new_text

    # --------------------------------------------------
    # 1. DeepSpeed:
    #
    # --include localhost:0,1,2,3
    # --------------------------------------------------

    content = re.sub(
        rf"(--include[ \t]+localhost:)({GPU_LIST_RE})",
        lambda m: record(
            m,
            m.group(1) + ids_str,
        ),
        content,
    )

    # --------------------------------------------------
    # 2. CUDA_VISIBLE_DEVICES
    #
    # CUDA_VISIBLE_DEVICES=0,1
    # CUDA_VISIBLE_DEVICES="0,1"
    # CUDA_VISIBLE_DEVICES='0,1'
    # --------------------------------------------------

    content = re.sub(
        rf"CUDA_VISIBLE_DEVICES=(?P<q>[\"']?)" rf"({GPU_LIST_RE})(?P=q)",
        lambda m: record(
            m,
            (f"CUDA_VISIBLE_DEVICES=" f"{m.group('q')}" f"{ids_str}" f"{m.group('q')}"),
        ),
        content,
    )

    # 只有发生实际变化时才写文件
    if changes:
        with open(
            script_path,
            "w",
            encoding="utf-8",
        ) as f:
            f.write(content)

    return changes, found


def launch_script(script_path):
    """
    在当前终端 / tmux pane 中启动目标脚本。

    使用 os.execvp 替换当前 gpu_monitor 进程。

    因此：

        tmux pane
            |
            +-- gpu_monitor

    会直接变成：

        tmux pane
            |
            +-- train_xxx.sh
                  |
                  +-- deepspeed / python / torch ...

    stdout / stderr 不进行重定向，
    因此训练日志直接显示在当前 tmux pane 中。
    """

    if script_path.endswith(".py"):

        cmd = [
            sys.executable,
            script_path,
        ] + shlex.split(SCRIPT_ARGS)

    else:

        cmd = [
            "bash",
            script_path,
        ] + shlex.split(SCRIPT_ARGS)

    log("即将在当前 tmux pane 中启动：" + " ".join(shlex.quote(x) for x in cmd))

    log(f"工作目录：{LAUNCH_DIR}")

    # 切换到目标工作目录
    os.chdir(LAUNCH_DIR)

    # 直接用训练脚本替换 gpu_monitor
    #
    # 成功后不会返回到 Python。
    os.execvp(
        cmd[0],
        cmd,
    )


def main():

    # --------------------------------------------------
    # 基本配置检查
    # --------------------------------------------------

    if NUM_GPUS_NEEDED <= 0:
        sys.exit("[gpu_monitor] 配置错误：" "NUM_GPUS_NEEDED 必须 > 0")

    if NUM_GPUS_NEEDED > len(CANDIDATE_GPUS):
        sys.exit(
            f"[gpu_monitor] 配置错误：" f"N={NUM_GPUS_NEEDED} > " f"候选卡数 {len(CANDIDATE_GPUS)}"
        )

    if not os.path.isfile(SCRIPT_PATH):
        sys.exit(f"[gpu_monitor] 脚本不存在：" f"{SCRIPT_PATH}")

    if not os.path.isdir(LAUNCH_DIR):
        sys.exit(f"[gpu_monitor] 启动目录不存在：" f"{LAUNCH_DIR}")

    # --------------------------------------------------
    # 检查候选 GPU 是否真实存在
    # --------------------------------------------------

    free = query_gpu_free()

    missing = [gpu for gpu in CANDIDATE_GPUS if gpu not in free]

    if missing:
        sys.exit(
            f"[gpu_monitor] 候选卡 {missing} 不存在，"
            f"当前 nvidia-smi 检测到 GPU："
            f"{sorted(free.keys())}"
        )

    # --------------------------------------------------
    # 开始监控
    # --------------------------------------------------

    log(f"监控目标：{SCRIPT_PATH}")

    log(f"候选 GPU：{CANDIDATE_GPUS}")

    log(f"触发条件：至少 {NUM_GPUS_NEEDED} 张卡 " f"空闲显存 >= {FREE_MEM_NEEDED_MB} MiB")

    log(f"轮询间隔：{POLL_INTERVAL_S}s")

    try:

        while True:

            free = query_gpu_free()

            chosen = pick_gpus(free)

            status = " | ".join((f"GPU{gpu} " f"{free.get(gpu, 0)}MiB") for gpu in CANDIDATE_GPUS)

            # ------------------------------------------
            # GPU 数量不足
            # ------------------------------------------

            if chosen is None:

                n_ok = sum(free.get(gpu, 0) >= FREE_MEM_NEEDED_MB for gpu in CANDIDATE_GPUS)

                log(f"{status} " f"→ 满足 {n_ok}/" f"{NUM_GPUS_NEEDED} 张，继续等待")

                time.sleep(POLL_INTERVAL_S)

                continue

            # ------------------------------------------
            # GPU 满足条件
            # ------------------------------------------

            log(f"{status} " f"→ 满足条件，选定 GPU {chosen}")

            # ------------------------------------------
            # 首次运行时备份原脚本
            # ------------------------------------------

            bak_path = SCRIPT_PATH + ".gpu_monitor.bak"

            if not os.path.exists(bak_path):

                shutil.copy2(
                    SCRIPT_PATH,
                    bak_path,
                )

                log(f"已备份原脚本 → " f"{bak_path}")

            else:

                log(f"原始备份已存在 → " f"{bak_path}")

            # ------------------------------------------
            # 改写 GPU 编号
            # ------------------------------------------

            changes, found = rewrite_script(
                SCRIPT_PATH,
                chosen,
            )

            # 完全没有发现支持的 GPU 配置
            if not found:

                sys.exit(
                    f"[gpu_monitor] 未在 "
                    f"{SCRIPT_PATH} 中找到"
                    f"可修改的显卡编号设置。\n"
                    f"目前支持：\n"
                    f"  --include localhost:0,1,2\n"
                    f"  CUDA_VISIBLE_DEVICES=0,1,2\n"
                    f"已放弃启动训练。"
                )

            # 找到了，而且发生了修改
            if changes:

                for old, new in changes:

                    log(f"已修改：" f"{old}  →  {new}")

            # 找到了，但是本身已经正确
            else:

                log(f"显卡设置已经是 GPU " f"{chosen}，无需修改")

            # ------------------------------------------
            # 启动训练
            # ------------------------------------------

            log("GPU 满足条件，开始训练")

            launch_script(SCRIPT_PATH)

            # 正常情况下永远不会执行到这里，
            # 因为 launch_script 中调用了 os.execvp。

    except KeyboardInterrupt:

        log("收到 Ctrl+C，" "gpu_monitor 退出（未启动训练）")


if __name__ == "__main__":
    main()
