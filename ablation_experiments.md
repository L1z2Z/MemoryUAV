# 记忆模块消融实验设计文档（v2，收缩版）

> 更新：2026-10-16（v2）。v1 的 10 变体矩阵收缩为 **3 个模块消融 / 4 个重训变体**，任务按"模块在哪作用最大就在哪消融"分配。被砍掉的项见 §7 backlog。
> 配套代码事实以 CLAUDE.md「Memory module」一节为准；本文档只做实验设计，不改代码。
> 缩写：`MS = llamavid/model/memory/memory_small.py`，`LL = llamavid/model/language_model/llava_llama_uav.py`（Model/LLaMA-UAV/ 下）。

---

## 总览

| 消融 | 内容 | 去掉什么 | 任务 | 变体 |
|---|---|---|---|---|
| **B1** | 重要性加权 w | 检索偏置 γ·log(w) + 融合 gate·w + 其监督（gate BCE） | **prospective** | B1-prosp |
| **B2** | 显式单元对齐 | β·align 检索偏置 + scorer λ·align 项 + 其监督（InfoNCE）；**保留**隐式条件化 | **sequence + prospective** | B2-seq, B2-prosp |
| **B3** | cumulative count feature | cnt_sum=Σw 从 count_head 与 stop_gate 输入中移除 | **counting** | B3-count |

正交性（已 grep 全库核实）：w 通路与 align 通路在**检索偏置的两项上各归一边**（B1 后偏置只剩 β·align，B2 后偏置只剩 γ·log w），`W_mem/W_unit` 与 `scorer` 无第四消费点。**counting 上不能做 B1**——w 在 counting 兼职计数传感器（cnt_sum），B1×counting = B1+B3 混合，变量不干净。

任务分配依据（全量 1873 ep 单元统计 + 底座/成本现状）：

| 任务 | units/ep | 单元特征 | 现行最优臂（底座） | 训练成本 | 基准 eval 现状 |
|---|---|---|---|---|---|
| sequence | **恒 11** | 高度异构（地标+动作） | v4（baseline_B2-merged，**非 blind，sequence+pea 联合**） | ~6.6k 步/2ep 最贵 | 57–70/87，需补全 |
| prospective | 6–9 | 异构+延迟动作 | prog3（v5，blind） | **~1.2k 步/2ep 最便宜** | ~34/48，需补全 |
| counting | 2–11（中位 6） | 近乎同文 | prog7（prog4） | ~5.6k 步/3ep | ✓ exact 0.351 已有 |

- **B2 → sequence**：align 的 `max_u` 区分度 = 单元数量 × 异质性，sequence 恒 11 个异构单元独此一家（counting 同文单元 max_u 无从区分——它本来就不靠对齐靠计数）。
- **B1 → prospective**：无 count 头任务上 w 的功能消费**恰好只剩**检索偏置 + 融合两处（`bank_count_feats` 唯一调用点在 `use_count_head` 块内，LL:700），消融语义最纯；且 prospective 是记忆依赖最纯粹的任务（答案在当前帧不可见，goal 头直接吃 retrieved）。
- **B2 → prospective 加一份**：与 B1 同底座（v5）同配方（prog3），两消融直接可比、共享基准补全。
- **B3 → counting**：cnt_sum 只在 counting 存在，无争议。

---

## §0 执行前置（基准数字先齐，无训练）

| # | 动作 | 命令 | 说明 |
|---|------|------|------|
| P1 | counting B2 对照跑 metric | `bash scripts/memory_metric.sh /data2/shared/xrf/TravelUAV/eval_results/memory_counting/B2_counting_blind_nohist counting` | B3 表的对照行（eval 已完成 57/57，只差 metric） |
| P2 | prospective prog3 基准 eval 补全 + metric | 重跑 `scripts/blind/eval_memory_prospective_memB2_blind.sh`（eval 按目录跳过已存序列，直接续）→ `bash scripts/memory_metric.sh /data2/shared/xrf/TravelUAV/eval_results/memory_prospective/memB2_prospective_prog3_v5 prospective` | B1/B2-prosp 的基准行（当前 ~34/48） |
| P3 | sequence v4 基准 eval 补全 + metric | 重跑 `scripts/eval_memory_seq_memB2_hist_v4.sh` → `bash scripts/memory_metric.sh /data2/shared/xrf/TravelUAV/eval_results/memory_sequence/memory_on_B2_hist_v4_avoid sequence` | B2-seq 的基准行（当前 57–70/87）。可选：同 ckpt 补 PEA eval（`eval_memory_pea_memB2_hist_v4.sh`，~40/100 缺口大，仅为完整性不阻塞） |
| P4 | 原始数据集轨（不变） | 等 kf_orig 训完 → `/tmp/probe_kf_orig_eval_load.py` → L1/L3 eval（`scripts/eval_orig_kf_hidden_states_L1/L3.sh`）→ `scripts/metric.sh` | 主表数字；与本轮消融无依赖，可并行 |

---

## §1 组件清单（按数据流；加粗 = 本轮消融对象）

**推理期：**

| # | 组件 | 功能 | 关键旗标 | 消融 |
|---|------|------|----------|------|
| 1 | Bank（store-all） | 每帧池化均值入槽位库；平行 `bank_scores` 存 w（detach） | `memory_mode key_frame` | — |
| 2 | Unit 条件化 | unit 嵌入（离线缓存）→ set_units；**隐式**进 scorer 拼接 `[obs_mean; instr_mean]`（原始 4096 维均值，不经 W_unit，MS:113-114） | `unit_embed_cache_path` | B2 保留此项 |
| 3 | **软门 scorer（w）** | `w=σ(scorer([obs;instr]) + λ·align.max())`（MS:118-121） | `gate_loss_weight`（BCE 监督） | **B1** |
| 4 | 检索 + 偏置 | MHA over bank，偏置 = **β·max_u align（MS:221）+ γ·log(w)（MS:225-226）** | — | 两项分归 B2/B1 |
| 5 | 融合门 | `fused = q + gate·w·retrieved`（MS:309） | `memory_gate_init` | w 归 **B1**（gate 标量保留） |
| 6 | wp_mem_proj 直连 | retrieved → waypoint 头零启直连 | — | —（backlog） |
| 7 | 读出头 | progress/done、goal、count `[fused, retrieved, cnt_sum]` | `use_progress/goal/count_head` | — |
| 8 | stop_gate 执行 | `σ(MLP([count_pred, cnt_sum, n]))`，scale = raw×门 | `stop_gate_bce_weight` | cnt_sum 输入归 **B3** |

**训练期机制**（尾监督拆分 / GT-bank / mp boost / 头健康配方）：本轮不消融，各变体与其配方基准保持一致（backlog §7）。

---

## §2 三个消融的精确定义（正交闭合集合）

| | **B1 · 重要性加权 w** | **B2 · 显式单元对齐** | **B3 · cumulative count feature** |
|---|---|---|---|
| **机制上去掉** | 强制 w≡1（scorer 失能）→ ① 检索偏置 γ·log(w)：bank_scores 全 1 → log(1+ε)≈0，偏置退化只剩 β·align；② 融合 `q + gate·1·retrieved`（gate 标量保留） | ① β 项：`_frame_bias` 跳过 align 偏置；② λ 项：compute_gate 拆掉 `align_gate_scale·align.max()`（**保留** `scorer([obs;instr])`）；③ W_mem/W_unit 变死参数（留守 ckpt 兼容结构） | count_head 输入 `[fused, retrieved, cnt_sum]→[fused, retrieved]`（8193→8192）+ stop_gate 输入 `[count_pred, cnt_sum, n]→[count_pred, n]`（Linear(3,16)→Linear(2,16)） |
| **监督上去掉** | gate BCE（w 恒 1 无监督对象；开关内显式跳过而非留着算常数） | InfoNCE alignment_loss（W_mem/W_unit 唯一监督者） | 无（count L1 / stop BCE 原样保留，读出头从零学） |
| **保留** | gate 标量、align 全通路、units 拼接、cnt_sum 通道（prosp 无 count 头不触发） | **units 仍进 scorer 拼接**（隐式条件化保留——这是"显式 vs 隐式"的干净对照）、w 全通路、gate BCE 照常训 scorer | count/stop 机器全部结构、w/scorer/align 全通路 |
| **代码边界** | MS:118-121（compute_gate）、LL:597-600（gate_loss） | MS:118-121（拆 λ）、MS:221（β）、MS:339-345（InfoNCE）、LL:607-611（调用） | LL:193、LL:198、LL:706、LL:718（4 处硬编码维度） |
| **连带效应（须知情）** | wandb `w_mean` 恒 1.0；waypoint 损失经融合对 w 的可微通路消失 | scorer 仍被 BCE 训练（[obs;instr] 拼接输入不变），只是少了 λ 项的显式 shaping | `_last_cnt_sum` 诊断消失；stop BCE 梯度仍经 count_pred 回传（`_count_pred` 未 detach） |
| **为什么不能只用旗标** | 无现成开关 | `align_gate_scale` **init=4.0**（非 0）——lr_multi 冻结会冻在 4.0 等于保留 λ 项；β 虽零启可冻但 λ 必须拆代码 | 维度是硬编码 |

对称性一句话：**B1 = w 机制 + 其监督（gate BCE）；B2 = align 机制 + 其监督（InfoNCE）**。

---

## §3 四个变体详表

命名惯例：训练输出 `/data2/shared/xrf/TravelUAV/workdirs/{name}--TravelUAV_memory`，eval 输出 `/data2/shared/xrf/TravelUAV/eval_results/{task}/{name}`；每个变体独立 eval 目录（eval 按目录跳过已存序列）、独立端口与 master_port；**train 与 sim server 都由用户启动**（脚本头注释写清 server 命令）。

### B1-prosp · −重要性加权（prospective）

- **配置**：克隆 `Model/LLaMA-UAV/scripts/llm/blind/train_memB2_prospective_blind.sh`（prog3 配方：base=v5、hw50、blind、gt_floor 0.0、gate 0.5、align 0.5、progress/goal 头、2ep、8 卡先例），**唯一 diff** = `--disable_gate_scorer True` + `--output_dir .../abl_prosp_prog3_noW--on_v5--TravelUAV_memory` + 新 master_port。
- **eval**：克隆 `scripts/blind/eval_memory_prospective_memB2_blind.sh`：model_path→新 ckpt、save_path→`.../memory_prospective/abl_prog3_noW`、新端口；其余（`--no_help True --avoidance_help False --blind_position True --history_window 50 --maxWaypoints 650`）不动。
- **metric**：`bash scripts/memory_metric.sh <目录> prospective`。
- **预期**：中-大掉。检索偏置失去"地标帧优先"、融合失去逐帧体积调制 → goal 头读到的 retrieved 变钝、按记忆减速不准 → SR 降、FR（在错的地方停/飞过头）升。若只小掉，说明 MHA 本身 + gate 标量已够——也是有信息量的结论（"加权是锦上添花不是必需"），叙事改写为冗余性分析。
- **论文段落**：
> Per-frame importance weighting enters the module at two points — as a retrieval prior that biases attention toward landmark frames (γ·log w), and as a per-frame volume control on the fused memory signal (g·w). Forcing w≡1 with all else intact removes both while leaving the attention mechanism and the scalar fusion gate trainable. On the prospective task, where the answer exists only in memory, this degrades success and increases false-stop rate, showing that *which* stored frames get retrieved — not merely *that* something is retrieved — carries the task signal.

### B2-prosp · −显式单元对齐（prospective）

- **配置**：同 B1-prosp 的克隆，**唯一 diff** = `--memory_no_explicit_align True` + `--output_dir .../abl_prosp_prog3_noAlign--on_v5--TravelUAV_memory`。
- **eval**：同 B1-prosp 克隆方式，save_path→`.../abl_prog3_noAlign`。
- **预期**：中掉。单元对齐把"这一帧 ↔ 哪个指令单元"显式注入检索偏置与地标评分；去掉后靠 scorer 拼接的隐式条件化 + MHA 自学，检索定位变慢/变粗。与 B1-prosp 同表对比：两行差 = w 通路 vs align 通路的相对重要性。
- **论文段落**：
> Unit alignment enters at three points: the retrieval bias (β·max-u cosine), the gate logit (λ·align), and an InfoNCE objective that supervises the two projections. Removing all three while keeping the raw unit embedding concatenated into the scorer isolates *explicit* alignment from *implicit* conditioning. The residual implicit path still works — the scorer is supervised as before — but retrieval loses its frame-to-unit correspondence prior and performance drops, indicating the explicit geometric alignment is doing work the concatenation cannot.

### B2-seq · −显式单元对齐（sequence，机制最灵敏任务）

- **配置**：克隆 `Model/LLaMA-UAV/scripts/llm/train_memB2_v4.sh`（v4 配方：**sequence+pea 联合数据**、base=baseline_B2-merged（本地 `Model/LLaMA-UAV/work_dirs/`）、非 blind、hw50、gt_floor 0.0、gate 0.5、align 0.5、cache `unit_embed_cache_B2.pt`、2ep、8 卡先例 6636 步），**唯一 diff** = `--memory_no_explicit_align True` + `--output_dir .../abl_seq_v4_noAlign--on_B2--TravelUAV_memory`。
- **eval**：克隆 `scripts/eval_memory_seq_memB2_hist_v4.sh`：model_path→新 ckpt、save_path→`.../memory_sequence/abl_v4_noAlign`、新端口；其余（`--no_help True --avoidance_help True`、无 blind_position、`--history_window 50 --maxWaypoints 650`）不动。**可选**：同 ckpt 跑 PEA valset（克隆 `eval_memory_pea_memB2_hist_v4.sh`）拿第二任务数据点。
- **metric**：`... sequence`（PEA 用 `position_env_action`）。
- **预期**：三个变体里预期**掉得最狠**。sequence 恒 11 个异构单元、多段按序导航——检索必须持续回答"我在第几段"；align 的 max_u 区分度在此最大。预期 RMPR（到达记忆点比例）明显降、nDTW 变差。B2-seq vs B2-prosp 的差 = 任务单元结构对对齐的依赖度（泛化性证据）。
- **论文段落**：
> Sequence following is the task where unit alignment should matter most: eleven heterogeneous instruction units per episode, each anchoring a route segment the agent must visit in order. Ablating explicit alignment on this task yields the largest drop among our ablations — the agent loses track of which segment it is on, skipping or revisiting memory points. The same ablation on prospective (6–9 units) hurts less, matching the prediction that alignment value scales with the number and heterogeneity of instruction units.

### B3-count · −cumulative count feature（counting）

- **配置**：克隆 `Model/LLaMA-UAV/scripts/llm/blind/train_memB2_counting_prog7_blind.sh`（prog7 配方：base=prog4、3ep、gt_floor 0.3、gate_loss 1.0、tail_waypoint_weight 0.0 等），**唯一 diff** = `--use_structured_count_feature False` + `--output_dir .../abl_count_prog7_noCntSum--on_prog4--TravelUAV_memory`。
- **eval**：克隆 `scripts/blind/eval_memory_counting_memB2_blind.sh`：model_path/save_path（`.../memory_counting/abl_prog7_noCntSum`）/新端口；其余（blind、avoid False、`--maxWaypoints 300`）不动。
- **metric**：`... counting`（exact / legal_stop / CE / CE_fail）。
- **预期**：**大掉**，锚 prog6 先例：count 头输入是注意力加权平均时（无 Σw）count_loss 恒 2.8 卡死、门卡 0.21 无信息均衡——平均必然摧毁基数信息（计数 = 基数函数）。B3 预期回落到 prog6 形态：会飞、exact→0 附近、CE 高。prog7(0.351) − B3 = 结构化计数特征的完整贡献。
- **对照关系注意**：B3 ≠ prog6 复刻——prog6 还缺监督拆分（tail_waypoint_weight 0）与 gate_loss 1.0；B3 只动 cnt_sum 一个变量，其余 prog7 配方全保留。若 B3 仍能停（exact 不归零），说明 count 头能从 fused/retrieved 平均特征里挤出部分基数信息——直接推翻/细化"平均摧毁基数"论断，值得一节分析。
- **论文段落**:
> The counting head receives three inputs: the fused state, the retrieved memory, and a scalar cumulative feature cnt_sum=Σw — the sum of per-frame landmark scores over the episode bank. Removing only this scalar (head width 8193→8192, stop-gate input 3→2) while keeping the entire counting/stop machinery reverts the model to the failure mode observed before its introduction: count loss plateaus and the stop gate settles into an uninformative equilibrium, because an attention-weighted average over stored frames cannot represent cardinality. The structured sum, not the readout capacity, is what makes counting work.

---

## §4 三个开关的实现规格（前置 todo，本文档不实现）

全部按现有 flag-gated 惯例：模型级参数 + **config 落盘** + eval 侧 builder/travel_util 对称重建 + 老 ckpt 缺键 `getattr(config, ..., False)` 零行为差。

| 开关 | 改动点 | 冒烟判据（训练首 25 步） |
|---|---|---|
| `disable_gate_scorer` | MS `compute_gate`：直接返回常数 logit 20（σ(20)≈1，与 w=None 兜底路径同构）；LL gate_loss 调用处开关内跳过 | wandb `w_mean` 恒 1.0；loss 分量无 gate_loss；其余损失正常下降 |
| `memory_no_explicit_align` | MS:118-121：`logits[row] = scorer(cat[obs_mean, instr_emb])`（拆掉 `+ align_gate_scale·align.max()`）；MS `_frame_bias`：跳过 align 偏置（bias 从 γ·logw 起步）；LL:607-611 alignment_loss 调用跳过（或要求脚本同时 `--align_loss_weight 0.0`，二者留一，建议开关内跳过+脚本不传） | loss 分量无 align_loss；gate_loss 仍在（scorer 照训）；前向输出有限 |
| `use_structured_count_feature`（默认 True） | LL:193 `Linear(hidden*mult + 1, 256)` → 条件 `+1`；LL:198 `Linear(3,16)`→条件 `Linear(2,16)`；LL:706 cat 去 cnt_feat；LL:718 stack 去 cnt_feat | count_head.0.weight 形状 `[256,8192]`；stop_gate 输入 [B,2]；count/stopbce 损失照常出现 |

注意：B3 变体从 prog4（无 count_head 权重）起训，维度变化无 ckpt 兼容问题；B1/B2 从 v5 起训，scorer/W_* 参数在 v5 ckpt 中存在但（B1 的 scorer / B2 的 W_*）不再被读取——**保留参数不删**，from_pretrained 正常加载，只是无梯度。

---

## §5 机时与执行顺序

单个变体成本 = 训练 + eval（B1/B2-prosp eval 48 ep 最快；B2-seq 87 ep；B3 57 ep）+ metric 分钟级。粗估（以 prog3 1156 步 / v4 6636 步 / prog7 5574 步先例为参照）：

1. **P1 metric**（分钟级，立即可跑，CPU）。
2. **开关实现 + 冒烟**（半天，见 §4）。
3. **B1-prosp → B2-prosp**（各 ~1.2k 步训练 + 48 ep eval，每变体约 1 天内）——最便宜，先出第一组可比数字。
4. **B3-count**（~5.6k 步 + 57 ep eval）。
5. **B2-seq**（~6.6k 步联合集 + 87 ep eval，最贵）——可与 3/4 的 eval 并行排队（错开端口/GPU）。
6. **P2/P3 基准补全**插空跑（eval 是 GPU+server 占用，与训练错峰）。
7. P4 原始数据集轨独立推进（kf_orig 训完后）。

约束：kf_orig 正在占 GPU 0–5；训练与 sim server 一律用户启动，脚本头注释写清 server 命令与端口；launch 前查 `nvidia-smi`（机器共享）。

---

## §6 论文表格布局

**主文**：
1. 四任务主结果表（各任务最优臂 vs B2_nohist 对照 + 原始数据集 L1/L3 行）。
2. **组件消融表 A（prospective，同底座同配方）**：memB2(prog3) / −w (B1) / −align (B2-prosp) 三行 × SR/FR/NT —— 一张表内 w 与 align 直接可比。
3. **组件消融表 B（counting）**：memB2(prog7) / −cnt_sum (B3) / [B2 对照行] × exact/legal_stop/CE/CE_fail。
4. **跨任务泛化句**：B2-seq（±可选 PEA）作为 align 消融在单元最丰富任务上的验证，正文引用数字即可，可不入表或入表 B 附注。

**叙事主线**：检索偏置由两个互补先验构成——置信度先验（w，"哪帧值得存取"）与对齐先验（align，"这帧对应哪个子任务"）——分别在记忆最纯粹的任务（prospective）与单元最丰富的任务（sequence）上被消融验证；计数任务则验证结构化基数特征（Σw）是计数读出的必要条件（平均不可表征基数）。

---

## §7 Backlog（v1 收缩掉的部分，一句话存档）

- A1 B2_hist（w50 无记忆）与 memB2_w1：补全 2×2 factorial（memory × window 解耦）。
- A4/A6：β/γ 与融合门冻结（lr_multi hack 可做，无需改码）。
- A5 wp_mem_proj 直连关断、A7 读出头关断（现成旗标）、A8 = prog4 已有结果直接引用、A9 辅助损失置 0、A10 GT-bank floor 置 0、尾巴/mp-boost 置换。
- 原始数据集可选 O1（−读出头重训 ~8h）。
- eval-time 诊断：D1 恒等副本（gate:=0 + wp_proj:=0）、D2 bank 视界曲线（截断最近 K 帧）、D3 wandb 动力学机制图。
- memory_ignore_units / disable_wp_mem_proj 两个开关随 A2/A5 一起搁置（本轮不需要）。
