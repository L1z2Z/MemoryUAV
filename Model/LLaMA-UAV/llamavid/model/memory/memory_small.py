import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List


class MemorySmall(nn.Module):
    def __init__(
        self,
        memory_type: str,
        mode: str,
        batch_size: int,
        embed_dim: int = 4096,
        memory_size: int = 1000,
        align_dim: int = 256,
        gate_init: float = 0.0,
        gt_bank_ratio_floor: float = 0.0,
    ):
        """
        memory_type: "waypoint_feat", "hidden_states"
        mode: "every_frame", "key_frame"

        key_frame 模式（软门控 + 单元条件化检索，方案见 ~/silly-crafting-dove.md）：
        - 每存一帧带软门控权重 w = σ(scorer(obs_mean, instr_emb) + λ·max_u align)，
          align 为当前帧均值与各 unit 的对齐分，用 mp 标注（软目标）做 BCE 监督
        - 检索时注意力 logits 加偏置 β·align + γ·log(w)，align 为该帧与任一 instruction
          unit 的对齐分（InfoNCE 辅助损失训练对齐空间）
        - β/γ 初始化为 0：key_frame 起步行为与 every_frame 完全一致（恒等初始化）
        - 新参数仅在 mode=="key_frame" 时创建，老 checkpoint（every_frame）加载不受影响
        """
        super(MemorySmall, self).__init__()
        self.mode = mode
        self.memory_type = memory_type
        self.bank: List[Optional[torch.Tensor]] = [
            None
        ] * batch_size  # [B][num_frames, 1, D](waypoint_feat) / [B][num_frames, N, D](hidden_states)
        self.batch_size = batch_size
        self.memory_size = memory_size

        # dropout=0：retrieved 上的训练期噪声会直接进 fused（gate 的梯度 ∝ retrieved
        # 的值），gate 本就只有主损失一条梯度通路，不再额外加噪
        self.memory_attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=8, dropout=0.0, batch_first=True
        )

        # gate 暖初始化：零初始化会让 β/γ 梯度∝gate、gate 梯度∝检索有用性，
        # 双向死锁（实测训完 gate≈-0.002 记忆形同虚设）。0.05 打破自举。
        self.gate = nn.Parameter(torch.full((1,), gate_init))

        if self.mode == "key_frame":
            self.align_dim = align_dim
            # 对齐空间投影：记忆帧均值 / instruction unit → 共享 256 维空间
            self.W_mem = nn.Linear(embed_dim, align_dim, bias=False)
            self.W_unit = nn.Linear(embed_dim, align_dim, bias=False)
            # 软门控打分器：concat(obs_mean, instr_emb) → logit
            self.scorer = nn.Sequential(nn.Linear(embed_dim * 2, 256), nn.ReLU(), nn.Linear(256, 1))
            # 检索偏置强度 β（对齐分）、γ（门控权重），零初始化保证起步恒等
            self.align_scale = nn.Parameter(torch.zeros(1))
            self.w_scale = nn.Parameter(torch.zeros(1))
            # 门控对齐证据强度 λ：scorer 输入含全 unit 均值（episode 内逐帧恒定，
            # 无逐帧判别力——v1/v2 实测 BCE 只能学出类先验、gate_loss 卡 ~2.1）。
            # λ·max_align 补上"当前帧 ↔ 各 unit"的逐帧证据（与 _frame_bias 同一
            # 投影空间），BCE 由此也给 W_mem/W_unit 稠密逐帧监督。init 4.0 非 0，
            # 避免再引入自举死角；旧 checkpoint 无此键 → 加载警告后按 4.0 重建，
            # 不影响 every_frame 老模型（不进此分支）。
            self.align_gate_scale = nn.Parameter(torch.full((1,), 4.0))
            # 每槽位的门控分数（随 bank 平行增长，detach）与缓存的 unit 嵌入
            self.bank_scores: List[Optional[torch.Tensor]] = [None] * batch_size
            self.encoded_instructions_units: List[Optional[List[torch.Tensor]]] = [
                None
            ] * batch_size
            self.log_eps = 1e-6
            # GT 记忆库（teacher forcing→scheduled sampling 退火）：
            # 仅 is_mp 帧写入；融合侧先在干净 GT 库上学检索，随训练退火到
            # 混合/自库（防训测分布漂移）。比例由 trainer 每步注入。
            self.bank_gt: List[Optional[torch.Tensor]] = [None] * batch_size
            self.gt_bank_ratio = 0.0
            self.gt_bank_ratio_floor = gt_bank_ratio_floor

    # ---------------- key_frame：单元缓存与门控 ----------------

    def set_units(
        self, slot_ids: List[int], encoded_instructions_units: List[Optional[List[torch.Tensor]]]
    ) -> None:
        """
        episode 开始时缓存各槽位的 instruction unit 嵌入
        encoded_instructions_units [B][num_units][D]
        """
        for row, slot in enumerate(slot_ids):
            ep_units_embs = encoded_instructions_units[row]  # List[Tensor] or None
            self.encoded_instructions_units[slot] = (
                ep_units_embs if ep_units_embs is not None and len(ep_units_embs) > 0 else None
            )

    def compute_gate(self, obs: torch.Tensor, slot_ids: List[int]) -> torch.Tensor:
        """
        软门控 logit: scorer([obs_mean; instr_emb]) + λ·max_u align(obs_mean, unit_u)。

        对齐项是判别主力：instr_emb 是全 unit 均值、episode 内逐帧恒定，无法区分
        "当前帧是哪个 unit 的记忆点"；max 对齐分（与 _frame_bias / alignment_loss
        同一投影空间）补上逐帧↔逐 unit 证据。obs_mean 池化只保留场景 gist——记忆
        模块只做回忆偏置不做感知（完整 token 级观测走主路径），gist 粒度够用。
        obs: [B, n, D]（带梯度——scorer/λ/W_* 由 BCE + waypoint loss 训练）
        返回 logits [B]；无 units 槽位返回大正数(σ→1, w 中性, log w ≈ 0 不偏置检索）。
        """
        assert self.mode == "key_frame"
        logits = obs.new_full((obs.shape[0],), 20.0)
        for row, slot in enumerate(slot_ids):
            units = self.encoded_instructions_units[slot]
            if units is None:
                continue
            obs_mean = obs[row].mean(dim=0)  # [D]
            unit_stack = torch.stack(units)  # [K, D]
            instr_emb = unit_stack.mean(dim=0)  # [D]（先验项，逐帧恒定）
            align = F.cosine_similarity(
                self.W_mem(obs_mean).unsqueeze(0), self.W_unit(unit_stack), dim=-1
            )  # [K]
            logits[row] = (
                self.scorer(torch.cat([obs_mean, instr_emb], dim=-1)).squeeze()
                + self.align_gate_scale * align.max()
            )
        return logits  # [B]

    # ---------------- 存储 / 检索 ----------------

    def reset_memory(self, slot_ids: Optional[List[int]] = None) -> None:
        if slot_ids is not None:
            for slot_id in slot_ids:
                self._reset_slot(slot_id)

    def _reset_slot(self, slot_id: int) -> None:
        self.bank[slot_id] = None
        if self.mode == "key_frame":
            self.bank_scores[slot_id] = None
            self.encoded_instructions_units[slot_id] = None
            self.bank_gt[slot_id] = None

    def store_memory(
        self,
        memory: torch.Tensor,
        w: Optional[torch.Tensor] = None,
        is_mp: Optional[torch.Tensor] = None,
        store_mask: Optional[torch.Tensor] = None,
    ) -> None:
        if self.memory_type == "waypoint_feat":
            assert memory.dim() == 2, "waypoint_feat should be of shape [B, D]"
            memory = memory.unsqueeze(1).detach()  # [B, 1, D]
        elif self.memory_type == "hidden_states":
            assert memory.dim() == 3, "hidden_states should be of shape [B, n, D]"
            memory = memory.detach()  # [B, n, D]
        else:
            raise NotImplementedError("Not implemented for this type of memory")

        if self.mode == "every_frame":
            for i in range(self.batch_size):
                if self.bank[i] is None:
                    self.bank[i] = memory[i : i + 1]
                else:
                    self.bank[i] = torch.cat(
                        [self.bank[i], memory[i : i + 1]], dim=0
                    )  # [num_frames, 1, D] or [num_frames, n, D]

        elif self.mode == "key_frame":
            # 帧级池化存储：token 级 bank（T×~160×4096）在 900 帧 episode 上达
            # 数 GB/槽（OOM 真因）；池化为 [B,1,D] 后 900 帧仅 7.4MB/槽，保留
            # 全部帧（store-all）。检索偏置/门控/对齐本就工作在帧级均值特征上。
            if self.memory_type == "hidden_states" and memory.dim() == 3 and memory.shape[1] > 1:
                memory = memory.mean(dim=1, keepdim=True)  # [B, n, D] -> [B, 1, D]
            # 软门控：每帧都存，但携带门控权重（无 w 时视为 1.0，即中性）。
            # 不做硬性相似度过滤——检索端的 γ·log(w) 偏置就是可学习的软筛选，
            # 硬删帧反而可能丢掉检索本可利用的内容。
            scores = w.detach().clone() if w is not None else memory.new_ones(self.batch_size)
            # store_mask [B] bool：False 的行不入库（episode_tail_steps 合成尾巴帧是
            # 同一特征原样重复 25 份，入库会垄断检索/重复写 GT bank）
            keep = (
                store_mask.to(device=memory.device, dtype=torch.bool)
                if store_mask is not None
                else memory.new_ones(self.batch_size, dtype=torch.bool)
            )
            for i in range(self.batch_size):
                if not bool(keep[i]):
                    continue
                if self.bank[i] is None:
                    self.bank[i] = memory[i : i + 1]
                    self.bank_scores[i] = scores[i : i + 1]
                else:
                    self.bank[i] = torch.cat([self.bank[i], memory[i : i + 1]], dim=0)
                    self.bank_scores[i] = torch.cat([self.bank_scores[i], scores[i : i + 1]], dim=0)
                # GT bank：只有 mp 帧写入（融合侧的干净参照系；自库仍全帧存储）
                if is_mp is not None and bool(is_mp[i].item()):
                    gt_i = memory[i : i + 1]
                    self.bank_gt[i] = (
                        gt_i
                        if self.bank_gt[i] is None
                        else torch.cat([self.bank_gt[i], gt_i], dim=0)
                    )

        else:
            raise NotImplementedError("Not implemented for this mode of memory")

    def _frame_bias(
        self, slot: int, bank_override: Optional[torch.Tensor] = None
    ) -> Optional[torch.Tensor]:
        """key_frame 检索偏置(逐帧，[T]):β·max_u cos(W_mem·mem_t, W_unit·unit_u) + γ·log(w_t)。

        W_mem/W_unit 是当前步参数作用于 detach 的 bank 内容/unit 嵌入——投影本身可微，
        由 waypoint loss 经偏置路径端到端训练。无 units 时对齐项为 0。
        """
        bank = bank_override if bank_override is not None else self.bank[slot]
        frame_mean = bank.mean(dim=1)  # [T, D]（waypoint_feat 的 N=1 时即本身）
        units = self.encoded_instructions_units[slot]
        bias = None
        if units is not None:
            mem_p = self.W_mem(frame_mean)  # [T, a]
            unit_p = self.W_unit(torch.stack(units))  # [n_u, a]
            align = (
                F.cosine_similarity(mem_p.unsqueeze(1), unit_p.unsqueeze(0), dim=-1)
                .max(dim=1)
                .values
            )  # [T]
            bias = self.align_scale * align  # β=0 时数值恒等，但梯度照常流向 β/W_*
        if bank_override is not None:
            logw = torch.zeros(bank.shape[0], device=bank.device, dtype=bank.dtype)  # GT 库 w≡1
        else:
            logw = torch.log(self.bank_scores[slot] + self.log_eps)
        bias = self.w_scale * logw if bias is None else bias + self.w_scale * logw
        return bias

    def bank_count_feats(
        self, slot_ids: List[int], device=None, dtype=torch.float32
    ) -> torch.Tensor:
        """v7 结构化计数特征 [B, 1]：自库逐帧软门控分数求和 cnt_sum = Σ_t w_t。

        计数是基数函数——对帧排列不变、对"库里有多少个地标帧"敏感；而检索/
        融合都是加权平均，平均必然摧毁基数信息（prog6 定罪：count 头在 concat
        [fused, retrieved] 上 620 步 count_loss 恒 2.8 先验解，融合通路还被
        waypoint 侧当噪声压死 gate→负）。逐帧地标检测器（scorer，is_mp 软标签
        BCE 稠密监督）的求和是计数的正确结构先验：地标帧 w→1、其余 w→0 时
        Σw 恰为已见地标数。bank_scores 为存库时 detach 值——count L1 经本特征
        只校准读出头标度，不与 BCE 抢 scorer（两路稠密监督各管一头，杜绝
        prog6 式对拉）；scorer 若退化成常数则 Σw≈T 退化为局部里程表（w_mean/
        探针可诊断）。GT-bank teacher forcing 只换检索库不动自库，本求和恒为
        自库口径；合成尾巴帧不入库（store_mask），尾巴段 Σw 冻结与 count_label
        恒 = n 一致。首帧（已入库后调用）不会为 None，防御性兜 0。
        """
        feats = []
        for slot in slot_ids:
            scores = getattr(self, "bank_scores", None)
            scores = scores[slot] if scores is not None else None
            if scores is None:
                feats.append(torch.zeros(1, device=device, dtype=dtype))
            else:
                feats.append(
                    scores.sum().to(device=scores.device, dtype=torch.float32).reshape(1).to(device)
                )
        return torch.stack(feats, dim=0)  # [B, 1] fp32

    def integrate_memory(
        self, working_memory: torch.Tensor, w: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """w: [B] 当前帧软门控 σ(scorer logit)（逐帧音量）。

        全局 gate 曾被"多数非 mp 帧的噪声检索"投票压到 0（v1 实测 gate→0.0005、
        β/γ 梯度∝gate 随之冻结）——记忆有用性是帧稀疏的，音量也必须逐帧。
        w 由 BCE 稠密监督（非 mp 帧→0），噪声帧从此不进入 gate/β/γ 的梯度投票；
        w 经此音量路径可微，waypoint loss 会把 scorer 进一步往任务需要的帧校准。
        无 units 槽位 w≡σ(20)≈1，与旧行为一致（w=None 同样中性）。
        """
        assert working_memory.dim() == 2, "working_memory should be of shape [B, D]"
        if w is None:
            w = working_memory.new_ones(working_memory.shape[0])
        q = working_memory.unsqueeze(1)
        fused_list = []
        retrieved_list = []
        use_gt = (
            self.mode == "key_frame"
            and getattr(self, "gt_bank_ratio", 0.0) > 0
            and torch.rand((), device=working_memory.device).item() < self.gt_bank_ratio
        )  # 退火期：整步同选（避免同 batch 行内语义不一致）
        for i in range(self.batch_size):
            bank_i = self.bank[i]
            bank_override = None
            if (
                use_gt
                and getattr(self, "bank_gt", None) is not None
                and self.bank_gt[i] is not None
            ):
                bank_i = self.bank_gt[i]
                bank_override = bank_i
            if bank_i is None:
                fused_list.append(q[i : i + 1])
                retrieved_list.append(q[i : i + 1].new_zeros(q[i : i + 1].shape))
            else:
                q_i = q[i : i + 1]  # [1, 1, D]
                kv = bank_i.reshape(
                    1, -1, q_i.size(-1)
                )  # [1, num_frames, D] or [1, num_frames * N, D]
                attn_mask = None
                if self.mode == "key_frame":
                    frame_bias = self._frame_bias(i, bank_override=bank_override)  # [T] 或 None
                    if frame_bias is not None:
                        n_tokens = kv.shape[1] // frame_bias.shape[0]  # N：每帧 token 数
                        # 逐帧偏置扩展到逐 token（float attn_mask 加性，[L=1, S]，全 head 均匀）
                        attn_mask = (
                            frame_bias.repeat_interleave(n_tokens).unsqueeze(0).to(q_i.dtype)
                        )
                retrieved_i, _ = self.memory_attn(q_i, kv, kv, attn_mask=attn_mask)
                retrieved_list.append(retrieved_i)
                fused_list.append(q_i + self.gate * w[i] * retrieved_i)
        fused_memory = torch.cat(fused_list, dim=0)  # [B, 1, D]
        retrieved = torch.cat(retrieved_list, dim=0).squeeze(1)  # [B, D]
        # 返回检索向量：progress/done 读出头直接消费它（绕过 gate·w 乘性抑制——
        # gate 关闭时 fused_wp ≈ q，头在旧接线下永远看不到记忆，实测头只能学到
        # 类先验（done_loss 恒 0.33、progress_loss 恒 0.25 平凡解））
        return fused_memory.squeeze(1), retrieved

    # ---------------- key_frame：辅助损失 ----------------

    def alignment_loss(
        self,
        frame_mean: torch.Tensor,
        unit_embs: List[Optional[List[torch.Tensor]]],
        unit_ids: List[Optional[int]],
        tau: float = 0.1,
    ) -> torch.Tensor:
        """InfoNCE：当前帧（是 mp 的帧）的对齐单元应在其全部 units 中得分最高。

        frame_mean: [B, D]（当前帧 obs 均值，带梯度）
        unit_embs: [B][num_units]（每个元素 [D]，与 encode_instruction_units 输出同构，detach）
        unit_ids: [B] int 或 None（当前帧对应 unit 的下标；非 mp 帧为 None）
        逐行计算（各行 num_units 不同），有效行取均值；无有效行返回 0。
        """
        losses = []
        for b in range(frame_mean.shape[0]):
            if unit_ids[b] is None or unit_embs[b] is None or len(unit_embs[b]) < 2:
                continue
            # 与 compute_gate/_frame_bias 同一 cosine 空间（此处此前用原始点积/τ，
            # 4096 维 hidden 投影点积可达上千 → CE 爆到 4 位数，InfoNCE 信号被毁）
            mem_p = F.normalize(self.W_mem(frame_mean[b : b + 1]), dim=-1)  # [1, a]
            unit_p = F.normalize(self.W_unit(torch.stack(unit_embs[b])), dim=-1)  # [n_u, a]
            logits = (mem_p @ unit_p.t()) / tau  # [1, n_u] ∈ [-1/τ, 1/τ]
            losses.append(
                F.cross_entropy(
                    logits,
                    torch.tensor([unit_ids[b]], device=logits.device, dtype=torch.long),
                )
            )
        if not losses:
            return frame_mean.new_zeros(())
        return torch.stack(losses).mean()

    def gate_loss(
        self, logits: torch.Tensor, is_mp: torch.Tensor, pos_weight: float = 1.0
    ) -> torch.Tensor:
        """软门控 BCE。pos_weight=1：软目标（mp±邻域 0.2~0.6）自带再平衡；
        pw>1 会灾难性扭曲软目标校准（t=0.2 在 pw=20 下最优预测 σ=0.83 而非
        0.2）——v1/v2 实测 pw=20 把 scorer 压成恒定类先验，gate_loss 卡 ~2.1。"""
        if pos_weight == 1.0:
            return F.binary_cross_entropy_with_logits(logits, is_mp.to(logits.dtype))
        return F.binary_cross_entropy_with_logits(
            logits, is_mp.to(logits.dtype), pos_weight=logits.new_tensor(pos_weight)
        )
