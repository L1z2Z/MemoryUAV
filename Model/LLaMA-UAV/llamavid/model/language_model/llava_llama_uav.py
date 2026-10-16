#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss
import torch.nn.functional as F

from transformers import AutoConfig, AutoModelForCausalLM, LlamaConfig

from llamavid.model.llamavid_arch import LLaMAVIDMetaModel, LLaMAVIDMetaForCausalLM
from llamavid.model.language_model.llama_uav import (
    LlamaUAVModel,
    LlamaUAVForCausalLM,
    CausalLMOutputWithPastUAV,
    CausalLMOutputWithPastUAVMulLoss,
)

from llamavid.constants import WAYPOINT_LABEL_TOKEN, OBS_LABEL_TOKEN

# from llamavid.model.memory.memory_module import MemoryModule
from llamavid.model.memory.memory_small import MemorySmall
import pdb


def unit_cache_key(input_ids: torch.Tensor, attention_mask: torch.Tensor) -> str:
    """units 嵌入缓存键：md5(input_ids + attention_mask)。
    与 tools/precompute_unit_embeddings.py 保持逐字节一致。"""
    import hashlib

    h = hashlib.md5()
    h.update(input_ids.detach().cpu().contiguous().numpy().tobytes())
    h.update(attention_mask.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class LlavaConfig(LlamaConfig):
    model_type = "llava"


class LlavaAttLlamaModel(LLaMAVIDMetaModel, LlamaUAVModel):
    config_class = LlavaConfig

    def __init__(self, config: LlamaConfig):
        super(LlavaAttLlamaModel, self).__init__(config)


class CosineDirectionLoss(nn.Module):
    def __init__(self):
        super(CosineDirectionLoss, self).__init__()

    def forward(self, vec1, vec2):
        cosine_sim = F.cosine_similarity(vec1, vec2, dim=-1)
        loss = 1 - cosine_sim
        return loss.mean()


class LlavaLlamaAttForCausalLM(LlamaUAVForCausalLM, LLaMAVIDMetaForCausalLM):
    config_class = LlavaConfig

    def __init__(self, config, **model_args):
        self.batch_size = model_args.pop("batch_size", None)
        assert (
            self.batch_size is not None
        ), "batch_size must be provided in model_args when initializing LlavaLlamaAttForCausalLM"
        super(LlamaUAVForCausalLM, self).__init__(config)
        self.model = LlavaAttLlamaModel(config)
        self.use_angle_and_norm_loss = model_args.get("use_angle_and_norm_loss", True)
        # self.
        # TODO: set LLaMAVIDMetaForCausalLM config
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        self.waypoint_emb = nn.Embedding(1, config.hidden_size)
        self.waypoints_fc = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.ReLU(),
            nn.Linear(config.hidden_size // 2, 64),
        )
        self.waypoints_output = nn.Linear(64, 4)

        # prog4（2026-10-11）：waypoint 头 v2 —— 防死头结构。诊断（/tmp/probe*.py
        # 实测）：B2_blind 训练中段把 waypoints_fc 首层 ReLU 打死（head_alive
        # 0.167→0.002，wp_loss 1.39→3.9 平台 ≈ 常数解），v5 及全部 freeze-trunk
        # 记忆模型（prog2/prog3）原样继承死头 → scale 恒 ≈0.1 常数 → eval 悬停
        # 出生点（stationary-stop 26 sub-frame 终止）。v2 = head_norm(LN) 前置 +
        # ReLU→GELU：LN 把头输入拉回零均值单位方差（防输入分布漂移打死首层），
        # GELU 无硬零区（梯度不死）。键名不变（原地换 waypoints_fc[1]，GELU 无参
        # 数），老 checkpoint 加载逐位兼容：无 head_norm 键 → 警告后 γ=1/β=0，
        # 且 v2=False 时不应用 head_norm（即使 γ=1/β=0 也会做标准化，绝不能误开）。
        waypoint_head_v2 = model_args.get("waypoint_head_v2")
        if waypoint_head_v2 is None:
            waypoint_head_v2 = getattr(config, "waypoint_head_v2", False)
        self.waypoint_head_v2 = waypoint_head_v2
        config.waypoint_head_v2 = waypoint_head_v2  # 落盘供 eval/续训识别（老 ckpt 无此键→False）
        self.head_norm = nn.LayerNorm(config.hidden_size)
        if self.waypoint_head_v2:
            self.waypoints_fc[1] = nn.GELU()

        # progress/done 读出头。输入：记忆分支 = concat[fused_wp, retrieved]（检索
        # 向量直连，绕过 gate·w 乘性抑制）；无记忆分支 = waypoints_fc 同源特征。
        # 输出 [progress_logit, done_logit]。
        # ⚠ v1 教训（2026-10-08 memB2_prospective_prog，589 步实测）：头只接 fused_wp
        # 时 gate·w≈0.003 把记忆对头的可见度压没了，而输入侧无其他进度信息
        # （blind_position + 50 帧历史窗无里程计）→ 头只能学到类先验（done_loss 恒
        # 0.33≈全负解、progress_loss 恒 0.25≈常数 0.5 解），且推不开 gate（死锁）。
        # 检索直连后 done 梯度直接进 memory_attn/检索偏置，"结构上强制用记忆"才
        # 真正成立：返航到地标时当前观测检索回来的内容（去程同地标帧）才有判别力。
        # eval 侧不做终止接线：done 的训练效果体现为"在正确位置悬停"（尾巴帧已有
        # 零位移 waypoint 监督），终止由 eval 现有 stationary-stop（25 sub-frame <2m）
        # 完成；若接 predict_done 立即终止，会在移动中结束 → legal_stop=False →
        # SR 反而为 0。
        _prog_in_mult = (
            2
            if (model_args.get("memory_type") or getattr(config, "memory_type", None))
            else 1
        )
        self.progress_head = nn.Sequential(
            nn.Linear(config.hidden_size * _prog_in_mult, 256),
            nn.GELU(),
            nn.Linear(256, 2),
        )

        # v3（2026-10-08）：waypoint 头的记忆直连投影。fused = q + gate·w·retrieved
        # 中 gate·w≈0.4%（v1/v2 实测）——真正决定飞行的 waypoint 头对记忆近乎全盲，
        # 读出头（done/progress）修得再准也改变不了飞行行为（返航 NT=86.5% 的瓶颈
        # 正是飞行而非停止）。零初始化 Linear：初始严格恒等（v5 warm-start 完整
        # 保留），waypoint loss 梯度按需推开。老 checkpoint（v5/prog2）无此键 →
        # 加载警告后保持零 → 行为逐位不变。真正的零初始化在 post_init 之后做
        # （_init_weights 会把所有 Linear 重置为 normal(0,0.02)）。
        if model_args.get("memory_type") or getattr(config, "memory_type", None):
            self.wp_mem_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

        # v3：goal-vector 读出头（输入=retrieved，结构性只依赖记忆）。回归"当前帧→
        # episode 终点"位移（方向 cosine + 尺度 L1，监督与 waypoint GT 同一目标对齐
        # 系，由 collator 从 trajectory 免标注构造）。终点对当前观测不可见
        # （blind_position + 50 帧窗无锚点）→ 该信号只能靠 bank 解，给记忆一个稠密、
        # 无歧义的任务性压力（done BCE 12% 正率 + 25 个重复合成正例的条件远差于此）。
        # 输出 [dir_x, dir_y, dir_z, scale]，scale 单位=百米。
        self.goal_loss_weight = model_args.get("goal_loss_weight", 0.0)
        use_goal_head = model_args.get("use_goal_head")
        if use_goal_head is None:
            use_goal_head = getattr(config, "use_goal_head", False)
        self.use_goal_head = use_goal_head
        config.use_goal_head = use_goal_head  # 落盘供 eval/续训识别（老 ckpt 无此键→False）
        if self.use_goal_head:
            self.goal_head = nn.Sequential(
                nn.Linear(config.hidden_size, 256),
                nn.GELU(),
                nn.Linear(256, 4),
            )

        # v5（2026-10-12）：count 头 + stop_gate 执行闭环——counting"停不下来"的根治。
        # prog4 eval 定罪（57 集全量）：沿路线飞全对但恒 scale≈2.0 匀速飞过头 ~19m
        # 被 stuck-kill（CE=10/exact=0/legal_stop=0）；读出探针（/tmp/probe_readout.py，
        # 3 集 × 逐帧）证明 done_prob/goal_scale 是类先验常数（0.276/0.416 平坦、
        # goal_scale-进度相关性 +0.2 错号）——监督结构使恒 2.0 为最优解：73% 非尾巴
        # 行 GT scale=2.0 → loss≈0 梯度≈0，"停"只剩尾巴行 27%（prog4 又降权 0.25）。
        # 停 = 数到第 n 个，盲位置 + 50 帧窗下只能靠记忆，但无稠密监督逼出通路。
        # count 头：与 progress 头同源 concat[fused_wp, retrieved] 回归已见目标类
        # 地标数——逐帧稠密监督（0,0,1,1,2,...），对记忆通路的压力远大于 done 的
        # 稀疏重复合成正例。stop_gate：执行接线 scale_exec = scale_wp×σ(MLP(
        # [count_pred, n]))，末层零初始化 + bias=4 → 初始 σ(4)≈0.982 恒等起步
        # （不伤 prog4 已学飞行），尾巴行（GT scale=0）梯度经执行通路端到端拉开。
        # count 监督由 collator 从 counting_meta.json 的 mp_traj_indices_used 免标注
        # 构造（仅 counting 数据有；seq/PEA 无字段 → 不传 → 走旧路径）。
        use_count_head = model_args.get("use_count_head")
        if use_count_head is None:
            use_count_head = getattr(config, "use_count_head", False)
        self.use_count_head = use_count_head
        config.use_count_head = use_count_head  # 落盘供 eval/续训识别（老 ckpt 无此键→False）
        if self.use_count_head:
            # v7：count 头输入 +1 维结构化计数特征 cnt_sum=Σw_t（memory_small.
            # bank_count_feats——计数是基数函数，检索平均必然摧毁之，逐帧检测
            # 求和才是正确结构先验）；stop_gate 输入 +cnt_sum（门决策 = 比较计数
            # 与 n，把两个可用计数估计都给它：count 头校准滞后时门仍可直接读 Σw）。
            # prog6 定罪：count 头在 concat[fused,retrieved] 上 620 步 count_loss
            # 恒 2.8 先验解 + 门在 [const_count_pred, n] 上只能输出每-episode 常数、
            # 与尾巴乘积 L1 对拉卡在 0.21 无信息均衡。
            self.count_head = nn.Sequential(
                nn.Linear(config.hidden_size * _prog_in_mult + 1, 256),
                nn.GELU(),
                nn.Linear(256, 1),
            )
            self.stop_gate_mlp = nn.Sequential(
                nn.Linear(3, 16),
                nn.GELU(),
                nn.Linear(16, 1),
            )
        self.count_loss_weight = model_args.get("count_loss_weight", 1.0)
        # v6：门 BCE 权重（0=旧行为不监督；prog6 起 counting 用 1.0）
        self.stop_gate_bce_weight = model_args.get("stop_gate_bce_weight", 0.0)

        self.history_preprocessor = nn.Sequential(
            nn.Linear(3, 4096 // 2),
            nn.ReLU(),
            nn.Linear(4096 // 2, 4096),
        )

        self.waypoints_loss_func = torch.nn.L1Loss()
        self.angle_loss_func = CosineDirectionLoss()
        self.waypoint_loss_scale = 1.0
        self.special_token_dict = None
        # key_frame 额外损失权重（λ1 软门控 BCE / λ2 单元对齐 InfoNCE）
        self.gate_loss_weight = model_args.get("gate_loss_weight", 0.5)
        self.align_loss_weight = model_args.get("align_loss_weight", 0.5)
        # mp 决策帧 waypoint loss 加权（1=不加权旧行为；记忆任务用 10）
        self.mp_loss_boost = model_args.get("mp_loss_boost", 1.0)
        # 合成尾巴帧 waypoint loss 降权（1=旧行为）。counting 数据尾巴帧占 ~27% 行，
        # GT scale=0 且方向零向量（cosine 对零向量 GT 恒 1、无梯度）——对死头恢复期
        # 是"躺平到 0"的捷径解，与"飞起来"的主监督直接冲突。0.25 = 保留停止监督
        # 但不让尾巴主导梯度。
        self.tail_waypoint_weight = model_args.get("tail_waypoint_weight", 1.0)
        # progress/done 读出头损失权重与总开关（0/False=旧行为，不计算不保存监督）
        self.progress_loss_weight = model_args.get("progress_loss_weight", 0.0)
        self.done_loss_weight = model_args.get("done_loss_weight", 0.0)
        use_progress_head = model_args.get("use_progress_head")
        if use_progress_head is None:
            use_progress_head = getattr(config, "use_progress_head", False)
        self.use_progress_head = use_progress_head
        config.use_progress_head = use_progress_head  # 落盘供 eval/续训识别（老 ckpt 无此键→False）

        # 训练侧：from_pretrained 传 kwarg 优先；eval 侧：从 checkpoint config 恢复
        # （老 checkpoint config 无此字段 → 默认 waypoint_feat，走原分支，行为不变）
        memory_type = model_args.get("memory_type") or getattr(
            config, "memory_type", "waypoint_feat"
        )
        memory_mode = model_args.get("memory_mode") or getattr(config, "memory_mode", "every_frame")
        memory_gate_init = model_args.get("memory_gate_init")
        if memory_gate_init is None:
            memory_gate_init = getattr(config, "memory_gate_init", 0.0)
        gt_bank_ratio_floor = model_args.get("gt_bank_ratio_floor")
        if gt_bank_ratio_floor is None:
            gt_bank_ratio_floor = getattr(config, "gt_bank_ratio_floor", 0.0)
        config.memory_type = memory_type  # 写回 config，随 checkpoint 落盘供 eval 重建
        config.memory_mode = memory_mode
        config.memory_gate_init = memory_gate_init
        config.gt_bank_ratio_floor = gt_bank_ratio_floor
        self.memory_module = MemorySmall(
            memory_type=memory_type,
            mode=memory_mode,
            batch_size=self.batch_size,
            gate_init=memory_gate_init,
            gt_bank_ratio_floor=gt_bank_ratio_floor,
        )

        # Initialize weights and apply final processing
        self.post_init()
        # wp_mem_proj 零初始化必须在 post_init 之后：post_init 的 _init_weights 会把
        # 所有 nn.Linear 重置为 normal(0, initializer_range)，构造期置零会被覆盖。
        if hasattr(self, "wp_mem_proj"):
            nn.init.zeros_(self.wp_mem_proj.weight)
        # stop_gate_mlp 末层同理（零权重 + bias=4 → 输出恒 σ(4)≈0.982 恒等起步；
        # 零权重下梯度 δ·h 仍非零，先学末层再带动隐藏层）。训练侧 from_pretrained
        # 的 _fast_init 会覆盖构造期置零，缺键时在 train 脚本里兜底重置（同 wp_mem_proj）。
        if getattr(self, "use_count_head", False):
            nn.init.zeros_(self.stop_gate_mlp[-1].weight)
            nn.init.constant_(self.stop_gate_mlp[-1].bias, 4.0)

    def get_special_token_id(self, special_token_dict):
        self.special_token_dict = special_token_dict

    def get_model(self):
        return self.model

    @torch.no_grad()
    def reinit_waypoint_head(self):
        """重置 waypoint 头参数（prog4 死头复活：从死头 checkpoint 续训前调用）。
        分布与 _init_weights 一致（Linear→normal(0, initializer_range)、
        LayerNorm→γ=1/β=0），复活头与"从未打死"的头统计等价。"""
        for mod in (
            self.waypoints_fc,
            self.waypoints_output,
            self.head_norm,
        ):
            for m in mod.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, mean=0.0, std=self.config.initializer_range)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.LayerNorm):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)

    def forward_waypoint(self, hidden_states):
        if self.waypoint_head_v2:
            hidden_states = self.head_norm(hidden_states)
        waypoints_feature = self.waypoints_fc(hidden_states)

        predicted_waypoints = self.waypoints_output(waypoints_feature)
        return predicted_waypoints

    @torch.no_grad()
    def encode_instruction_units(
        self, instructions_units: Optional[List[dict]]
    ) -> Optional[List[List[torch.Tensor]]]:
        """
        Convert tokenized instruction units into 4096-d hidden tensors.

        input:
            instructions_units: list[dict]
                len = B
                each dict:
                    input_ids: [num_units, L]
                    attention_mask: [num_units, L]

        output:
            encoded_units: list[list[Tensor]]
                [B][num_units], each tensor is [4096]

        优先查离线缓存（tools/precompute_unit_embeddings.py 预计算，键 = md5
        of input_ids+attention_mask；LLM 冻结所以嵌入确定）。命中避免训练步内
        跑 7B 前向（省时 + 消除显存碎片源）；未命中在线计算并回填内存缓存。
        """
        if instructions_units is None:
            return None

        cache = getattr(self, "unit_embed_cache", None)

        encoded_units = []

        for item in instructions_units:
            if item is None:
                encoded_units.append([])
                continue

            key = None
            if cache is not None:
                key = unit_cache_key(item["input_ids"], item["attention_mask"])
                if key in cache:
                    unit_vec = cache[key].to(device=self.device, dtype=self.dtype)
                    encoded_units.append([unit_vec[i].detach() for i in range(unit_vec.size(0))])
                    continue

            input_ids = item["input_ids"].to(self.device)
            attention_mask = item["attention_mask"].to(self.device)

            unit_outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,
            )

            unit_hidden = unit_outputs[0]  # [num_units, L, D]

            mask = attention_mask.unsqueeze(-1).to(dtype=unit_hidden.dtype)
            unit_vec = (unit_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

            unit_vec = F.normalize(unit_vec.to(dtype=self.dtype), dim=-1)

            if cache is not None and key is not None:
                cache[key] = unit_vec.detach().cpu()  # 回填（第二 epoch 直接命中）

            encoded_units.append([unit_vec[i].detach() for i in range(unit_vec.size(0))])

        return encoded_units

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,  # no
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,  # False
        output_attentions: Optional[bool] = None,  # no
        output_hidden_states: Optional[bool] = None,  # no
        images: Optional[torch.FloatTensor] = None,
        prompts: Optional[List[str]] = None,
        waypoints: Optional[torch.FloatTensor] = None,  # no
        orientations: Optional[torch.FloatTensor] = None,
        historys: Optional[torch.FloatTensor] = None,
        return_dict: Optional[bool] = None,  # no
        return_waypoints: Optional[bool] = False,  # True
        instructions_units: Optional[List[dict]] = None,
        slot_ids: Optional[torch.Tensor] = None,  # batch 行 → bank 槽位映射
        slot_starts: Optional[torch.Tensor] = None,  # 本步哪些行是新 episode 的第 1 帧
        is_mp: Optional[torch.Tensor] = None,  # [B] 当前帧是否 memory point（key_frame 辅助监督）
        unit_ids: Optional[List[Optional[int]]] = None,  # [B] 当前帧对应的unit下标(非mp帧则为None)
        gate_targets: Optional[
            torch.Tensor
        ] = None,  # [B] 软门控目标（mp=1，邻域 0.5/0.6/0.4/0.2；None 则用 is_mp）
        is_tail: Optional[torch.Tensor] = None,  # [B] 合成尾巴帧标记（不入库、不进 BCE/对齐监督）
        progress_targets: Optional[torch.Tensor] = None,  # [B] 帧进度真值 0→1（首帧0 末帧1 尾巴1）
        done_targets: Optional[torch.Tensor] = None,  # [B] 是否 episode 末点（末真帧/尾巴=1）
        goal_dirs: Optional[torch.Tensor] = None,  # [B,3] 终点方向真值（目标对齐系；|d|<1m 行无效置零）
        goal_scales: Optional[torch.Tensor] = None,  # [B] 终点距离真值（百米单位；尾巴帧=0）
        goal_dir_masks: Optional[torch.Tensor] = None,  # [B] 方向损失掩码（终点距离>1m 才有方向监督）
        count_labels: Optional[torch.Tensor] = None,  # [B] 已飞过目标类地标数真值（v5 count 头 L1 监督）
        count_targets: Optional[torch.Tensor] = None,  # [B] 目标计数 n（v5 stop_gate 输入；eval 由 wrapper 注入）
    ) -> Union[Tuple, CausalLMOutputWithPastUAV]:
        # import pdb; pdb.set_trace()
        output_attentions = (
            output_attentions if output_attentions is not None else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if not self.training:
            if images[0].device != self.device:
                if type(images) is not list:
                    images = images.to(device=self.device)
                else:
                    images = [image.to(device=self.device) for image in images]
            if input_ids.device != self.device:
                input_ids = input_ids.to(device=self.device)
            if attention_mask.device != self.device:
                attention_mask = attention_mask.to(device=self.device)
            if labels.device != self.device:
                labels = labels.to(device=self.device)

        # import ipdb; ipdb.set_trace()
        if type(images) is not list:
            images = images.to(dtype=self.dtype)
        else:
            images = [image.to(dtype=self.dtype) for image in images]

        # 前向分相计时（诊断用）：hist=history预处理 prep=多模态拼接(含ViT/QFormer)
        # llm=主干前向 mem=记忆模块(含units编码)。每 20 个 micro-forward 打印一次。
        import time as _time

        _t0 = _time.perf_counter()

        history_embeds = []

        for idx in range(len(historys)):
            history = historys[idx]
            info = history.view(-1, 3).to(self.history_preprocessor[0].weight.dtype)
            history_embed = self.history_preprocessor(info)
            history_embeds.append(history_embed)

        _t1 = _time.perf_counter()
        input_ids, attention_mask, past_key_values, inputs_embeds, labels = (
            self.prepare_inputs_labels_for_multimodal(
                input_ids,
                attention_mask,
                past_key_values,
                labels,
                images,
                prompts=prompts,
                historys=history_embeds,
                special_token_dict=self.special_token_dict,
            )
        )
        inputs_embeds = inputs_embeds.to(dtype=self.waypoint_emb.weight.dtype)
        inputs_embeds[labels == WAYPOINT_LABEL_TOKEN] = self.waypoint_emb.weight

        _t2 = _time.perf_counter()
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        # import pdb
        # pdb.set_trace()
        _t3 = _time.perf_counter()
        hidden_states = outputs[0]  # [2, 299, 4096] [B, N, D]
        aux_gate_loss, aux_align_loss = None, None
        """----------- memory module ---------"""
        if slot_ids is not None:
            if (
                self.memory_module.memory_type == "waypoint_feat"
                and self.memory_module.mode == "every_frame"
            ):
                raw_wp = hidden_states[labels == WAYPOINT_LABEL_TOKEN]  # [B, D]

                if slot_starts is not None:
                    new_slots = slot_ids[slot_starts].tolist()  # slots where new episode starts
                    if new_slots:
                        self.memory_module.reset_memory(
                            new_slots
                        )  # reset the memory of new episodes' slots

                fused_wp, retrieved_wp = self.memory_module.integrate_memory(raw_wp)
                wp_proj = self.wp_mem_proj(retrieved_wp)  # v3 记忆直连（零初始化起步）
                predicted_waypoints = self.forward_waypoint(fused_wp + wp_proj)
                self.memory_module.store_memory(raw_wp)
                if self.training:
                    with torch.no_grad():
                        self._last_mem_mag = (fused_wp - raw_wp).abs().mean()
                        self._last_wp_proj_mag = wp_proj.abs().mean()

            elif (
                self.memory_module.memory_type == "hidden_states"
                and self.memory_module.mode == "every_frame"
            ):
                obs_counts = (labels == OBS_LABEL_TOKEN).sum(dim=1)
                assert (
                    int(obs_counts.min().item()) == int(obs_counts.max().item())
                    and int(obs_counts[0].item()) > 0
                ), f"各行 obs token 数不一致（pad 行错位？）: {obs_counts.tolist()}"
                n_obs = int(obs_counts[0].item())

                obs_hidden_states = hidden_states[labels == OBS_LABEL_TOKEN].view(
                    hidden_states.shape[0], n_obs, -1
                )  # [B, n, D]
                raw_wp = hidden_states[labels == WAYPOINT_LABEL_TOKEN]  # [B, D]

                if slot_starts is not None:
                    new_slots = slot_ids[slot_starts].tolist()
                    if new_slots:
                        self.memory_module.reset_memory(new_slots)

                fused_wp, retrieved_wp = self.memory_module.integrate_memory(raw_wp)
                wp_proj = self.wp_mem_proj(retrieved_wp)  # v3 记忆直连（零初始化起步）
                predicted_waypoints = self.forward_waypoint(fused_wp + wp_proj)
                self.memory_module.store_memory(obs_hidden_states)
                if self.training:
                    with torch.no_grad():
                        self._last_mem_mag = (fused_wp - raw_wp).abs().mean()

            elif (
                self.memory_module.memory_type == "hidden_states"
                and self.memory_module.mode == "key_frame"
            ):
                slot_list = slot_ids.tolist()
                obs_hidden_states = hidden_states[labels == OBS_LABEL_TOKEN].view(
                    hidden_states.shape[0], -1, hidden_states.shape[-1]
                )  # [B, n, D]
                raw_wp = hidden_states[labels == WAYPOINT_LABEL_TOKEN]  # [B, D]

                if slot_starts is not None:
                    new_slots = slot_ids[slot_starts].tolist()
                    if new_slots:
                        self.memory_module.reset_memory(new_slots)
                # units 注册与 reset 解耦（每步注册，set_units 幂等：同一 episode
                # 的每行携带同一 units 文本，重写同值）。resume 时 HF 的数据跳过
                # （skip_first_batches）不经过 forward，跨断点在飞的 episode 会错过
                # frame==1 行的注册窗口，slot 无 units → w≡σ(20)=1、BCE/InfoNCE
                # 全跳过（实测 resume 后 gate_loss/align_loss 恒 0）——每步注册
                # 使其在本步即自愈，不再等下一次 episode 换代
                if instructions_units is not None:
                    encoded_instructions_units = self.encode_instruction_units(
                        instructions_units
                    )  # [B][num_units][D]，no_grad + detach
                    if encoded_instructions_units is not None:
                        self.memory_module.set_units(slot_list, encoded_instructions_units)

                gate_logits = self.memory_module.compute_gate(obs_hidden_states, slot_list)  # [B]
                w_now = torch.sigmoid(gate_logits)

                fused_wp, retrieved_wp = self.memory_module.integrate_memory(raw_wp, w=w_now)
                wp_proj = self.wp_mem_proj(retrieved_wp)  # v3 记忆直连（零初始化起步）
                predicted_waypoints = self.forward_waypoint(fused_wp + wp_proj)
                # 合成尾巴帧（episode_tail_steps 重复末帧）不入库：同一特征重复 25 份
                # 会垄断检索，且 mp 帧的尾巴会向 GT bank 重复写入
                store_mask = (is_tail == 0) if is_tail is not None else None
                self.memory_module.store_memory(
                    obs_hidden_states, w_now, is_mp=is_mp, store_mask=store_mask
                )  # is_mp 仅用于 GT bank 写入

                # 训练健康监测（llava_trainer 随 loss 日志输出；瞬时值不做步间平均）
                if self.training:
                    with torch.no_grad():
                        self._last_w_mean = w_now.mean()
                        self._last_mem_mag = (fused_wp - raw_wp).abs().mean()
                        self._last_wp_proj_mag = wp_proj.abs().mean()

                # 额外损失，训练时且带 mp 标签时才有
                if is_mp is not None:
                    units_mask = torch.tensor(
                        [
                            self.memory_module.encoded_instructions_units[s] is not None
                            for s in slot_list
                        ],
                        device=gate_logits.device,
                        dtype=torch.bool,
                    )  # [B]
                    if is_tail is not None:
                        # 尾巴帧与真末帧特征完全相同但不是决策点，BCE/对齐监督均剔除
                        units_mask = units_mask & (is_tail == 0)
                    if units_mask.any():
                        aux_gate_loss = self.memory_module.gate_loss(
                            gate_logits[units_mask],
                            (gate_targets if gate_targets is not None else is_mp)[units_mask],
                        )  # 软目标：mp=1，邻域 0.5/0.6/0.4/0.2
                    if unit_ids is not None:
                        if is_tail is not None:
                            unit_ids = [
                                u if t == 0 else None for u, t in zip(unit_ids, is_tail.tolist())
                            ]
                        # 注意保留行→槽位映射（当前 slot_ids 恒为 [0..B-1]，两者恰好相等）
                        aux_align_loss = self.memory_module.alignment_loss(
                            obs_hidden_states.mean(dim=1),
                            [self.memory_module.encoded_instructions_units[s] for s in slot_list],
                            unit_ids,
                        )

            elif (
                self.memory_module.memory_type == "waypoint_feat"
                and self.memory_module.mode == "key_frame"
            ):
                # 封存：软门控/单元对齐依赖 obs 级记忆内容，key_frame 只支持 hidden_states
                raise NotImplementedError("key_frame mode only supports memory_type=hidden_states")
            else:
                raise NotImplementedError(
                    f"Unsupported memory_type={self.memory_module.memory_type} "
                    f"and mode={self.memory_module.mode}"
                )
            """----------------------------------------------------------"""
        else:
            """----------- original module without memory ---------"""
            waypoints_feat = hidden_states[labels == WAYPOINT_LABEL_TOKEN]  # [2, 4096] [B, D]
            predicted_waypoints = self.forward_waypoint(waypoints_feat)
            """----------------------------------------------------------"""

        # head 健康监测：waypoints_fc 首层 ReLU 存活率。≈0 意味着 head 输入分布把整层
        # 打死（预测退化为常数），gate/检索参数的主损失梯度随之恒为 0——2026-09 memB2
        # 事故根源，此前无任何日志可观测。随 _last_loss_components 进终端/wandb。
        if self.training:
            with torch.no_grad():
                _head_in = fused_wp if slot_ids is not None else waypoints_feat
                _pre = self.waypoints_fc[0](_head_in.detach())
                self._last_head_alive = (_pre > 0).float().mean()

        # progress/done 读出：训练时计算 L1/BCE 损失（targets 由 collator 逐帧提供，
        # 免标注——末真帧+尾巴帧即"任务终点"）；eval 时只暂存 done 概率供诊断。
        # 记忆分支输入 = concat[fused_wp, retrieved]：retrieved 不经 gate·w 抑制，
        # done/progress 梯度直达 memory_attn/检索偏置（见 __init__ 的 v1 教训注释）。
        aux_progress_loss, aux_done_loss = None, None
        if getattr(self, "use_progress_head", False):
            if slot_ids is not None:
                _pd_in = torch.cat([fused_wp, retrieved_wp], dim=-1)  # [B, 2D]
            else:
                _pd_in = waypoints_feat
            _pd = self.progress_head(_pd_in).float()  # [B, 2]（bf16→fp32 算损失）
            with torch.no_grad():
                self._last_done_probs = torch.sigmoid(_pd[:, 1]).detach()  # [B]
            if self.training:
                if progress_targets is not None:
                    aux_progress_loss = F.l1_loss(
                        torch.sigmoid(_pd[:, 0]), progress_targets.to(_pd.dtype)
                    )
                if done_targets is not None:
                    aux_done_loss = F.binary_cross_entropy_with_logits(
                        _pd[:, 1], done_targets.to(_pd.dtype)
                    )

        # v3：goal-vector 读出（输入=retrieved，结构性只依赖记忆；无记忆分支不参与）。
        # 损失形式与 waypoint 监督一致：方向 cosine（终点距离<1m 的行无效——尾巴帧
        # 位移≈0 方向未定义）+ 尺度 L1（百米单位）。eval 只暂存预测供诊断。
        aux_goal_loss = None
        if getattr(self, "use_goal_head", False) and slot_ids is not None:
            _gd = self.goal_head(retrieved_wp).float()  # [B, 4]（bf16→fp32 算损失）
            with torch.no_grad():
                self._last_goal_scale_pred = _gd[:, 3].detach()  # [B]（诊断用）
            if self.training:
                _l1 = None
                if goal_scales is not None:
                    _l1 = F.l1_loss(_gd[:, 3], goal_scales.to(_gd.dtype))
                _cos = None
                if goal_dirs is not None and goal_dir_masks is not None:
                    _mask = goal_dir_masks.to(_gd.dtype)
                    if _mask.sum() > 0:
                        _cos_row = 1 - F.cosine_similarity(
                            _gd[:, :3], goal_dirs.to(_gd.dtype), dim=-1
                        )
                        _cos = (_cos_row * _mask).sum() / _mask.sum().clamp(min=1.0)
                if _cos is not None:
                    aux_goal_loss = _cos
                if _l1 is not None:
                    aux_goal_loss = _l1 if aux_goal_loss is None else aux_goal_loss + _l1

        # v5：count 读出 + stop_gate 执行接线（见 __init__ 注释）。count_targets（n）
        # 注入才接门：eval/执行输出走 _pred_exec（scale×门）；训练的 waypoint 损失
        # 用 raw/按行混合（见损失块的 v6 拆分——停止梯度不得经乘积打回头）。
        # 未注入（非 counting 数据/老 wrapper）→ 不接门，行为与旧模型逐位一致。
        aux_count_loss = None
        aux_stopbce_loss = None
        _stop_gate_mean = None
        _gate_for_loss = None  # 非 detach 门（尾巴行乘积监督用）
        _pred_exec = None  # 执行副本（scale×门）
        if getattr(self, "use_count_head", False) and slot_ids is not None:
            # v7 结构化计数特征：cnt_sum = Σ_t w_t（自库逐帧地标检测分数求和；
            # detach——count L1 只校准读出头，不与 scorer 的 is_mp BCE 对拉）
            _cnt_feat = self.memory_module.bank_count_feats(
                slot_list, device=fused_wp.device
            )  # [B, 1] fp32
            with torch.no_grad():
                self._last_cnt_sum = _cnt_feat.detach().reshape(-1)  # [B]（诊断/探针）
            _cd_in = torch.cat(
                [fused_wp, retrieved_wp, _cnt_feat.to(fused_wp.dtype)], dim=-1
            )  # [B, 2D+1]：progress 头同源 + 结构化计数
            _count_pred = self.count_head(_cd_in).float().squeeze(-1)  # [B]
            with torch.no_grad():
                self._last_count_pred = _count_pred.detach()  # [B]（诊断/探针用）
            if self.training and count_labels is not None:
                aux_count_loss = F.l1_loss(_count_pred, count_labels.to(_count_pred.dtype))
            if count_targets is not None:
                _ct = count_targets.to(_count_pred.dtype).view(-1)
                # 输入须 cast 到模块 dtype（eval/bf16 下 fp32 输入撞 bf16 权重会炸；
                # count/n 为小整数，bf16 精确可表，无精度损失）
                _g_in = torch.stack(
                    [_count_pred, _cnt_feat.view(-1), _ct], dim=-1
                ).to(self.stop_gate_mlp[-1].weight.dtype)  # [B, 3]
                _gate_logit = self.stop_gate_mlp(_g_in).float().squeeze(-1)  # [B]
                _gate = torch.sigmoid(_gate_logit)  # [B]
                with torch.no_grad():
                    self._last_stop_gate = _gate.detach()  # [B]（诊断/探针用）
                _stop_gate_mean = _gate.detach().mean()
                _gate_for_loss = _gate
                if self.training and count_labels is not None:
                    # v6 门直接 BCE：target = 还没数够（count<n）为 1（开=飞）。
                    # 三个乘积损失给不了的优点：(a) 逐帧稠密（每行都有标签，不只
                    # 尾巴 27%）；(b) 标签来自 GT count，不依赖 count_pred 质量
                    # （与 count L1 共训，count 头有判别力后门自动可分）；(c)
                    # BCE-with-logits 梯度无 σ(4)·σ'(4) 乘积饱和（prog5 定罪：
                    # 1392 步门 b 仅 4.000→3.984，乘积通路梯度≈0）。
                    aux_stopbce_loss = F.binary_cross_entropy_with_logits(
                        _gate_logit,
                        (count_labels.to(_gate_logit.dtype).view(-1) < _ct).to(
                            _gate_logit.dtype
                        ),
                    )
                # 执行接线：仅 scale 通道乘门（方向不变），fp32 提升避免 bf16 精度损失
                _m = torch.ones(
                    predicted_waypoints.shape[0],
                    4,
                    device=predicted_waypoints.device,
                    dtype=_gate.dtype,
                )
                _m[:, 3] = _gate
                _pred_exec = predicted_waypoints.float() * _m

        _t4 = _time.perf_counter()
        acc = getattr(self, "_fwd_phase_acc", None)
        if acc is None:
            acc = self._fwd_phase_acc = {
                "hist": 0.0,
                "prep": 0.0,
                "llm": 0.0,
                "mem": 0.0,
                "n": 0,
            }
        acc["hist"] += _t1 - _t0
        acc["prep"] += _t2 - _t1
        acc["llm"] += _t3 - _t2
        acc["mem"] += _t4 - _t3
        acc["n"] += 1
        if acc["n"] % 20 == 0:
            import os as _os

            _r = _os.environ.get("LOCAL_RANK", "-1")
            # bank 长度统计：T 失控（OOM 嫌疑）会在此直接现形
            _banks = [
                (b.shape[0] if b is not None else 0)
                for b in (
                    getattr(self, "memory_module", None).bank
                    if hasattr(self, "memory_module")
                    else []
                )
                or []
            ]
            # _obs_n = obs_hidden_states.shape[1] if slot_ids is not None else -1
            # print(
            #     f"[fwd-phase r{_r}] micro-fwds={acc['n']}: "
            #     f"hist={acc['hist']:.1f}s prep={acc['prep']:.1f}s "
            #     f"llm={acc['llm']:.1f}s mem={acc['mem']:.1f}s "
            #     f"bankT={_banks} obs_n={_obs_n} / 20",
            #     flush=True,
            # )
            for _k in ("hist", "prep", "llm", "mem"):
                acc[_k] = 0.0

        """----------- memory small ---------"""
        # raw_wp = hidden_states[labels == WAYPOINT_LABEL_TOKEN]  # [B, D]
        # self.memory_small.reset_memory(slot_ids)
        # fused_wp = self.memory_small.integrate_memory(raw_wp)  # [B, D]
        # predicted_waypoints = self.forward_waypoint(fused_wp)
        # self.memory_small.store_memory(raw_wp)
        """----------- memory small ---------"""

        """--------- memory test ---------"""
        # B = hidden_states.shape[0]
        # D = hidden_states.shape[-1]

        # self.memory_module.debug_print()
        # if reset_memory:
        #     pdb.set_trace()
        #     self.memory_module.reset_memory(self.encode_instruction_units(instructions_units))

        # self.memory_module.debug_retrieve()

        # if instructions_units is not None:
        #     self.memory_module.store_memory(waypoints_feat.view(B, -1, D))
        """--------- memory test ---------"""

        """----------- memory module ---------"""
        # B = hidden_states.shape[0]
        # D = hidden_states.shape[-1]

        # raw_waypoints_feat = hidden_states[labels == WAYPOINT_LABEL_TOKEN]
        # raw_waypoints_feat = raw_waypoints_feat.view(B, -1, D)  # [B, N_wp, D]

        # if reset_memory and instructions_units is not None:
        #     encoded_instruction_units = self.encode_instruction_units(instructions_units)
        #     self.memory_module.reset_memory(encoded_instruction_units)

        # memory_waypoints_feat = raw_waypoints_feat

        # if (
        #     instructions_units is not None
        #     and self.memory_module.memory_bank is not None
        #     and self.memory_module.memory_bank.shape[1] > 0
        # ):
        #     memory_waypoints_feat = self.memory_module.retrieve_memory(raw_waypoints_feat)

        # waypoints_feat = memory_waypoints_feat.reshape(-1, D)
        # predicted_waypoints = self.forward_waypoint(waypoints_feat)

        # if instructions_units is not None:
        #     self.memory_module.store_memory(raw_waypoints_feat)
        """----------- memory module ---------"""

        if waypoints is None and return_waypoints:
            # v6：eval/执行输出 = 门控副本（无门时即 raw，旧行为）
            return _pred_exec if _pred_exec is not None else predicted_waypoints

        loss = None

        assert len(torch.where(labels == WAYPOINT_LABEL_TOKEN)[0]) == waypoints.shape[0]
        if waypoints is not None:
            predicted_waypoints = predicted_waypoints.float()
            # v6 监督通路拆分（prog5 头塌定罪：tail 1.0 + 门 σ(4) 饱和冻结 →
            # 27% 行"scale→0"梯度全砸头，16 步 head_alive 0.32→0.17、scale 输出
            # 塌到精确 0、eval 全悬停）。非尾巴行监督 RAW scale——头的"飞"监督与
            # prog4 健康区完全一致，停止梯度不经乘积打回头（躺平在数学上不可能：
            # 没有任何行把 scale_wp 往下推）；尾巴行监督 detach(raw)×gate——
            # 梯度只进 stop_gate/count_head（"教停"的行对头零暴露）。
            # v7：tail_waypoint_weight=0.0（prog6 定罪：尾巴乘积 L1 梯度∝raw≈2
            # 与门 BCE 对拉，count_pred 还是常数时门卡 0.21 无信息均衡）——尾巴行
            # 整行 ×0，乘积项梯度归零，BCE（逐帧稠密）成为门唯一老师。
            _scale_for_loss = predicted_waypoints[:, 3]
            if _gate_for_loss is not None and is_tail is not None:
                _scale_for_loss = torch.where(
                    is_tail.to(torch.bool),
                    predicted_waypoints[:, 3].detach() * _gate_for_loss,
                    predicted_waypoints[:, 3],
                )
            if self.use_angle_and_norm_loss:
                _boost_on = is_mp is not None and self.mp_loss_boost != 1.0
                _tail_on = is_tail is not None and self.tail_waypoint_weight != 1.0
                if _boost_on or _tail_on:
                    # 行级权重 = mp 决策帧加权（boost：记忆需求集中在决策点）×
                    # 尾巴帧降权（tail_waypoint_weight<1：尾巴 GT scale=0、方向零向量
                    # → cosine 恒 1 无梯度，是"躺平到 0"的捷径解）。两者可叠加，
                    # 任一开启才走加权分支；全 1.0 保持旧路径逐位不变。
                    _w = torch.ones_like(predicted_waypoints[:, 3])
                    if _boost_on:
                        _w = _w + is_mp.to(_w.dtype) * (self.mp_loss_boost - 1.0)
                    if _tail_on:
                        _w = _w * (
                            1.0 - is_tail.to(_w.dtype) * (1.0 - self.tail_waypoint_weight)
                        )
                    scale_row = (_scale_for_loss - waypoints[:, 3]).abs()
                    cos_row = 1 - F.cosine_similarity(
                        predicted_waypoints[:, :3], waypoints[:, :3], dim=-1
                    )
                    waypoint_loss = self.waypoint_loss_scale * (scale_row * _w).mean()
                    angle_loss = self.waypoint_loss_scale * (cos_row * _w).mean()
                else:
                    waypoint_loss = self.waypoint_loss_scale * self.waypoints_loss_func(
                        _scale_for_loss, waypoints[:, 3]
                    )
                    angle_loss = self.waypoint_loss_scale * self.angle_loss_func(
                        predicted_waypoints[:, :3], waypoints[:, :3]
                    )
                loss = waypoint_loss + angle_loss
            else:
                loss = self.waypoint_loss_scale * self.waypoints_loss_func(
                    predicted_waypoints, waypoints
                )

            # key_frame 辅助损失：软门控 BCE + 单元对齐 InfoNCE
            if aux_gate_loss is not None:
                loss = loss + self.gate_loss_weight * aux_gate_loss
            if aux_align_loss is not None:
                loss = loss + self.align_loss_weight * aux_align_loss
            # progress/done 读出损失（结构上强制用记忆的任务信号）
            if aux_progress_loss is not None:
                loss = loss + self.progress_loss_weight * aux_progress_loss
            if aux_done_loss is not None:
                loss = loss + self.done_loss_weight * aux_done_loss
            # v3 goal-vector 损失（稠密、免标注、原理上只能靠记忆解的几何监督）
            if aux_goal_loss is not None:
                loss = loss + self.goal_loss_weight * aux_goal_loss
            # v5 count 损失（稠密逐帧：给记忆通路的强任务压力，见 __init__ 注释）
            if aux_count_loss is not None:
                loss = loss + self.count_loss_weight * aux_count_loss
            # v6 门 BCE（稠密直接监督，绕开 σ(4) 乘积饱和，见 forward 注释）
            if aux_stopbce_loss is not None:
                loss = loss + self.stop_gate_bce_weight * aux_stopbce_loss

            # 损失分量暂存（llava_trainer 读取后随 loss 一起进终端日志/wandb）
            self._last_loss_components = {
                "waypoint_loss": waypoint_loss.detach().clone(),
                "gate_loss": (
                    aux_gate_loss.detach().clone()
                    if aux_gate_loss is not None
                    else hidden_states.new_zeros(())
                ),
                "align_loss": (
                    aux_align_loss.detach().clone()
                    if aux_align_loss is not None
                    else hidden_states.new_zeros(())
                ),
                "progress_loss": (
                    aux_progress_loss.detach().clone()
                    if aux_progress_loss is not None
                    else hidden_states.new_zeros(())
                ),
                "done_loss": (
                    aux_done_loss.detach().clone()
                    if aux_done_loss is not None
                    else hidden_states.new_zeros(())
                ),
                "goal_loss": (
                    aux_goal_loss.detach().clone()
                    if aux_goal_loss is not None
                    else hidden_states.new_zeros(())
                ),
                "count_loss": (
                    aux_count_loss.detach().clone()
                    if aux_count_loss is not None
                    else hidden_states.new_zeros(())
                ),
                "stopbce_loss": (
                    aux_stopbce_loss.detach().clone()
                    if aux_stopbce_loss is not None
                    else hidden_states.new_zeros(())
                ),
                # v5 stop_gate 均值（恒等起步 σ(4)≈0.982；接近第 n 个地标时应被
                # 尾巴监督拉向 0——门真正开始关断的判据）
                "stop_gate": (
                    _stop_gate_mean.detach().clone()
                    if _stop_gate_mean is not None
                    else hidden_states.new_zeros(())
                ),
                # 训练健康仪表（瞬时值）：head_alive=ReLU 存活率；mem_mag=|fused-raw|
                # （记忆注入幅度）；w_mean=当前帧软门控均值（scorer 健康度）；
                # wp_proj_mag=waypoint 头记忆直连的注入幅度（v3 从 0 起步，被任务
                # 信号推开则上升——waypoint 头真正开始用记忆的判据）
                "head_alive": self._last_head_alive.detach().clone(),
                "mem_mag": getattr(self, "_last_mem_mag", hidden_states.new_zeros(())).detach(),
                "w_mean": getattr(self, "_last_w_mean", hidden_states.new_zeros(())).detach(),
                "wp_proj_mag": getattr(
                    self, "_last_wp_proj_mag", hidden_states.new_zeros(())
                ).detach(),
            }

        if return_waypoints:
            return loss, predicted_waypoints

        if not return_dict:
            output = (waypoints_feat,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPastUAVMulLoss(
            loss=loss,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        **kwargs,
    ):
        if past_key_values:
            input_ids = input_ids[:, -1:]

        # if `inputs_embeds` are passed, we only want to use them in the 1st generation step
        if inputs_embeds is not None and past_key_values is None:
            model_inputs = {"inputs_embeds": inputs_embeds}
        else:
            model_inputs = {"input_ids": input_ids}

        model_inputs.update(
            {
                "past_key_values": past_key_values,
                "use_cache": kwargs.get("use_cache"),
                "attention_mask": attention_mask,
                "images": kwargs.get("images", None),
            }
        )
        return model_inputs


AutoConfig.register("llava", LlavaConfig)
AutoModelForCausalLM.register(LlavaConfig, LlavaLlamaAttForCausalLM)
