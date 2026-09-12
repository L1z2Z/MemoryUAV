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

        # 训练侧：from_pretrained 传 kwarg 优先；eval 侧：从 checkpoint config 恢复
        # （老 checkpoint config 无此字段 → 默认 waypoint_feat，走原分支，行为不变）
        memory_type = model_args.get("memory_type") or getattr(
            config, "memory_type", "waypoint_feat"
        )
        memory_mode = model_args.get("memory_mode") or getattr(config, "memory_mode", "every_frame")
        config.memory_type = memory_type  # 写回 config，随 checkpoint 落盘供 eval 重建
        config.memory_mode = memory_mode
        self.memory_module = MemorySmall(
            memory_type=memory_type,
            mode=memory_mode,
            batch_size=self.batch_size,
        )

        # Initialize weights and apply final processing
        self.post_init()

    def get_special_token_id(self, special_token_dict):
        self.special_token_dict = special_token_dict

    def get_model(self):
        return self.model

    def forward_waypoint(self, hidden_states):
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
        """
        if instructions_units is None:
            return None

        encoded_units = []

        for item in instructions_units:
            if item is None:
                encoded_units.append([])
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

        history_embeds = []

        for idx in range(len(historys)):
            history = historys[idx]
            info = history.view(-1, 3).to(self.history_preprocessor[0].weight.dtype)
            history_embed = self.history_preprocessor(info)
            history_embeds.append(history_embed)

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
        hidden_states = outputs[0]  # [2, 299, 4096] [B, N, D]
        aux_gate_loss, aux_align_loss = None, None
        if slot_ids is not None:
            if (
                self.memory_module.memory_type == "waypoint_feat"
                and self.memory_module.mode == "every_frame"
            ):
                raw_wp = hidden_states[labels == WAYPOINT_LABEL_TOKEN]  # [B, D]
                if slot_starts is not None:
                    new_slots = slot_ids[slot_starts].tolist()  # 本步新 ep 顶入的槽位
                    if new_slots:
                        self.memory_module.reset_memory(new_slots)  # 只清这些槽
                fused_wp = self.memory_module.integrate_memory(raw_wp)
                predicted_waypoints = self.forward_waypoint(fused_wp)
                self.memory_module.store_memory(raw_wp)
            elif (
                self.memory_module.memory_type == "hidden_states"
                and self.memory_module.mode == "every_frame"
            ):
                # 布尔索引返回展平的 [B*n, D]：先确认每行 obs token 数一致，再 view 回 [B, n, D]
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
                fused_wp = self.memory_module.integrate_memory(raw_wp)
                predicted_waypoints = self.forward_waypoint(fused_wp)
                self.memory_module.store_memory(obs_hidden_states)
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
                        if instructions_units is not None:
                            # 新 episode：编码 instruction units 并缓存到对应槽位
                            encoded_instructions_units = self.encode_instruction_units(
                                instructions_units
                            )  # [B][num_units][D]，no_grad + detach
                            if encoded_instructions_units is not None:
                                self.memory_module.set_units(slot_list, encoded_instructions_units)

                gate_logits = self.memory_module.compute_gate(obs_hidden_states, slot_list)  # [B]

                fused_wp = self.memory_module.integrate_memory(raw_wp)
                predicted_waypoints = self.forward_waypoint(fused_wp)
                self.memory_module.store_memory(obs_hidden_states, torch.sigmoid(gate_logits))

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
                    if units_mask.any():
                        aux_gate_loss = self.memory_module.gate_loss(
                            gate_logits[units_mask], is_mp[units_mask]
                        )
                    if unit_ids is not None:
                        # 注意保留行→槽位映射（当前 slot_ids 恒为 [0..B-1]，两者恰好相等）
                        aux_align_loss = self.memory_module.alignment_loss(
                            obs_hidden_states.mean(dim=1),
                            [
                                self.memory_module.encoded_instructions_units[s]
                                for s in slot_list
                            ],
                            unit_ids,
                        )
            elif (
                self.memory_module.memory_type == "waypoint_feat"
                and self.memory_module.mode == "key_frame"
            ):
                # 封存：软门控/单元对齐依赖 obs 级记忆内容，key_frame 只支持 hidden_states
                raise NotImplementedError("key_frame mode only supports memory_type=hidden_states")
        else:
            """----------- original module without memory ---------"""
            waypoints_feat = hidden_states[labels == WAYPOINT_LABEL_TOKEN]  # [2, 4096] [B, D]
            predicted_waypoints = self.forward_waypoint(waypoints_feat)
            """----------------------------------------------------------"""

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
            return predicted_waypoints

        loss = None

        assert len(torch.where(labels == WAYPOINT_LABEL_TOKEN)[0]) == waypoints.shape[0]
        if waypoints is not None:
            predicted_waypoints = predicted_waypoints.float()
            if self.use_angle_and_norm_loss:
                waypoint_loss = self.waypoint_loss_scale * self.waypoints_loss_func(
                    predicted_waypoints[:, 3], waypoints[:, 3]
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

            # 损失分量暂存（llava_trainer 读取后随 loss 一起进终端日志/wandb）
            self._last_loss_components = {
                "waypoint_loss": waypoint_loss.detach().clone(),
                "gate_loss": (
                    aux_gate_loss.detach().clone() if aux_gate_loss is not None
                    else hidden_states.new_zeros(())
                ),
                "align_loss": (
                    aux_align_loss.detach().clone() if aux_align_loss is not None
                    else hidden_states.new_zeros(())
                ),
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
        self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None, **kwargs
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
