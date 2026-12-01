from llamavid.train.llama_flash_attn_monkey_patch import replace_llama_attn_with_flash_attn

replace_llama_attn_with_flash_attn()
# Adopted from https://github.com/lm-sys/FastChat. Below is the original copyright:
# Adopted from tatsu-lab@stanford_alpaca. Below is the original copyright:
#    Copyright 2023 Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li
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
# ------------------------------------------------------------------------
# Modified from LLaVA (https://github.com/haotian-liu/LLaVA)
# ------------------------------------------------------------------------
import os
import copy
import random
from dataclasses import dataclass, field
import json
import logging
import pathlib
from typing import Dict, Optional, Sequence, List
import pickle
import math
import time
from collections import deque

import torch

import transformers

from llamavid.constants import (
    IGNORE_INDEX,
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IM_END_TOKEN,
    WAYPOINT_INPUT_TOKEN,
    WAYPOINT_LABEL_TOKEN,
    DEFAULT_WP_TOKEN,
    DEFAULT_HISTORY_TOKEN,
    WP_TOKEN_INDEX,
    HIS_TOKEN_INDEX,
)
from torch.utils.data import Dataset
from llamavid.train.llava_trainer import LLaVATrainer

from llamavid import conversation as conversation_lib
from llamavid.model import *
from llava.mm_utils import tokenizer_image_token

from PIL import Image
import numpy as np
from decord import VideoReader, cpu

local_rank = None


def rank0_print(*args):
    if local_rank == 0:
        print(*args)


def rotation_matrix_from_vector(x, y):
    v_x = np.array([x, y, 0])
    # 记忆任务存在"终点回到起点"的 episode（position_env_action 返航设计，约 13%）：
    # 此时 (x,y)=(0,0)，直接归一化会 0/0=NaN 污染整条 episode 的所有帧。
    # 退化时回退到单位阵（轨迹已是起点系坐标，语义为沿用起飞朝向的参考系）。
    if np.linalg.norm(v_x) < 1e-6:
        return np.eye(3)
    v_x = v_x / np.linalg.norm(v_x)
    v_y = np.array([-v_x[1], v_x[0], 0])
    v_y = v_y / np.linalg.norm(v_y)
    v_z = np.array([0, 0, 1])
    rotation_matrix = np.column_stack((v_x, v_y, v_z))
    return rotation_matrix


def transform_point(point, rotation_matrix):
    return np.dot(point, rotation_matrix)


def waypoint2angle(waypoints):
    angle_and_norm = []
    for waypoint in waypoints:
        norm = np.linalg.norm(waypoint)
        angle = waypoint / (norm + 1e-6)
        angle_and_norm.append([angle[0], angle[1], angle[2], norm])
    return np.array(angle_and_norm)


HISTORY_WINDOW = 50  # 默认值；train() 启动时用 --history_window 覆盖（1=只留当前位置）
# 记忆 episode 最长 ~900 帧，全量 history 会让 prompt 随进度线性膨胀到 1500+ tokens
# （激活峰值随 episode 深度翻倍 = 反复 OOM 的根因），窗口化后 prompt 恒定 ~680 tokens。

BLIND_POSITION = False  # 位置盲化：train() 启动时用 --blind_position 覆盖（与 eval 侧同参）


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="facebook/opt-125m")
    version: Optional[str] = field(default="v0")
    freeze_backbone: bool = field(default=False)
    tune_mm_mlp_adapter: bool = field(default=False)
    tune_waypoint_predictor: bool = field(default=True)
    tune_memory_module: bool = field(default=False)
    memory_type: Optional[str] = field(default=None)  # "waypoint_feat" or "hidden_states"
    memory_mode: Optional[str] = field(default=None)  # "every_frame" or "key_frame"
    gate_loss_weight: float = field(default=0.5)  # key_frame 软门控 BCE 权重 λ1
    align_loss_weight: float = field(default=0.5)  # key_frame 单元对齐 InfoNCE 权重 λ2
    use_progress_head: bool = field(
        default=False
    )  # progress/done 读出头（False=旧行为：不建损失、eval 不读概率）
    progress_loss_weight: float = field(default=0.5)  # progress L1 权重（帧进度 0→1）
    done_loss_weight: float = field(default=1.0)  # done BCE 权重（末真帧+尾巴=任务终点）
    use_goal_head: bool = field(
        default=False
    )  # v3 goal-vector 读出头（输入=retrieved 只依赖记忆；False=旧行为不建头不监督）
    goal_loss_weight: float = field(
        default=0.5
    )  # goal 损失权重（终点方向 cosine + 距离 L1，稠密免标注）
    unit_embed_cache_path: Optional[str] = field(
        default=None
    )  # 离线 units 嵌入缓存（tools/precompute_unit_embeddings.py 生成）
    episode_tail_steps: int = field(
        default=0
    )  # 合成尾巴：每 episode 末帧重复步数（教悬停，与 eval 静止终止配套；默认 0 兼容旧训练）
    mp_loss_boost: float = field(
        default=1.0
    )  # mp 决策帧 waypoint loss 加权（1=不加权；记忆需求集中在决策帧，10 放大任务信号）
    waypoint_head_v2: bool = field(
        default=False
    )  # prog4 waypoint 头 v2：head_norm(LN) 前置 + ReLU→GELU 防死头（False=旧行为，老 ckpt 数值逐位不变）
    revive_waypoint_head: bool = field(
        default=False
    )  # prog4 死头复活：加载后重置 waypoints_fc/waypoints_output/head_norm（v5 底座头已被打死，freeze-trunk 无法自愈）
    tail_waypoint_weight: float = field(
        default=1.0
    )  # 合成尾巴帧 waypoint loss 降权（1=旧行为；counting 尾巴 ~27% 行 GT scale=0 是"躺平到 0"捷径）
    use_count_head: bool = field(
        default=False
    )  # v5 count 头 + stop_gate 执行闭环（False=旧行为不建头不接线；counting"停不下来"的根治）
    count_loss_weight: float = field(
        default=1.0
    )  # v5 count L1 权重（已见地标数回归——逐帧稠密监督，给记忆通路的强任务压力）
    stop_gate_bce_weight: float = field(
        default=0.0
    )  # v6 门 BCE 权重（target=count<n 逐帧稠密、GT 标签、非饱和；prog5 乘积通路因 σ(4) 饱和门从未被训练）
    memory_gate_init: float = field(
        default=0.0
    )  # 融合门暖初始化（0=恒等起步的旧行为；0.05 打破零梯度自举；
    # -1=保持 ckpt 加载值不重置——续训场景用，如 kf v2 从 kf_orig 续训保留 gate 0.097）
    freeze_injection_parts: str = field(
        default=""
    )  # 选择性硬冻结记忆注入通路（逗号分隔："gate"/"wp_mem_proj"，空=都不冻）。
    # B1(noInject) = "wp_mem_proj"——与 prog7 唯一人为差异（wp 直连唯一老师是冻结头下
    # 的 waypoint L1 → kf_orig 实测爆到 1.29 = L3 崩溃主凶）；gate 照 prog7 训练
    # （0.05·×10，双老师 waypoint+progress）。B2 全冻兜底 = "gate,wp_mem_proj"。
    # requires_grad=False 把参数排除出 optimizer 组选择与 DS 分区，对任何分组/lr
    # 机制免疫（lr_multi 0.0 组冻结在真实 DS zero2 流程实测失效），梯度仍可流经。
    gt_bank_ratio_floor: float = field(
        default=0.0
    )  # GT bank 退火地板（0=纯自库旧行为；0.3 = 训练全程保留三成 GT 库检索）
    history_window: int = field(
        default=50
    )  # prompt 中 history 帧窗口（50=旧行为；1=只留当前位置=无轨迹记忆泄漏）
    blind_position: bool = field(
        default=False
    )  # 位置盲化：prompt cur_pos 置零 + historys 改窗口内相对量（起点系里程不可见；
    # window=1 恒 [0,0,0]，window=50 只剩最近 50 帧局部轨迹形状）。关掉"读里程"捷径。
    vision_tower: Optional[str] = field(default=None)
    image_processor: Optional[str] = field(default=None)
    mm_vision_select_layer: Optional[int] = field(default=-1)  # default to the last layer
    pretrain_mm_mlp_adapter: Optional[str] = field(default=None)
    mm_projector_type: Optional[str] = field(default="linear")
    mm_use_im_start_end: bool = field(default=False)
    mm_use_im_patch_token: bool = field(default=True)
    mm_vision_select_feature: Optional[str] = field(default="patch")
    bert_type: Optional[str] = field(default="qformer_pretrain")
    num_query: Optional[int] = field(default=32)
    pretrain_qformer: Optional[str] = field(default=None)
    compress_type: Optional[str] = field(default=None)
    use_angle_and_norm_loss: bool = field(default=True)


@dataclass
class DataArguments:
    data_path: str = field(default=None, metadata={"help": "Path to the training data json."})
    dataset_path: str = field(default=None, metadata={"help": "Path to the raw data."})
    lazy_preprocess: bool = False
    is_multimodal: bool = False
    image_folder: Optional[str] = field(default=None)
    video_folder: Optional[str] = field(default=None)
    video_fps: Optional[int] = field(default=1)
    video_token: Optional[int] = field(default=2)
    image_aspect_ratio: str = "square"
    image_grid_pinpoints: Optional[str] = field(default=None)
    input_prompt: Optional[str] = field(default=None)
    refine_prompt: Optional[bool] = field(default=True)


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    remove_unused_columns: bool = field(default=False)
    freeze_mm_mlp_adapter: bool = field(default=False)
    mpt_attn_impl: Optional[str] = field(default="triton")
    model_max_length: int = field(
        default=512,
        metadata={
            "help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )
    double_quant: bool = field(
        default=True,
        metadata={"help": "Compress the quantization statistics through double quantization."},
    )
    quant_type: str = field(
        default="nf4",
        metadata={"help": "Quantization data type to use. Should be one of `fp4` or `nf4`."},
    )
    bits: int = field(default=16, metadata={"help": "How many bits to use."})
    lora_enable: bool = False
    lora_r: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_weight_path: str = ""
    lora_bias: str = "none"
    group_by_modality_length: bool = field(default=False)
    group_by_episode: bool = field(
        default=False,
        metadata={
            "help": "Stream episodes through fixed slots: one dataset item = one step of "
            "num_slots(=per_device_train_batch_size) consecutive frames, episode-level shuffle."
        },
    )
    lr_multi: Optional[str] = field(default=None)


def maybe_zero_3(param, ignore_status=False, name=None):
    from deepspeed import zero
    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus

    if hasattr(param, "ds_id"):
        if param.ds_status == ZeroParamStatus.NOT_AVAILABLE:
            if not ignore_status:
                logging.warning(
                    f"{name}: param.ds_status != ZeroParamStatus.NOT_AVAILABLE: {param.ds_status}"
                )
        with zero.GatheredParameters([param]):
            param = param.data.detach().cpu().clone()
    else:
        param = param.detach().cpu().clone()
    return param


# Borrowed from peft.utils.get_peft_model_state_dict
def get_peft_state_maybe_zero_3(named_params, bias):
    if bias == "none":
        to_return = {k: t for k, t in named_params if "lora_" in k}
    elif bias == "all":
        to_return = {k: t for k, t in named_params if "lora_" in k or "bias" in k}
    elif bias == "lora_only":
        to_return = {}
        maybe_lora_bias = {}
        lora_bias_names = set()
        for k, t in named_params:
            if "lora_" in k:
                to_return[k] = t
                bias_name = k.split("lora_")[0] + "bias"
                lora_bias_names.add(bias_name)
            elif "bias" in k:
                maybe_lora_bias[k] = t
        for k, t in maybe_lora_bias:
            if bias_name in lora_bias_names:
                to_return[bias_name] = t
    else:
        raise NotImplementedError
    to_return = {k: maybe_zero_3(v, ignore_status=True) for k, v in to_return.items()}
    return to_return


def get_peft_state_non_lora_maybe_zero_3(named_params, require_grad_only=True):
    to_return = {k: t for k, t in named_params if "lora_" not in k}
    if require_grad_only:
        to_return = {k: t for k, t in to_return.items() if t.requires_grad}
    to_return = {k: maybe_zero_3(v, ignore_status=True).cpu() for k, v in to_return.items()}
    return to_return


def get_mm_adapter_state_maybe_zero_3(named_params, keys_to_match):
    to_return = {
        k: t for k, t in named_params if any(key_match in k for key_match in keys_to_match)
    }
    to_return = {k: maybe_zero_3(v, ignore_status=True).cpu() for k, v in to_return.items()}
    return to_return


def find_all_linear_names(model):
    cls = torch.nn.Linear
    lora_module_names = set()
    # multimodal_keywords = ['mm_projector', 'vision_tower', 'vision_resampler', 'vlm_att']
    multimodal_keywords = [
        "mm_projector",
        "vision_tower",
        "vision_resampler",
        "vlm_att",
        "waypoint_emb",
        "waypoints_fc",
        "waypoints_predictor",
        "waypoints_output",
        "history_predictor",
        "history_preprocessor",
        "is_help_predictor",
    ]  # end_predictor

    for name, module in model.named_modules():
        if any(mm_keyword in name for mm_keyword in multimodal_keywords):
            continue
        if isinstance(module, cls):
            names = name.split(".")
            lora_module_names.add(names[0] if len(names) == 1 else names[-1])

    if "lm_head" in lora_module_names:  # needed for 16-bit
        lora_module_names.remove("lm_head")
    return list(lora_module_names)


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str):
    """Collects the state dict and dump to disk."""

    if getattr(trainer.args, "tune_mm_mlp_adapter", False):
        # Only save Adapter
        # keys_to_match = ['mm_projector']
        keys_to_match = [
            "mm_projector",
            "vision_resampler",
            "vlm_att",
            "waypoint_emb",
            "waypoints_fc",
            "waypoints_predictor",
            "waypoints_output",
            "history_predictor",
            "history_preprocessor",
            "is_help_predictor",
            "embed_tokens",
            "memory_module",
        ]  # 'end_predictor',
        if getattr(trainer.args, "use_im_start_end", False):
            keys_to_match.extend(["embed_tokens", "embed_in"])

        weight_to_save = get_mm_adapter_state_maybe_zero_3(
            trainer.model.named_parameters(), keys_to_match
        )
        trainer.model.config.save_pretrained(output_dir)

        current_folder = output_dir.split("/")[-1]
        parent_folder = os.path.dirname(output_dir)
        if trainer.args.local_rank == 0 or trainer.args.local_rank == -1:
            if current_folder.startswith("checkpoint-"):
                mm_projector_folder = os.path.join(parent_folder, "mm_projector")
                os.makedirs(mm_projector_folder, exist_ok=True)
                torch.save(
                    weight_to_save, os.path.join(mm_projector_folder, f"{current_folder}.bin")
                )
            else:
                torch.save(weight_to_save, os.path.join(output_dir, f"mm_projector.bin"))
        return

    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)  # noqa


def smart_tokenizer_and_embedding_resize(
    special_tokens_dict: Dict,
    tokenizer: transformers.PreTrainedTokenizer,
    model: transformers.PreTrainedModel,
):
    """Resize tokenizer and embedding.

    Note: This is the unoptimized version that may make your embedding size not be divisible by 64.
    """
    num_new_tokens = tokenizer.add_special_tokens(special_tokens_dict)
    model.resize_token_embeddings(len(tokenizer))

    if num_new_tokens > 0:
        input_embeddings = model.get_input_embeddings().weight.data
        output_embeddings = model.get_output_embeddings().weight.data

        input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)
        output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)

        input_embeddings[-num_new_tokens:] = input_embeddings_avg
        output_embeddings[-num_new_tokens:] = output_embeddings_avg


def smarter_tokenizer_and_embedding_resize(
    special_tokens_list: List,
    tokenizer: transformers.PreTrainedTokenizer,
    model: transformers.PreTrainedModel,
):
    """Resize tokenizer and embedding.

    Note: This is the unoptimized version that may make your embedding size not be divisible by 64.
    """
    num_new_tokens = tokenizer.add_tokens(special_tokens_list, special_tokens=True)
    model.resize_token_embeddings(len(tokenizer))

    if num_new_tokens > 0:
        input_embeddings = model.get_input_embeddings().weight.data
        output_embeddings = model.get_output_embeddings().weight.data

        input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)
        output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)

        input_embeddings[-num_new_tokens:] = input_embeddings_avg
        output_embeddings[-num_new_tokens:] = output_embeddings_avg


def _tokenize_fn(strings: Sequence[str], tokenizer: transformers.PreTrainedTokenizer) -> Dict:
    """Tokenize a list of strings."""
    tokenized_list = [
        tokenizer(
            text,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        )
        for text in strings
    ]
    input_ids = labels = [tokenized.input_ids[0] for tokenized in tokenized_list]
    input_ids_lens = labels_lens = [
        tokenized.input_ids.ne(tokenizer.pad_token_id).sum().item() for tokenized in tokenized_list
    ]
    return dict(
        input_ids=input_ids,
        labels=labels,
        input_ids_lens=input_ids_lens,
        labels_lens=labels_lens,
    )


def _mask_targets(target, tokenized_lens, speakers):
    # cur_idx = 0
    cur_idx = tokenized_lens[0]
    tokenized_lens = tokenized_lens[1:]
    target[:cur_idx] = IGNORE_INDEX
    for tokenized_len, speaker in zip(tokenized_lens, speakers):
        if speaker == "human":
            target[cur_idx + 2 : cur_idx + tokenized_len] = IGNORE_INDEX
        cur_idx += tokenized_len


def _add_speaker_and_signal(header, source, get_conversation=True):
    """Add speaker and start/end signal on each round."""
    BEGIN_SIGNAL = "### "
    END_SIGNAL = "\n"
    conversation = header
    for sentence in source:
        from_str = sentence["from"]
        if from_str.lower() == "human":
            from_str = conversation_lib.default_conversation.roles[0]
        elif from_str.lower() == "gpt":
            from_str = conversation_lib.default_conversation.roles[1]
        else:
            from_str = "unknown"
        sentence["value"] = BEGIN_SIGNAL + from_str + ": " + sentence["value"] + END_SIGNAL
        if get_conversation:
            conversation += sentence["value"]
    conversation += BEGIN_SIGNAL
    return conversation


def preprocess_multimodal(
    sources: Sequence[str], data_args: DataArguments, stage=None, delta=None, cur=None
) -> Dict:
    """
    process image token's representation
    """
    is_multimodal = data_args.is_multimodal
    if not is_multimodal:
        return sources

    for source in sources:
        for sentence in source:
            if DEFAULT_IMAGE_TOKEN in sentence["value"]:
                sentence["value"] = sentence["value"].replace(DEFAULT_IMAGE_TOKEN, "").strip()
                sentence["prompt"] = copy.deepcopy(sentence["value"])
                sentence["value"] = (
                    "\n\nStage:"
                    + stage
                    + "\n\nPrevious displacement:"
                    + delta
                    + "\n\nCurrent position:"
                    + cur
                    + "\n\nCurrent image:"
                    + DEFAULT_IMAGE_TOKEN
                    + "\n\nInstruction:"
                    + sentence["value"]
                )
                sentence["value"] = sentence["value"].strip()
                if "mmtag" in conversation_lib.default_conversation.version:
                    sentence["value"] = sentence["value"].replace(
                        DEFAULT_IMAGE_TOKEN, "<Image>" + DEFAULT_IMAGE_TOKEN + "</Image>"
                    )
            replace_token = DEFAULT_IMAGE_TOKEN
            if data_args.mm_use_im_start_end:
                replace_token = DEFAULT_IM_START_TOKEN + replace_token + DEFAULT_IM_END_TOKEN
            sentence["value"] = sentence["value"].replace(DEFAULT_IMAGE_TOKEN, replace_token)

    return sources


def preprocess_multimodal_movie(
    sources: Sequence[str], data_args: DataArguments, video_inputs: str
) -> Dict:
    is_multimodal = data_args.is_multimodal
    if not is_multimodal:
        return sources

    for source in sources:
        for sentence in source:
            if DEFAULT_IMAGE_TOKEN in sentence["value"]:
                prompt = sentence["value"].replace(DEFAULT_IMAGE_TOKEN, "").strip()
            replace_token = video_inputs
            if data_args.mm_use_im_start_end:
                replace_token = DEFAULT_IM_START_TOKEN + replace_token + DEFAULT_IM_END_TOKEN
            sentence["value"] = sentence["value"].replace(DEFAULT_IMAGE_TOKEN, replace_token)

    return sources, prompt


def preprocess_imgsp_v1(
    sources,
    tokenizer: transformers.PreTrainedTokenizer,
    has_image: bool = False,
    img_token: str = "<image>",
    refine_prompt: bool = False,
) -> Dict:
    conv = conversation_lib.default_conversation.copy()
    roles = {"human": conv.roles[0], "gpt": conv.roles[1]}

    # Apply prompt templates
    conversations = []
    guided_prompt = []
    for i, source in enumerate(sources):
        if roles[source[0]["from"]] != conv.roles[0]:
            # Skip the first one if it is not from human
            source = source[1:]

        conv.messages = []
        img_in_text = False
        for j, sentence in enumerate(source):
            role = roles[sentence["from"]]
            assert role == conv.roles[j % 2], f"{i}"

            # add guided prompt
            if role == conv.roles[0]:
                guided_sent = sentence["value"].replace(DEFAULT_IMAGE_TOKEN, "").replace("\n", "")
                if refine_prompt:
                    # only keep the useful part of the prompt
                    if "\n" in guided_sent:
                        for _sent in guided_sent.split("\n"):
                            if "?" in _sent:
                                guided_sent = _sent
                                break
                guided_prompt.append(guided_sent)
            # check if image token in text
            if img_token in sentence["value"]:
                img_in_text = True
            # add image token to all sentence if multimoal input
            if role == conv.roles[0] and img_in_text and img_token not in sentence["value"]:
                # randomly add image token to the beginning or end of the sentence
                if random.randint(0, 1) == 0:
                    img_conv = img_token + "\n" + sentence["value"]
                else:
                    img_conv = sentence["value"] + "\n" + img_token

                conv.append_message(role, img_conv)
            else:
                conv.append_message(role, sentence["value"])
        conversations.append(conv.get_prompt())

    # Tokenize conversations
    if has_image:
        input_ids = torch.stack(
            [
                tokenizer_image_token(prompt, tokenizer, return_tensors="pt")
                for prompt in conversations
            ],
            dim=0,
        )
    else:
        input_ids = tokenizer(
            conversations,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        ).input_ids

    targets = input_ids.clone()

    assert conv.sep_style == conversation_lib.SeparatorStyle.TWO

    # Mask targets
    sep = conv.sep + conv.roles[1] + ": "
    for conversation, target in zip(conversations, targets):
        total_len = int(target.ne(tokenizer.pad_token_id).sum())

        rounds = conversation.split(conv.sep2)
        cur_len = 1
        target[:cur_len] = IGNORE_INDEX
        for i, rou in enumerate(rounds):
            if rou == "":
                break

            parts = rou.split(sep)
            if len(parts) != 2:
                break
            parts[0] += sep

            if has_image:
                round_len = len(tokenizer_image_token(rou, tokenizer))
                instruction_len = len(tokenizer_image_token(parts[0], tokenizer)) - 2
            else:
                round_len = len(tokenizer(rou).input_ids)
                instruction_len = len(tokenizer(parts[0]).input_ids) - 2

            target[cur_len : cur_len + instruction_len] = IGNORE_INDEX

            cur_len += round_len
        target[cur_len:] = IGNORE_INDEX

        if cur_len < tokenizer.model_max_length:
            if cur_len != total_len:
                target[:] = IGNORE_INDEX
                print(f"WARNING: tokenization mismatch: {cur_len} vs. {total_len}." f" (ignored)")

    return dict(
        input_ids=input_ids,
        labels=targets,
        prompt=guided_prompt,
    )


def preprocess_imgsp_uav(
    sources,
    tokenizer: transformers.PreTrainedTokenizer,
    has_image: bool = False,
    img_token: str = "<image>",
    refine_prompt: bool = False,
) -> Dict:
    conv = conversation_lib.default_conversation.copy()
    roles = {"human": conv.roles[0], "gpt": conv.roles[1]}

    # Apply prompt templates
    conversations = []
    guided_prompt = []
    for i, source in enumerate(sources):
        if roles[source[0]["from"]] != conv.roles[0]:
            # Skip the first one if it is not from human
            source = source[1:]

        conv.messages = []
        img_in_text = False
        for j, sentence in enumerate(source):
            role = roles[sentence["from"]]
            assert role == conv.roles[j % 2], f"{i}"

            # add guided prompt
            if role == conv.roles[0]:
                guided_sent = sentence["prompt"].replace(DEFAULT_IMAGE_TOKEN, "").replace("\n", "")
                if refine_prompt:
                    # only keep the useful part of the prompt
                    object_description = (
                        guided_sent.split("degrees from you.")[-1]
                        .replace("Please control the drone and find the target.", "")
                        .strip()
                    )
                    guided_sent = (
                        "Please pay attention to the obstacles in images and approach the object described below: "
                        + object_description
                    )

                guided_prompt.append(guided_sent)
            # check if image token in text
            if img_token in sentence["value"]:
                img_in_text = True
            # add image token to all sentence if multimoal input
            if role == conv.roles[0] and img_in_text and img_token not in sentence["value"]:
                # randomly add image token to the beginning or end of the sentence
                img_conv = img_token + "\n" + sentence["value"]

                conv.append_message(role, img_conv)
            else:
                conv.append_message(role, sentence["value"])
        conversations.append(conv.get_prompt())

    # Tokenize conversations
    if has_image:
        input_ids = torch.stack(
            [
                tokenizer_image_token(prompt, tokenizer, return_tensors="pt")
                for prompt in conversations
            ],
            dim=0,
        )
    else:
        input_ids = tokenizer(
            conversations,
            return_tensors="pt",
            padding="longest",
            max_length=tokenizer.model_max_length,
            truncation=True,
        ).input_ids

    # add wp embedding, input_ids[-1] is </s>,
    input_ids_pad_wp = torch.zeros(input_ids.shape[0], input_ids.shape[1] + 1, dtype=torch.long)
    input_ids_pad_wp[:, :-2] = input_ids[:, :-1]
    input_ids_pad_wp[:, -2] = WAYPOINT_INPUT_TOKEN
    input_ids_pad_wp[:, -1] = input_ids[:, -1]

    targets = input_ids.clone()

    assert conv.sep_style == conversation_lib.SeparatorStyle.TWO

    # Mask targets
    sep = conv.sep + conv.roles[1] + ": "
    for conversation, target in zip(conversations, targets):
        total_len = int(target.ne(tokenizer.pad_token_id).sum())

        rounds = conversation.split(conv.sep2)
        cur_len = 1
        target[:cur_len] = IGNORE_INDEX
        for i, rou in enumerate(rounds):
            if rou == "":
                break

            parts = rou.split(sep)
            if len(parts) != 2:
                break
            parts[0] += sep

            if has_image:
                round_len = len(tokenizer_image_token(rou, tokenizer))
                instruction_len = len(tokenizer_image_token(parts[0], tokenizer)) - 2
            else:
                round_len = len(tokenizer(rou).input_ids)
                instruction_len = len(tokenizer(parts[0]).input_ids) - 2

            target[cur_len : cur_len + instruction_len] = IGNORE_INDEX

            cur_len += round_len
        target[cur_len:] = IGNORE_INDEX

        if cur_len < tokenizer.model_max_length:
            if cur_len != total_len:
                target[:] = IGNORE_INDEX

    # add wp embedding, input_ids[-1] is </s>
    targets_pad_wp = torch.zeros(targets.shape[0], targets.shape[1] + 1, dtype=torch.long)
    targets_pad_wp[:, :-2] = targets[:, :-1]
    targets_pad_wp[:, -2] = WAYPOINT_LABEL_TOKEN
    targets_pad_wp[:, -1] = targets[:, -1]

    # print(input_ids_pad_wp)
    return dict(
        input_ids=input_ids_pad_wp,
        labels=targets_pad_wp,
        prompt=guided_prompt,
    )


def preprocess(
    sources: Sequence[str],
    tokenizer: transformers.PreTrainedTokenizer,
    has_image: bool = False,
    prompt: str = None,
    refine_prompt: bool = False,
) -> Dict:
    """
    Given a list of sources, each is a conversation list. This transform:
    1. Add signal '### ' at the beginning each sentence, with end signal '\n';
    2. Concatenate conversations together;
    3. Tokenize the concatenated conversation;
    4. Make a deepcopy as the target. Mask human words with IGNORE_INDEX.
    """
    if conversation_lib.default_conversation.version.startswith("imgsp_uav"):
        return preprocess_imgsp_uav(
            sources, tokenizer, has_image=has_image, refine_prompt=refine_prompt
        )
    elif conversation_lib.default_conversation.version.startswith("imgsp"):
        return preprocess_imgsp_v1(
            sources, tokenizer, has_image=has_image, refine_prompt=refine_prompt
        )
    # add end signal and concatenate together
    conversations = []
    for source in sources:
        header = f"{conversation_lib.default_conversation.system}\n\n"
        conversation = _add_speaker_and_signal(header, source)
        conversations.append(conversation)

    # tokenize conversations
    def get_tokenize_len(prompts):
        return [len(tokenizer_image_token(prompt, tokenizer)) for prompt in prompts]

    if has_image:
        input_ids = [
            tokenizer_image_token(prompt, tokenizer, return_tensors="pt")
            for prompt in conversations
        ]
    else:
        conversations_tokenized = _tokenize_fn(conversations, tokenizer)
        input_ids = conversations_tokenized["input_ids"]

    targets = copy.deepcopy(input_ids)
    for target, source in zip(targets, sources):
        if has_image:
            tokenized_lens = get_tokenize_len([header] + [s["value"] for s in source])
        else:
            tokenized_lens = _tokenize_fn([header] + [s["value"] for s in source], tokenizer)[
                "input_ids_lens"
            ]
        speakers = [sentence["from"] for sentence in source]
        _mask_targets(target, tokenized_lens, speakers)

    return dict(input_ids=input_ids, labels=targets)


class LazySupervisedDataset(Dataset):
    """Dataset for supervised fine-tuning."""

    RGB_FOLDER = ["frontcamera", "leftcamera", "rightcamera", "rearcamera", "downcamera"]

    def __init__(
        self, data_path: str, tokenizer: transformers.PreTrainedTokenizer, data_args: DataArguments
    ):
        super(LazySupervisedDataset, self).__init__()
        list_data_dict = json.load(open(data_path, "r"))

        self.dataset_path = data_args.dataset_path
        rank0_print("Formatting inputs...Skip in lazy mode")
        self.tokenizer = tokenizer
        self.list_data_dict = list_data_dict
        random.shuffle(self.list_data_dict)
        self.data_args = data_args

    def __len__(self):
        return len(self.list_data_dict)

    def _cached_load(self, path, loader):
        """worker 内文件缓存。episode 流式训练会在连续数十步内反复访问同一批
        episode 的大文件（memory 数据单个 rgb_imgs.tensor 约 1GB、merged_data.json
        数 MB），逐行整文件反序列化曾是 80s/it 的主因。按字节预算 LRU 淘汰。
        懒初始化：不依赖子类（EpisodeStepDataset）调用父类 __init__。"""
        cache = getattr(self, "_file_cache", None)
        if cache is None:
            from collections import OrderedDict

            cache = self._file_cache = OrderedDict()
            self._file_cache_bytes = 0
            self._file_cache_budget_bytes = 6 * 1024**3  # 每 worker 6GB；实际 6 rank × 8 worker = 48 个，共 ≤288GB（24GB 预算会超全机 1TB）
        if path in cache:
            cache.move_to_end(path)
            return cache[path][0]
        obj = loader(path)
        nbytes = os.path.getsize(path)
        self._file_cache_bytes += nbytes
        cache[path] = (obj, nbytes)
        while self._file_cache_bytes > self._file_cache_budget_bytes and len(cache) > 1:
            _, (_, evicted) = cache.popitem(last=False)
            self._file_cache_bytes -= evicted
        return obj

    @property
    def lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            img_tokens = 128 if "image" in sample else 0
            length_list.append(
                sum(len(conv["value"].split()) for conv in sample["conversations"]) + img_tokens
            )
        return length_list

    @property
    def modality_lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            cur_len = sum(len(conv["value"].split()) for conv in sample["conversations"])
            cur_len = cur_len if ("image" in sample) or ("video" in sample) else -cur_len
            length_list.append(cur_len)
        return length_list

    def find_cruise_height_idx(self, trajectory):
        z_values = np.asarray(trajectory)[:, 2]
        z_diffs = np.diff(z_values)
        threshold = 0.1
        small_diff_indices = np.where(np.abs(z_diffs) < threshold)[0]
        if len(small_diff_indices) == 0:

            cruise_height_idx = 0
            land_idx = len(z_diffs)
        else:
            cruise_height_idx = small_diff_indices[0]
            land_idx = small_diff_indices[-1] + 1
            if land_idx == len(z_diffs):
                land_idx = small_diff_indices[-2] + 1
        return cruise_height_idx, land_idx

    def get_stage(self, trajectory, frame_num):
        def turning_stage(p0, p1, p2):
            prev_vec = p1 - p0
            now_vec = p2 - p1
            delta_angle = (
                np.arccos(
                    np.dot(prev_vec, now_vec)
                    / (np.linalg.norm(prev_vec) + 1e-6)
                    / (np.linalg.norm(now_vec) + 1e-6)
                )
                * 180
                / np.pi
            )
            if delta_angle > 25 and delta_angle < 120:
                if int(np.cross(prev_vec, now_vec)) > 0:
                    return "right"
                else:
                    return "left"
            return "cruise"

        assist = 0
        trajectory = np.asarray(trajectory)
        z_values = trajectory[:, 2]
        now_z = z_values[frame_num - 1]
        future_z = z_values[min(frame_num + 2, len(z_values) - 1)]
        stage = "cruise"
        if now_z - future_z > 5:
            stage = "take off"
        elif now_z - future_z < -5:
            stage = "landing"
        prev_vec = np.array([0, 0, 0])
        if frame_num >= 2 and frame_num < len(trajectory):
            prev_vec = np.array(trajectory[frame_num - 1, :3] - trajectory[frame_num - 2, :3])
            if stage == "cruise":
                stage = turning_stage(
                    trajectory[frame_num - 2, :2],
                    trajectory[frame_num - 1, :2],
                    trajectory[frame_num, :2],
                )
        if frame_num >= 1 and frame_num < len(trajectory) - 1:
            future_p = trajectory[frame_num + 1, :2]
            next_p = trajectory[frame_num, :2]
            next_stage = turning_stage(trajectory[frame_num - 1, :2], next_p, future_p)
            future_z = z_values[min(frame_num + 3, len(z_values) - 1)]
            if trajectory[frame_num, 2] - future_z < -5:
                next_stage = "landing"
            if next_stage == "left" or next_stage == "right" or next_stage == "landing":
                assist = 1
        return stage, prev_vec, assist

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        return self._build_frame_item(i)

    def _build_frame_item(self, i) -> Dict[str, torch.Tensor]:
        attempt, max_attempt = 0, 15
        ori_sources = None
        suffix = None
        while attempt < max_attempt:
            infos = self.list_data_dict[i]
            traj_dir = os.path.join(self.dataset_path, *infos["json"].split("/")[:-1])
            json_path = os.path.join(self.dataset_path, infos["json"])
            frame_num = infos["frame"]
            break

        sources = self._cached_load(json_path, lambda p: json.load(open(p)))

        # key_frame 辅助监督：episode 级 instruction_units.json（TravelUAV_memory 数据才有）。
        # traj_idx 为 0-based trajectory 行号；merged_data 帧号 frame_num 为 1-based（L917 的取图逻辑）
        units_path = os.path.join(traj_dir, "instruction_units.json")
        units_text, is_mp, unit_id = None, 0, None
        if os.path.exists(units_path):
            instruction_units = self._cached_load(units_path, lambda p: json.load(open(p)))
            units_text = [u["environment"] for u in instruction_units]
            traj_row = frame_num - 1
            for uid, u in enumerate(instruction_units):
                if u.get("traj_idx") == traj_row:
                    is_mp, unit_id = 1, uid
                    break
            # 软门控目标（时间标签平滑）：mp=1；mp 前方渐强 1/2/3/4 帧 0.9/0.7/0.5/0.2
            # （取最近的前方 mp，elif 链）；mp 后一帧 0.2（决策已过，快速回落）
            gate_target = float(is_mp)
            mp_rows = {u["traj_idx"] for u in instruction_units if u.get("traj_idx") is not None}
            if traj_row + 1 in mp_rows:
                gate_target = max(gate_target, 0.9)
            elif traj_row + 2 in mp_rows:
                gate_target = max(gate_target, 0.7)
            elif traj_row + 3 in mp_rows:
                gate_target = max(gate_target, 0.5)
            elif traj_row + 4 in mp_rows:
                gate_target = max(gate_target, 0.2)
            if traj_row - 1 in mp_rows:
                gate_target = max(gate_target, 0.2)

        # v5 count 头监督（counting 数据独有，免标注）：counting_meta.json 的
        # mp_traj_indices_used = n 个在 GT 路线上的同类地标 trajectory 行号（0-based，
        # 与 units 的 traj_idx 同系）；n = 目标计数（"数到第 n 个停"）。
        # count = 已飞过（含当前帧所在位置）的地标数——末真帧 = n（数满），
        # 尾巴帧重复末帧 → 同样 = n，与 done=1 语义自洽。
        count_label, count_target = None, None
        cmeta_path = os.path.join(traj_dir, "counting_meta.json")
        if os.path.exists(cmeta_path):
            cmeta = self._cached_load(cmeta_path, lambda p: json.load(open(p)))
            _used = cmeta.get("mp_traj_indices_used") or []
            if _used:
                count_label = float(sum(1 for u in _used if u <= frame_num - 1))
                count_target = float(cmeta.get("n", len(_used)))

        # 注：实测完整指令 p99 prompt ≈ 700 tokens < model_max_length 2048，
        # 无截断，且含动作/转向语义（units 的 environment 串只有地标描述），
        # 故保留完整指令进 prompt。units 仅用于检索/辅助监督。

        if isinstance(i, int):
            sources = [sources]
        ori_sources = copy.deepcopy(sources)

        assert len(sources) == 1, "Don't know why it is wrapped to a list"  # FIXME

        stage = ""

        if "image_feature_path" in sources[0]:
            """
            ### direct feature load
            # image_feature_path = sources[0]['image_feature_path']
            # t1 = time.time()
            # image_feature = np.load(image_feature_path)[:frame_num]
            # t2 = time.time()
            # print(f"Load image feature time: {t2-t1}")
            # fr, ca, tok, dim = image_feature.shape
            # image = torch.from_numpy(image_feature).view(fr * ca, tok, dim)
            # rgb image load
            """
            images_npy_path = os.path.join(traj_dir, "rgb_imgs.tensor")
            # 整文件约 1GB/episode，走 worker 内缓存（连续帧复用），只切当前 5 帧。
            # 必须 .clone()：torch 跨进程序列化视图会连带整个底层 storage
            # （975MB）写入 /dev/shm，4 行×队列深度足以打满 504G shm（Bus error）
            image = self._cached_load(images_npy_path, torch.load)[
                (frame_num - 1) * 5 : frame_num * 5
            ].clone()
            stage, future_delta, assist = self.get_stage(sources[0]["trajectory"], frame_num)

            cur_pos = sources[0]["trajectory"][frame_num - 1][:3]
            x, y = ori_sources[0]["trajectory"][-1][0], ori_sources[0]["trajectory"][-1][1]
            rotation_matrix = rotation_matrix_from_vector(x, y)
            future_delta = transform_point(future_delta, rotation_matrix)
            future_delta = future_delta / (np.linalg.norm(future_delta) + 1e-8)
            future_delta_str = ",".join([str(round(x, 1)) for x in future_delta])

            cur_pos = transform_point(cur_pos, rotation_matrix)
            if BLIND_POSITION:
                # 位置盲化：起点相对坐标本身就是"已飞距离"读数（counting 0.947 捷径根源），
                # 置零但保留字段格式（token 序列不变，与 eval 侧字符串完全一致）
                cur_pos_str = "0.0,0.0,0.0"
            else:
                cur_pos_str = ",".join([str(round(x, 1)) for x in cur_pos])

            """
            ### direct img load
            # processor = self.data_args.image_processor
            # index_list = sources[0]['index']
            # history_images = [] # his_fr * camera
            # for this_frame_idx in range(frame_num):
            #     real_index = index_list[this_frame_idx]
            #     rgb_paths = [os.path.join(traj_dir, name, str(real_index).zfill(6) + '.png') for name in self.__class__.RGB_FOLDER]
            #     this_images = [np.asarray(Image.open(img_file).convert('RGB')) for img_file in rgb_paths]
            #     history_images.extend(this_images)
            # history_images = np.asarray(history_images)
            # t3 = time.time()
            # image = processor.preprocess(history_images, return_tensors='pt')['pixel_values']
            # print(f"Load image time/frames: {t2-t1} / {frame_num}")
            """
            sources = preprocess_multimodal(
                copy.deepcopy([e["conversations"] for e in sources]),
                self.data_args,
                stage=stage,
                delta=future_delta_str,
                cur=cur_pos_str,
            )

        elif "image" in sources[0]:
            image_file = self.list_data_dict[i]["image"]
            image_folder = self.data_args.image_folder
            processor = self.data_args.image_processor

            # convert image type for OCR VQA dataset
            if image_file is not None:
                if "ocr" in image_file:
                    if not os.path.exists(os.path.join(image_folder, image_file)):
                        image_file = image_file.replace(".jpg", ".png")
                # convert image for VG dataset
                elif "VG_100K" in image_file:
                    image_file = image_file.replace("VG_100K_2", "images")
                    image_file = image_file.replace("VG_100K", "images")

            image = Image.open(os.path.join(image_folder, image_file)).convert("RGB")
            if self.data_args.image_aspect_ratio == "pad":

                def expand2square(pil_img, background_color):
                    width, height = pil_img.size
                    if width == height:
                        return pil_img
                    elif width > height:
                        result = Image.new(pil_img.mode, (width, width), background_color)
                        result.paste(pil_img, (0, (width - height) // 2))
                        return result
                    else:
                        result = Image.new(pil_img.mode, (height, height), background_color)
                        result.paste(pil_img, ((height - width) // 2, 0))
                        return result

                image = expand2square(image, tuple(int(x * 255) for x in processor.image_mean))
                image = processor.preprocess(image, return_tensors="pt")["pixel_values"][0]
            else:
                image = processor.preprocess(image, return_tensors="pt")["pixel_values"][0]
            sources = preprocess_multimodal(
                copy.deepcopy([e["conversations"] for e in sources]), self.data_args
            )
        elif "video" in sources[0]:
            video_file = self.list_data_dict[i]["video"]

            video_start_idx = self.list_data_dict[i].get("start_idx", 0)
            video_end_idx = self.list_data_dict[i].get("end_idx", -1)

            video_folder = self.data_args.video_folder
            video_file = os.path.join(video_folder, video_file)
            suffix = video_file.split(".")[-1]
            if not os.path.exists(video_file):
                print("File {} not exist!".format(video_file))

            if suffix == "pkl":
                video_info = pickle.load(open(video_file, "rb"))
                image = torch.from_numpy(video_info["feats"][:, 1:])
                input_prompt = video_info["inputs"].replace("...", "")
                # replace the default image token with multiple tokens
                input_prompt = input_prompt.replace(
                    DEFAULT_IMAGE_TOKEN, DEFAULT_IMAGE_TOKEN * self.data_args.video_token
                )
                sources, query_prompt = preprocess_multimodal_movie(
                    copy.deepcopy([e["conversations"] for e in sources]),
                    self.data_args,
                    input_prompt,
                )
            else:
                vr = VideoReader(video_file, ctx=cpu(0))
                sample_fps = round(vr.get_avg_fps() / self.data_args.video_fps)
                video_end_idx = len(vr) if video_end_idx == -1 else video_end_idx
                frame_idx = [i for i in range(video_start_idx, video_end_idx, sample_fps)]
                video = vr.get_batch(frame_idx).asnumpy()
                processor = self.data_args.image_processor
                image = processor.preprocess(video, return_tensors="pt")["pixel_values"]
                sources = preprocess_multimodal(
                    copy.deepcopy([e["conversations"] for e in sources]), self.data_args
                )
        else:
            sources = copy.deepcopy([e["conversations"] for e in sources])

        has_image = image is not None
        data_dict = preprocess(
            sources,
            self.tokenizer,
            has_image=has_image,
            prompt=self.data_args.input_prompt,
            refine_prompt=self.data_args.refine_prompt,
        )

        if "prompt" in data_dict:
            prompt = data_dict["prompt"]
        else:
            prompt = None

        if suffix == "pkl":
            prompt = [query_prompt]

        if isinstance(i, int):
            data_dict = dict(input_ids=data_dict["input_ids"][0], labels=data_dict["labels"][0])

        if "image_feature_path" in ori_sources[0]:
            data_dict["image"] = image
            trajectory_data = np.array(ori_sources[0]["trajectory"])
            # 50 帧滑动窗口（末尾=当前帧，监督的相对原点不变）——防 prompt 随
            # episode 进度线性膨胀（OOM 根因）；与 eval 侧 travel_util 同参
            history_waypoint = trajectory_data[
                max(0, frame_num - HISTORY_WINDOW) : frame_num, 0:3
            ]
            waypoint = trajectory_data[
                frame_num : min(ori_sources[0]["length"], frame_num + 7), 0:3
            ]
            if len(waypoint) == 0:
                waypoint = np.array([history_waypoint[-1] for i in range(7)])
            elif len(waypoint) < 7:
                waypoint = np.array(
                    [waypoint[i] if i < len(waypoint) else waypoint[-1] for i in range(7)]
                )

            waypoint = waypoint - history_waypoint[-1]
            if BLIND_POSITION:
                # 位置盲化（须在监督差分之后——waypoint 要减的是未重锚的当前位置）：
                # 窗口首帧为原点。window=1 → 恒 [0,0,0]；window=50 → 只剩最近 50 帧
                # 局部轨迹形状，起点系累积里程不可见。旋转是线性的，先后等价。
                history_waypoint = history_waypoint - history_waypoint[0]
            x, y = ori_sources[0]["trajectory"][-1][0], ori_sources[0]["trajectory"][-1][1]
            rotation_matrix = rotation_matrix_from_vector(x, y)
            history_waypoint = transform_point(history_waypoint, rotation_matrix)
            waypoint = transform_point(waypoint, rotation_matrix)

            # v3 goal-vector 真值：当前帧→episode 终点位移（与 waypoint 监督同一目标
            # 对齐系 rotation_matrix）。免标注由 trajectory 直接构造；合成尾巴帧重复
            # 末帧 → 位移=0、方向无效（mask=0，与 done=1 语义自洽：到了终点）。
            # scale 用百米单位（episode 量级数百米 → 初始 L1 O(1)，与 waypoint loss 同量级）。
            goal_vec = (
                np.asarray(ori_sources[0]["trajectory"][-1][:3])
                - trajectory_data[frame_num - 1, 0:3]
            )
            goal_vec = transform_point(goal_vec, rotation_matrix)
            goal_dist = float(np.linalg.norm(goal_vec))
            goal_dir = goal_vec / goal_dist if goal_dist > 1.0 else np.zeros(3)

            use_angle = True
            if use_angle:
                waypoint = waypoint2angle(waypoint)

            data_dict["history_waypoint"] = torch.tensor(history_waypoint).view(-1)
            data_dict["waypoint"] = torch.tensor(waypoint[0]).view(-1)
            orientation = trajectory_data[frame_num - 1, 3:6]
            data_dict["orientation"] = torch.tensor(orientation).view(-1)
            data_dict["is_help"] = torch.tensor(assist).view(-1)
            data_dict["frame_num"] = torch.tensor(frame_num).view(
                -1
            )  # 流式训练：frame==1 → 该槽位换新 episode
            if units_text is not None:
                data_dict["is_mp"] = torch.tensor(float(is_mp)).view(-1)
                data_dict["gate_target"] = torch.tensor(gate_target).view(-1)  # 软门控目标
                data_dict["unit_id"] = unit_id  # int 或 None（非 mp 帧）
                data_dict["units_text"] = units_text  # List[str]（unit['environment']）
            # v5 count 头监督（counting 数据独有；use_count_head=False 时 forward 忽略）
            if count_label is not None:
                data_dict["count_label"] = torch.tensor(count_label).view(-1)
                data_dict["count_target"] = torch.tensor(count_target).view(-1)
            # v3 goal-vector 真值（有无 units 均附带；use_goal_head=False 时 forward 忽略）
            data_dict["goal_dir"] = torch.tensor(goal_dir, dtype=torch.float32).view(-1)
            data_dict["goal_scale"] = torch.tensor(
                goal_dist / 100.0, dtype=torch.float32
            ).view(-1)
            data_dict["goal_dir_mask"] = torch.tensor(
                1.0 if goal_dist > 1.0 else 0.0, dtype=torch.float32
            ).view(-1)

        elif "start_frame" in ori_sources[0]:
            data_dict["image"] = image
            data_dict["history_waypoint"] = torch.tensor(ori_sources[0]["history_waypoints"]).view(
                -1
            )
            data_dict["waypoint"] = torch.tensor(ori_sources[0]["future_waypoints"]).view(-1)
            data_dict["end"] = torch.tensor(int(ori_sources[0]["is_end"])).view(-1)
        elif self.data_args.is_multimodal:
            # image does not exist in the data, but the model is multimodal
            crop_size = self.data_args.image_processor.crop_size
            data_dict["image"] = torch.zeros(3, crop_size["height"], crop_size["width"])

        # prompt exist in the data
        if prompt is not None:
            data_dict["prompt"] = prompt

        return data_dict


class EpisodeStepDataset(LazySupervisedDataset):
    """流式训练数据集：一个 item = 一个 step（num_slots 帧已按槽位顺序排好）。

    继承 LazySupervisedDataset 仅为复用 _build_frame_item / get_stage；
    注意不能调用 super().__init__() —— 那会 random.shuffle list_data_dict，
    而 schedule 里的 flat_idx 指向的是原始顺序。
    """

    def __init__(self, list_data_dict, steps, tokenizer, data_args, attach_slots=True):
        self.dataset_path = data_args.dataset_path
        self.tokenizer = tokenizer
        self.list_data_dict = list_data_dict
        self.data_args = data_args
        self.steps = steps
        self.attach_slots = attach_slots
        # 每 episode 的真帧数（progress/done 目标用；"json" 为 episode 唯一键，
        # 与 build_episode_schedule 的分组键一致）
        self._ep_frame_count = {}
        for e in list_data_dict:
            self._ep_frame_count[e["json"]] = self._ep_frame_count.get(e["json"], 0) + 1

    def __len__(self):
        return len(self.steps)

    def __getitem__(self, t):
        frames = []
        for slot_id, flat_idx, is_tail in self.steps[t]:
            item = self._build_frame_item(flat_idx)
            if self.attach_slots:  # 无记忆基线（memory_mode=none）不注入槽位 → 走原始分支
                item["slot_id"] = torch.tensor(slot_id)
                item["is_tail"] = torch.tensor(float(is_tail))
                # progress/done 目标（免标注）：progress=帧序/真帧数（首帧0→末帧1），
                # done=1 ⟺ 末真帧或合成尾巴（尾巴重复末帧，frame_num==T 自然覆盖，
                # is_tail 条件兜底）。末真帧位置即任务终点——这正是 done 头要学会
                # 识别、且只有记忆才能回答的信号
                src = self.list_data_dict[flat_idx]
                T = self._ep_frame_count[src["json"]]
                f = int(item["frame_num"])
                item["progress_target"] = min(max((f - 1) / max(T - 1, 1), 0.0), 1.0)
                item["done_target"] = 1.0 if (f >= T or is_tail) else 0.0
            frames.append(item)
        return frames


def build_episode_schedule(list_data_dict, num_slots, seed=0, rank=0, world_size=1, tail_steps=0):
    """槽位池离线模拟 → List[List[(slot_id, flat_idx)]]，每个元素 = 一个训练 step。

    tail_steps > 0 时每个 episode 放完真实帧后，将其最后一帧（监督已是零位移——
    frame==len 时 future 窗口为空）原地重复 tail_steps 步：教会模型"到达后悬停"，
    与 eval 的静止终止判据（25 sub-frame ≈ 5 action）闭合 train/eval 分布缺口。"""
    rng = random.Random(seed)
    eps = {}  # 按 episode 分组，组内按 frame 升序
    for idx, e in enumerate(list_data_dict):
        eps.setdefault(e["json"], []).append(idx)
    ep_list = [
        (path, sorted(idxs, key=lambda i: list_data_dict[i]["frame"])) for path, idxs in eps.items()
    ]
    ep_list = ep_list[rank::world_size]  # DDP：各 rank 认领自己的 episode
    rng.shuffle(ep_list)  # episode 级 shuffle 在这里发生
    queue, slots, steps = deque(ep_list), [None] * num_slots, []
    while queue or any(s is not None for s in slots):
        step = []
        for s in range(num_slots):
            if slots[s] is None and queue:
                slots[s] = [queue.popleft(), 0, tail_steps, False]  # [ep, ptr, 尾巴余量, 下帧是否尾巴]
            if slots[s] is not None:
                ep, ptr, tail_left, is_tail = slots[s]
                step.append((s, ep[1][ptr], is_tail))
                if ptr + 1 < len(ep[1]):
                    slots[s] = [ep, ptr + 1, tail_left, False]
                elif tail_left > 0:
                    # 合成尾巴：重复末帧（真末帧首次出现时 is_tail=False，重复帧 True——
                    # 标记随 item 下发，记忆侧据此不入库、不进 BCE/对齐监督）
                    slots[s] = [ep, ptr, tail_left - 1, True]
                else:
                    slots[s] = None  # 放完→槽清空
        if step:
            steps.append(step)
    # 方案A的实现简化：丢弃尾部不满 num_slots 的 step，保证行号恒等于槽号
    # （MemorySmall 的 bank 行按槽位索引，无需 slot_ids 映射）。
    # 代价是每个 rank 损失尾部 <1% 的帧；若以后要保留尾部短 step，
    # 给 MemorySmall 加 slot_ids 参数即可（collator 已把 slot_ids 传出来）。
    steps = [s for s in steps if len(s) == num_slots]
    return steps


@dataclass
class DataCollatorForSupervisedDataset(object):
    """Collate examples for supervised fine-tuning."""

    tokenizer: transformers.PreTrainedTokenizer
    # 槽位元信息开关：基类（非 episode 随机帧路径）默认不注入，EpisodeStepCollator
    # 按需覆盖。曾经 __call__ 引用 self.attach_slots 但只有子类赋值——非 episode
    # 训练自流式改造后一直没跑过，baseline_blind 首跑即 AttributeError 的根因。
    attach_slots: bool = False

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        input_ids, labels = tuple(
            [instance[key] for instance in instances] for key in ("input_ids", "labels")
        )
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            labels, batch_first=True, padding_value=IGNORE_INDEX
        )
        input_ids = input_ids[:, : self.tokenizer.model_max_length]
        labels = labels[:, : self.tokenizer.model_max_length]
        batch = dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=input_ids.ne(self.tokenizer.pad_token_id),
        )

        if "image" in instances[0]:
            images = [instance["image"] for instance in instances]
            # TODO: maybe all list is a good thing
            if (
                all(x is not None and x.shape == images[0].shape for x in images)
                and len(images) > 1
                and images[0].shape[-1] < 100
            ):
                batch["images"] = torch.stack(images)
            else:
                batch["images"] = images

        if "prompt" in instances[0]:
            batch["prompts"] = [instance["prompt"] for instance in instances]

        if "waypoint" in instances[0]:
            batch["waypoints"] = torch.stack([instance["waypoint"] for instance in instances])
            batch["historys"] = [instance["history_waypoint"] for instance in instances]

        if "orientation" in instances[0]:
            batch["orientations"] = torch.stack([instance["orientation"] for instance in instances])

        if "end" in instances[0]:
            batch["ends"] = torch.stack([instance["end"] for instance in instances]).squeeze()

        # ---- 流式训练（group_by_episode）附加的槽位元信息（无记忆基线不注入） ----
        if self.attach_slots and "slot_id" in instances[0]:
            batch["slot_ids"] = torch.stack([instance["slot_id"] for instance in instances])
            batch["slot_starts"] = torch.tensor(
                [int(instance["frame_num"]) == 1 for instance in instances]
            )
            # 合成尾巴帧标记（is_tail=1：重复末帧）。.get 兜底——老 item 无此键
            batch["is_tail"] = torch.tensor(
                [float(instance.get("is_tail", 0.0)) for instance in instances]
            )
            # progress/done 读出头目标（同上 .get 兜底）
            batch["progress_targets"] = torch.tensor(
                [float(instance.get("progress_target", 0.0)) for instance in instances]
            )
            batch["done_targets"] = torch.tensor(
                [float(instance.get("done_target", 0.0)) for instance in instances]
            )
            # v3 goal-vector 真值（同上 .get 兜底；非 image_feature_path 数据无此键自动跳过）
            if any("goal_dir" in instance for instance in instances):
                batch["goal_dirs"] = torch.stack(
                    [
                        instance.get("goal_dir", torch.zeros(3, dtype=torch.float32))
                        for instance in instances
                    ]
                )
                batch["goal_scales"] = torch.tensor(
                    [float(instance.get("goal_scale", 0.0)) for instance in instances]
                )
                batch["goal_dir_masks"] = torch.tensor(
                    [float(instance.get("goal_dir_mask", 0.0)) for instance in instances]
                )

        # ---- key_frame 辅助监督（逐行判断；老数据/无 units 的 episode 无这些字段自动跳过。
        # 此前只看 instances[0]，第 0 行恰好无 units 时整 batch 监督被静默丢弃） ----
        if any(instance.get("units_text") is not None for instance in instances):
            batch["is_mp"] = torch.tensor(
                [float(instance.get("is_mp", 0.0)) for instance in instances]
            )
            batch["gate_targets"] = torch.tensor(
                [float(instance.get("gate_target", 0.0)) for instance in instances]
            )
            batch["unit_ids"] = [instance.get("unit_id") for instance in instances]
            batch["instructions_units"] = self._tokenize_units(
                [instance.get("units_text") for instance in instances]
            )

        # v5 count 头监督/目标（counting 数据独有；逐行判断 + .get 兜底，同 goal 逻辑）
        if any(instance.get("count_label") is not None for instance in instances):
            batch["count_labels"] = torch.tensor(
                [
                    float(instance["count_label"])
                    if instance.get("count_label") is not None
                    else 0.0
                    for instance in instances
                ]
            )
            batch["count_targets"] = torch.tensor(
                [
                    float(instance["count_target"])
                    if instance.get("count_target") is not None
                    else 0.0
                    for instance in instances
                ]
            )

        return batch

    def _tokenize_units(self, units_texts):
        """各行 unit 文本 → {input_ids/attention_mask: [n_u, ≤32]}（与 eval 侧
        travel_llm._tokenize_instruction_units 同规格，供 encode_instruction_units 消费）。"""
        encoded = []
        for texts in units_texts:
            if texts is None:
                encoded.append(None)
                continue
            enc = self.tokenizer(
                texts,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=32,
            )
            encoded.append({"input_ids": enc.input_ids, "attention_mask": enc.attention_mask})
        return encoded


@dataclass
class EpisodeStepCollator(DataCollatorForSupervisedDataset):
    """流式训练 collator：DataLoader(batch_size=1) 取出的是一个 step
    （帧字典的列表），平铺成单帧样本序列后复用帧级拼批逻辑。"""

    def __init__(self, tokenizer, attach_slots=True):
        super().__init__(tokenizer=tokenizer)
        self.attach_slots = attach_slots

    def __call__(self, batch_of_steps: Sequence[Sequence[Dict]]) -> Dict[str, torch.Tensor]:
        instances = [frame for step in batch_of_steps for frame in step]
        return super().__call__(instances)


def make_supervised_data_module(
    tokenizer: transformers.PreTrainedTokenizer,
    data_args,
    training_args=None,
    memory_enabled: bool = True,
    tail_steps: int = 0,
) -> Dict:
    """Make dataset and collator for supervised fine-tuning."""
    if training_args is not None and getattr(training_args, "group_by_episode", False):
        list_data_dict = json.load(open(data_args.data_path, "r"))
        rank = max(training_args.local_rank, 0)
        world_size = training_args.world_size
        num_slots = training_args.per_device_train_batch_size
        steps = build_episode_schedule(
            list_data_dict,
            num_slots,
            seed=training_args.seed,
            rank=rank,
            world_size=world_size,
            tail_steps=tail_steps,
        )
        # DDP：各 rank 的 episode 分片帧数不同 → 步数不同，对齐到全局最小，
        # 否则 allreduce 时快的 rank 会永远等待慢的 rank（训练挂死）。
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            min_steps = torch.tensor(len(steps), dtype=torch.long, device=training_args.device)
            torch.distributed.all_reduce(min_steps, op=torch.distributed.ReduceOp.MIN)
            steps = steps[: int(min_steps.item())]
        num_frames = sum(len(s) for s in steps)
        rank0_print(
            f"[episode-stream] rank={rank}/{world_size}, slots={num_slots}, "
            f"steps={len(steps)}, frames={num_frames}"
        )
        train_dataset = EpisodeStepDataset(list_data_dict, steps, tokenizer, data_args,
                                           attach_slots=memory_enabled)
        data_collator = EpisodeStepCollator(tokenizer=tokenizer, attach_slots=memory_enabled)
    else:
        train_dataset = LazySupervisedDataset(
            tokenizer=tokenizer, data_path=data_args.data_path, data_args=data_args
        )
        data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
    return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)


def check_lora_targets(model, target_modules):
    import torch.nn as nn

    matched = []
    bad = []

    for name, module in model.named_modules():
        short_name = name.split(".")[-1]
        if short_name in target_modules:
            matched.append((name, type(module).__name__))
            if not isinstance(module, nn.Linear):
                bad.append((name, type(module).__name__))

    print("\n===== LoRA target check =====")
    print(f"target_modules = {target_modules}")
    print(f"matched modules = {len(matched)}")

    for name, typ in matched[:80]:
        print(name, typ)

    if bad:
        print("\nBad LoRA targets:")
        for name, typ in bad:
            print(name, typ)
        raise ValueError("LoRA target matched non-Linear modules.")

    print("LoRA target check passed.\n")


def train():
    global local_rank

    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    local_rank = training_args.local_rank
    compute_dtype = (
        torch.float16
        if training_args.fp16
        else (torch.bfloat16 if training_args.bf16 else torch.float32)
    )
    bnb_model_from_pretrained_args = dict(
        torch_dtype=(
            torch.float32
            if training_args.fp16
            else (torch.bfloat16 if training_args.bf16 else torch.float32)
        ),
    )
    if training_args.bits in [4, 8]:
        from transformers import BitsAndBytesConfig

        bnb_model_from_pretrained_args.update(
            dict(
                device_map={"": training_args.device},
                load_in_4bit=training_args.bits == 4,
                load_in_8bit=training_args.bits == 8,
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=training_args.bits == 4,
                    load_in_8bit=training_args.bits == 8,
                    llm_int8_threshold=6.0,
                    llm_int8_has_fp16_weight=False,
                    bnb_4bit_compute_dtype=compute_dtype,
                    bnb_4bit_use_double_quant=training_args.double_quant,
                    bnb_4bit_quant_type=training_args.quant_type,  # {'fp4', 'nf4'}
                ),
            )
        )

    config = transformers.AutoConfig.from_pretrained(
        model_args.model_name_or_path, trust_remote_code=True
    )
    orig_rope_scaling = getattr(config, "rope_scaling", None)
    if orig_rope_scaling is None:
        orig_rope_scaling = {"factor": 1}

    orig_rope_scaling_factor = (
        orig_rope_scaling["factor"] if "factor" in orig_rope_scaling.keys() else 1
    )
    orig_ctx_len = getattr(config, "max_position_embeddings", None)
    if orig_ctx_len:
        orig_ctx_len *= orig_rope_scaling_factor
        if training_args.model_max_length > orig_ctx_len:
            scaling_factor = float(math.ceil(training_args.model_max_length / orig_ctx_len))
            config.rope_scaling = {"type": "linear", "factor": scaling_factor}

    global HISTORY_WINDOW
    HISTORY_WINDOW = model_args.history_window  # 数据窗口在 worker fork 前生效
    global BLIND_POSITION
    BLIND_POSITION = model_args.blind_position  # 位置盲化在 worker fork 前生效

    model = LlavaLlamaAttForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        use_angle_and_norm_loss=model_args.use_angle_and_norm_loss,
        batch_size=training_args.per_device_train_batch_size,
        memory_type=model_args.memory_type,
        memory_mode=model_args.memory_mode,
        gate_loss_weight=model_args.gate_loss_weight,
        align_loss_weight=model_args.align_loss_weight,
        mp_loss_boost=model_args.mp_loss_boost,
        waypoint_head_v2=model_args.waypoint_head_v2,
        tail_waypoint_weight=model_args.tail_waypoint_weight,
        memory_gate_init=model_args.memory_gate_init,
        use_progress_head=model_args.use_progress_head,
        progress_loss_weight=model_args.progress_loss_weight,
        done_loss_weight=model_args.done_loss_weight,
        use_goal_head=model_args.use_goal_head,
        goal_loss_weight=model_args.goal_loss_weight,
        use_count_head=model_args.use_count_head,
        count_loss_weight=model_args.count_loss_weight,
        stop_gate_bce_weight=model_args.stop_gate_bce_weight,
        gt_bank_ratio_floor=model_args.gt_bank_ratio_floor,
        config=config,
        cache_dir=training_args.cache_dir,
        **bnb_model_from_pretrained_args,
    )
    model.config.use_cache = False

    # gate 热启动：底座 checkpoint（baseline_B2-merged 等）残留的 gate=0 会在
    # from_pretrained 时覆盖构造期 gate_init，训练侧加载后显式重置。
    # eval 侧读训练后 checkpoint（gate 随训练落盘），不走此分支。
    if model_args.tune_memory_module and model_args.memory_mode == "key_frame":
        if float(model_args.memory_gate_init) == -1.0:
            # 续训哨兵：保持 ckpt 加载的 gate 训练值（kf v2 从 kf_orig 续训用）
            rank0_print(
                f"[gate-init] memory_gate_init=-1，保持 ckpt 加载值: "
                f"gate={model.memory_module.gate.item():.4f}"
            )
        else:
            rank0_print(
                f"[gate-init] 重置 memory_module.gate: "
                f"{model.memory_module.gate.item():.4f} -> {model_args.memory_gate_init}"
            )
            model.memory_module.gate.data.fill_(float(model_args.memory_gate_init))

    # wp_mem_proj 零初始化兜底：from_pretrained 的 _fast_init 会对 checkpoint 缺失的
    # 子模块重跑 _init_weights（normal(0,0.02)），__init__ 里 post_init 后的置零会被
    # 覆盖——prog3 首跑实测 step0 wp_proj_mag=16.6（应为 0），前 ~300 步 waypoint_loss
    # 被随机注入抬高（5.2→2.15 后自行回落）。缺键（v5 等老底座）→ 加载后显式置零
    # 恢复严格恒等；含键（prog3+ 训练产物续训）→ 保留训练值。
    if hasattr(model, "wp_mem_proj"):
        _idx = os.path.join(model_args.model_name_or_path, "pytorch_model.bin.index.json")
        _has_wp_key = os.path.exists(_idx) and any(
            "wp_mem_proj" in k for k in json.load(open(_idx))["weight_map"]
        )
        if not _has_wp_key:
            rank0_print(
                f"[wp-mem-proj] checkpoint 缺键，重置零初始化: "
                f"|w|={model.wp_mem_proj.weight.abs().mean().item():.4f} -> 0"
            )
            torch.nn.init.zeros_(model.wp_mem_proj.weight)

    # v5 stop_gate_mlp 恒等初始化兜底（同上 _fast_init 覆盖问题）：末层零权重 +
    # bias=4 → 输出恒 σ(4)≈0.982（恒等起步，不伤底座已学飞行）。缺键（prog4 等
    # 老底座）→ 加载后显式重置；含键（prog5+ 训练产物续训）→ 保留训练值。
    if getattr(model, "use_count_head", False):
        _idx = os.path.join(model_args.model_name_or_path, "pytorch_model.bin.index.json")
        _has_gate_key = os.path.exists(_idx) and any(
            "stop_gate_mlp" in k for k in json.load(open(_idx))["weight_map"]
        )
        if not _has_gate_key:
            torch.nn.init.zeros_(model.stop_gate_mlp[-1].weight)
            torch.nn.init.constant_(model.stop_gate_mlp[-1].bias, 4.0)
            rank0_print("[stop-gate-init] checkpoint 缺键，重置恒等初始化 gate≈0.982")

    # prog4 死头复活：诊断（2026-10-11，counting/prospective eval 全悬停）确认
    # B2_blind 训练中段把 waypoints_fc 首层 ReLU 打死（head_alive 0.167→0.002），
    # v5 及全部 freeze-trunk 记忆模型原样继承死头（scale 恒 ≈0.1 常数）。死头的
    # 梯度不足以把整层 ReLU 从硬零区拉回（prog2/prog3 各 800+ 步 wp_loss 平台
    # 2.2~3.8 实证），必须重置。复活头与 _init_weights 同分布，配合 v2（LN+GELU
    # 防复发）与 lr_multi 头部 ×10 使用。
    if model_args.revive_waypoint_head:
        model.reinit_waypoint_head()
        rank0_print(
            f"[wp-head-revive] waypoints_fc/waypoints_output/head_norm 已重置: "
            f"v2={model.waypoint_head_v2} "
            f"act={type(model.waypoints_fc[1]).__name__} "
            f"head_norm=({model.head_norm.weight.mean().item():.3f},"
            f"{model.head_norm.bias.mean().item():.3f})"
        )

    # 离线 units 嵌入缓存：命中则训练步内无需跑 7B 前向（省时 + 显存友好）
    if model_args.unit_embed_cache_path and os.path.exists(model_args.unit_embed_cache_path):
        model.unit_embed_cache = torch.load(model_args.unit_embed_cache_path)
        rank0_print(
            f"[unit-cache] 已加载 {len(model.unit_embed_cache)} 条离线 units 嵌入: "
            f"{model_args.unit_embed_cache_path}"
        )

    if model_args.freeze_backbone:
        model.requires_grad_(False)

    if training_args.bits in [4, 8]:
        from peft import prepare_model_for_kbit_training

        model.config.torch_dtype = (
            torch.float32
            if training_args.fp16
            else (torch.bfloat16 if training_args.bf16 else torch.float32)
        )
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=training_args.gradient_checkpointing
        )

    if training_args.lora_enable:
        from peft import LoraConfig, get_peft_model

        target_modules = [
            "v_proj",
            "up_proj",
            "gate_proj",
            "o_proj",
            "q_proj",
            "k_proj",
            "down_proj",
        ]
        lora_config = LoraConfig(
            r=training_args.lora_r,
            lora_alpha=training_args.lora_alpha,
            target_modules=target_modules,
            layers_to_transform=[i for i in range(0, 32)],
            lora_dropout=training_args.lora_dropout,
            bias=training_args.lora_bias,
            task_type="CAUSAL_LM",
        )
        if training_args.bits == 16:
            if training_args.bf16:
                model.to(torch.bfloat16)
            if training_args.fp16:
                model.to(torch.float16)
        rank0_print("Adding LoRA adapters...")
        check_lora_targets(model, target_modules)
        model = get_peft_model(model, lora_config)

    if training_args.bits == 16 and training_args.bf16:
        model.to(torch.bfloat16)

    if "mpt" in model_args.model_name_or_path:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            model_max_length=training_args.model_max_length,
            padding_side="right",
        )
    else:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            model_max_length=training_args.model_max_length,
            padding_side="right",
            use_fast=False,
        )

    if model_args.version == "v0":
        if tokenizer.pad_token is None:
            smart_tokenizer_and_embedding_resize(
                special_tokens_dict=dict(pad_token="[PAD]"),
                tokenizer=tokenizer,
                model=model,
            )
    elif model_args.version == "v0.5":
        tokenizer.pad_token = tokenizer.unk_token
    else:
        tokenizer.pad_token = tokenizer.unk_token
        if model_args.version in conversation_lib.conv_templates:
            conversation_lib.default_conversation = conversation_lib.conv_templates[
                model_args.version
            ]  # imgsp_uav
        else:
            conversation_lib.default_conversation = conversation_lib.conv_templates["vicuna_v1"]

    if model_args.vision_tower is not None:
        model.get_model().initialize_vision_modules(
            model_args=model_args, fsdp=training_args.fsdp, max_token=training_args.model_max_length
        )

        vision_tower = model.get_vision_tower()
        vision_tower.to(
            dtype=torch.bfloat16 if training_args.bf16 else torch.float16,
            device=training_args.device,
        )

        data_args.image_processor = vision_tower.image_processor
        data_args.is_multimodal = True

        model.config.image_aspect_ratio = data_args.image_aspect_ratio
        model.config.image_grid_pinpoints = data_args.image_grid_pinpoints

        model.config.tune_mm_mlp_adapter = training_args.tune_mm_mlp_adapter = (
            model_args.tune_mm_mlp_adapter
        )
        if model_args.tune_mm_mlp_adapter:
            model.requires_grad_(False)
            for p in model.get_model().mm_projector.parameters():
                p.requires_grad = True

        model.config.freeze_mm_mlp_adapter = training_args.freeze_mm_mlp_adapter
        if training_args.freeze_mm_mlp_adapter:
            for p in model.get_model().mm_projector.parameters():
                p.requires_grad = False

        if model_args.tune_memory_module:
            for p in model.memory_module.parameters():
                p.requires_grad = True

        if training_args.bits in [4, 8]:
            model.get_model().mm_projector.to(dtype=compute_dtype, device=training_args.device)

        model.config.mm_use_im_start_end = data_args.mm_use_im_start_end = (
            model_args.mm_use_im_start_end
        )
        training_args.use_im_start_end = model_args.mm_use_im_start_end
        model.config.mm_use_im_patch_token = model_args.mm_use_im_patch_token
        model.initialize_vision_tokenizer(model_args, tokenizer=tokenizer)

    smarter_tokenizer_and_embedding_resize(
        special_tokens_list=["<wp>", "<his>"], tokenizer=tokenizer, model=model
    )

    # reentrant checkpointing 需要 inputs_embeds 带梯度，否则 backward 在 decoder 输入处
    # 被切断（"None of the inputs have requires_grad=True"）。必须在 embedding resize
    # 之后注册：resize 会替换 embed_tokens 模块，先注册的 hook 随旧模块失联。
    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:

            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)

            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    model.get_special_token_id(
        {
            "<wp>": tokenizer.encode("<wp>")[1],
            "<his>": tokenizer.encode("<his>")[1],
            ",": tokenizer.encode(",")[1],
            ";": tokenizer.encode(";")[1],
        }
    )

    # all the attention modules require grad
    model.get_model().initialize_attention_modules(model_args)

    if model_args.freeze_backbone and not model_args.tune_mm_mlp_adapter:
        # 上面的 initialize_vision_modules / initialize_attention_modules 会把 mm_projector
        # 和 vlm_att projector 重新置为 requires_grad=True（LoRA 时代的遗留，共 ~31.4M 参数
        # 在 freeze 配置下被无声解冻）。这里按 freeze 配置收回，只保留 memory_module 可训练。
        for p in model.get_model().mm_projector.parameters():
            p.requires_grad = False
        for name, p in model.get_model().named_parameters():
            if "vlm_att" in name:
                p.requires_grad = False
        # smarter_tokenizer_and_embedding_resize（在全部 freeze 逻辑之后调用）会把
        # embed_tokens/lm_head 重新置为 requires_grad=True（各 131M，无声混入训练）。
        model.get_input_embeddings().weight.requires_grad = False
        if hasattr(model, "lm_head") and model.lm_head.weight is not model.get_input_embeddings().weight:
            model.lm_head.weight.requires_grad = False

    if training_args.bits in [4, 8]:
        from peft.tuners.lora import LoraLayer

        for name, module in model.named_modules():
            if isinstance(module, LoraLayer):
                if training_args.bf16:
                    module = module.to(torch.bfloat16)
            if "norm" in name:
                module = module.to(torch.float32)
            if "lm_head" in name or "embed_tokens" in name:
                if hasattr(module, "weight"):
                    if training_args.bf16 and module.weight.dtype == torch.float32:
                        module = module.to(torch.bfloat16)

    data_module = make_supervised_data_module(
        tokenizer=tokenizer, data_args=data_args, training_args=training_args,
        memory_enabled=model_args.memory_mode not in (None, "none"),
        tail_steps=model_args.episode_tail_steps,
    )

    if model_args.tune_waypoint_predictor:
        for p in model.waypoint_emb.parameters():
            p.requires_grad = True
        for p in model.waypoints_fc.parameters():
            p.requires_grad = True
        for p in model.waypoints_output.parameters():
            p.requires_grad = True
        for p in model.head_norm.parameters():
            p.requires_grad = True
        for p in model.history_preprocessor.parameters():
            p.requires_grad = True

    if model_args.use_progress_head:
        for p in model.progress_head.parameters():
            p.requires_grad = True

    # v3 新增可训练组件：goal_head（终点读出）+ wp_mem_proj（waypoint 头记忆直连
    # 零初始化投影——属于记忆通路，随 tune_memory_module 解冻）
    if model_args.use_goal_head:
        for p in model.goal_head.parameters():
            p.requires_grad = True
    # v5 新增可训练组件：count_head（地标计数读出）+ stop_gate_mlp（停止执行门）
    if model_args.use_count_head:
        for p in model.count_head.parameters():
            p.requires_grad = True
        for p in model.stop_gate_mlp.parameters():
            p.requires_grad = True
    if model_args.tune_memory_module and hasattr(model, "wp_mem_proj"):
        for p in model.wp_mem_proj.parameters():
            p.requires_grad = True

    # noInject 配方：解冻块之后按 parts 硬冻结注入通路（B1 只冻 wp_mem_proj，
    # 与 prog7 唯一人为差异 = 定罪主凶直连；B2 全冻兜底见 ModelArguments 注记）
    _fz_parts = {s.strip() for s in model_args.freeze_injection_parts.split(",") if s.strip()}
    if _fz_parts - {"gate", "wp_mem_proj"}:
        raise ValueError(f"freeze_injection_parts 非法取值: {model_args.freeze_injection_parts!r}")
    if _fz_parts:
        _fz_msgs = []
        if "gate" in _fz_parts:
            model.memory_module.gate.requires_grad_(False)
            _fz_msgs.append(f"memory_module.gate={model.memory_module.gate.item():.6f}")
        if "wp_mem_proj" in _fz_parts:
            model.wp_mem_proj.weight.requires_grad_(False)
            if model.wp_mem_proj.bias is not None:
                model.wp_mem_proj.bias.requires_grad_(False)
            _fz_msgs.append(
                f"wp_mem_proj|w|={model.wp_mem_proj.weight.detach().float().norm().item():.6f}")
        print(f"[freeze-injection] parts={sorted(_fz_parts)} 永不更新: " + "; ".join(_fz_msgs))

    for name, param in model.named_parameters():
        if "lora" in name:
            param.requires_grad = True
        if param.requires_grad:
            print(f"Parameter name: {name}, Parameter shape: {param.shape}")

    if training_args.lora_enable:
        model.print_trainable_parameters()  # 仅 PeftModel 有此方法
    else:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(
            f"trainable params: {trainable:,} || all params: {total:,} || trainable%: {100 * trainable / total:.4f}"
        )
    trainer = LLaVATrainer(model=model, tokenizer=tokenizer, args=training_args, **data_module)
    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    trainer.save_state()

    model.config.use_cache = True

    if training_args.lora_enable:
        print("saving model...")
        state_dict = get_peft_state_maybe_zero_3(model.named_parameters(), training_args.lora_bias)
        non_lora_state_dict = get_peft_state_non_lora_maybe_zero_3(model.named_parameters())
        if training_args.local_rank == 0 or training_args.local_rank == -1:
            model.config.save_pretrained(training_args.output_dir)
            model.save_pretrained(training_args.output_dir, state_dict=state_dict)
            torch.save(
                non_lora_state_dict,
                os.path.join(training_args.output_dir, "non_lora_trainables.bin"),
            )
            safe_save_model_for_hf_trainer(trainer=trainer, output_dir=training_args.output_dir)
        print("saved.")
    else:
        safe_save_model_for_hf_trainer(trainer=trainer, output_dir=training_args.output_dir)


if __name__ == "__main__":
    train()
