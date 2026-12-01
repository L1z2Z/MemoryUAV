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


import os
import warnings
import shutil

from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig, BitsAndBytesConfig
import torch
from llamavid.model import *
from llamavid.constants import DEFAULT_IMAGE_PATCH_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from peft import PeftModel


def load_pretrained_model(model_path, model_base, model_name, batch_size, load_8bit=False, load_4bit=False, device_map="auto", device="cuda", vision_tower=None, image_processor=None):
    kwargs = {"device_map": device_map, "batch_size": batch_size}

    if load_8bit:
        kwargs['load_in_8bit'] = True
    elif load_4bit:
        kwargs['load_in_4bit'] = True
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type='nf4'
        )
    else:
        kwargs['torch_dtype'] = torch.float16

    if 'vid' or 'uav' in model_name.lower():
        # Load LLaMA-VID model
        full_checkpoint = os.path.isfile(os.path.join(model_path, 'pytorch_model.bin.index.json')) or \
                          os.path.isfile(os.path.join(model_path, 'pytorch_model.bin'))
        if model_base is not None:
            # this may be mm projector only
            from peft import PeftModel
            print('Loading LLaVA from base model...')
            tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
            cfg_pretrained = AutoConfig.from_pretrained(model_path)
            # peft 目录 config 的 mm_vision_tower / image_processor 是训练时的相对
            # 路径（相对 Model/LLaMA-UAV），eval 从 repo root 启动 os.path.exists
            # 必失败（"Not find vision tower: ./model_zoo/..."）。显式传入的绝对
            # 路径（eval 脚本的 --vision_tower / --image_processor）优先覆盖。
            if vision_tower:
                cfg_pretrained.mm_vision_tower = vision_tower
                cfg_pretrained.vision_tower = vision_tower
            if image_processor:
                cfg_pretrained.image_processor = image_processor
            model = LlavaLlamaAttForCausalLM.from_pretrained(model_base, low_cpu_mem_usage=True, config=cfg_pretrained, **kwargs)
            model.to(torch.bfloat16)
            mm_projector_weights = torch.load(os.path.join(model_path, 'mm_projector.bin'), map_location='cpu')
            model.load_state_dict(mm_projector_weights, strict=False)
        elif full_checkpoint:
            # 完整权重 checkpoint（merge 工具产物 / 记忆模块训练产物）：
            # config 与全部权重（vlm_att、waypoint head、memory_module）都已在目录内。
            # 坑 1：必须禁用 low_cpu_mem_usage —— meta 初始化不会物化 MHA in_proj_weight 等原生
            #       Parameter，加载后会得到未初始化内存（NaN）；教训见 tools/merge_lora_checkpoint.py
            # 坑 2：保持 bfloat16（训练与 merge 前向验证均为 bf16），不用旧路径的 fp16
            print('Loading full-checkpoint UAV model...')
            tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
            kwargs['torch_dtype'] = torch.bfloat16
            model = LlavaLlamaAttForCausalLM.from_pretrained(model_path, **kwargs)
        else:
            tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
            model = LlavaLlamaAttForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, **kwargs)

    else:
        # Load language model
        if model_base is not None:
            # PEFT model
            
            tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
            model = AutoModelForCausalLM.from_pretrained(model_base, torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map="auto")
            print(f"Loading LoRA weights from {model_path}")
            model = PeftModel.from_pretrained(model, model_path)
            print(f"Merging weights")
            model = model.merge_and_unload()
            print('Convert to FP16...')
            model.to(torch.float16)
        else:
            use_fast = False
            if 'mpt' in model_name.lower():
                tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
                model = AutoModelForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, trust_remote_code=True, **kwargs)
            else:
                tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
                model = AutoModelForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, **kwargs)

    image_processor = None

    if 'vid' or 'uav' in model_name.lower():
        mm_use_im_start_end = getattr(model.config, "mm_use_im_start_end", False)
        mm_use_im_patch_token = getattr(model.config, "mm_use_im_patch_token", True)
        if mm_use_im_patch_token:
            tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
        if mm_use_im_start_end:
            tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
        model.resize_token_embeddings(len(tokenizer))

        vision_tower = model.get_vision_tower()
        if not vision_tower.is_loaded:
            vision_tower.load_model()
        vision_tower.to(device=device, dtype=torch.bfloat16)
        image_processor = vision_tower.image_processor
        model.config.model_path = model_path
        # vlm_att_* 模块在 from_pretrained 之后才创建，其权重由 initialize_attention_modules
        # 从 checkpoint 分片补载（见 llamavid_arch；vision_tower 由 load_model() 从 model_zoo
        # 加载，与 checkpoint 内数值一致——已验证为 bf16(eva) 位级相同）
        model.get_model().initialize_attention_modules(model.config, for_eval=True)
        if full_checkpoint:
            # initialize_attention_modules 新建的模块默认 fp32；训练与 merge 前向验证均为 bf16，统一之
            model.to(torch.bfloat16)

    if hasattr(model.config, "max_sequence_length"):
        context_len = model.config.max_sequence_length
    else:
        context_len = 2048

    return tokenizer, model, image_processor, context_len
