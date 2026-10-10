import numpy as np
import torch
from src.model_wrapper.base_model import BaseModelWrapper
from src.model_wrapper.utils.travel_util import *
from src.vlnce_src.dino_monitor_online import DinoMonitor


class TravelModelWrapper(BaseModelWrapper):
    def __init__(self, model_args, data_args):
        self.tokenizer, self.model, self.image_processor = load_model(model_args)
        self.traj_model = load_traj_model(model_args)
        self.model.to(torch.bfloat16)
        self.traj_model.to(dtype=torch.bfloat16, device=self.model.device)
        self.dino_moinitor = None
        self.model_args = model_args
        self.data_args = data_args
        # 仅当 checkpoint 落盘的 config 自带 memory_type 时才传 slot_ids（走记忆分支）。
        # 原始模型（无 memory_module 训练）误入记忆路径虽因 gate=0 数值恒等，
        # 但属意外行为且白白维护 bank。读原始 config.json 而非内存 config——
        # 模型 __init__ 会把默认值写回 config，无法区分"默认"与"显式训练过"。
        try:
            # ⚠ 字段名（2026-10-08 prog2 eval 首次暴露）：eval 侧 ModelArguments
            # （param.py）只有 model_path，没有 model_name_or_path——原来只读后者，
            # AttributeError 被下面的 except 静默吞掉 → _ckpt_has_memory 恒 False →
            # slot_ids 从未传入 → 此前所有 memB2 eval 实际都跑的无记忆分支
            # （progress_head 8192 输入撞 4096 才以 shape 错现形）。
            _ckpt_dir = getattr(model_args, "model_path", None) or getattr(
                model_args, "model_name_or_path", None
            )
            with open(os.path.join(_ckpt_dir, "config.json")) as f:
                _cfg = json.load(f)
            # memory_mode="none" 是无记忆训练的显式落盘值（merge_b2_lora 则直接剥字段），
            # 两种情况都不能进记忆分支。只看 memory_type 存在性会被"__init__ 无条件写回
            # 默认值"的 B2 直存 checkpoint 误判（数值恒等但白维护 bank）。
            self._ckpt_has_memory = "memory_type" in _cfg and _cfg.get("memory_mode") != "none"
            if self._ckpt_has_memory:
                print(
                    f"[eval] memory branch ENABLED: memory_type={_cfg['memory_type']}, "
                    f"memory_mode={_cfg['memory_mode']} (slot_ids/slot_starts 将传入 forward)",
                    flush=True,
                )
        except Exception:
            self._ckpt_has_memory = False

    def _tokenize_instruction_units(self, instructions_units):
        """
        instructions_units: list[list[str]]
            [['intersection', 'a red Coca-Cola sign', ...]]

        return: list[dict]
            [
                {
                    'input_ids': Tensor[num_units, L],
                    'attention_mask': Tensor[num_units, L]
                },
                ...
            ]
        """
        if instructions_units is None:
            return None

        tokenized_units = []
        for units in instructions_units:
            if units is None:
                tokenized_units.append(None)
                continue

            enc = self.tokenizer(
                units,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=32,
                add_special_tokens=True,
            )

            tokenized_units.append(
                {
                    "input_ids": enc["input_ids"].to(self.model.device),
                    "attention_mask": enc["attention_mask"].to(self.model.device),
                }
            )

        return tokenized_units

    def prepare_inputs(
        self,
        episodes,
        target_positions,
        instructions_units: Optional[list[list[str]]] = None,
        assist_notices=None,
    ):
        """
        episodes: [[{}, ..., {}], [{}, ..., {}]] (batch_size = 2)
        episodes[0][0].keys() = dict_keys(['sensors', 'instruction', 'trajectory_dir', 'teacher_action', 'rgb', 'depth', 'rgb_record', 'depth_record'])
        self.data_args: DataArguments(data_path=None, lazy_preprocess=False, is_multimodal=False, image_grid_pinpoints=None, input_prompt=None, refine_prompt=True, mm_use_im_start_end=False)
        """
        inputs = []
        rot_to_targets = []
        # import pdb; pdb.set_trace()
        for i in range(len(episodes)):
            input_item, rot_to_target = prepare_data_to_inputs(
                episodes=episodes[i],
                tokenizer=self.tokenizer,
                image_processor=self.image_processor,
                data_args=self.data_args,
                target_point=target_positions[i],
                instruction_units=instructions_units[i] if instructions_units is not None else None,
                assist_notice=assist_notices[i] if assist_notices is not None else None,
            )
            inputs.append(input_item)
            rot_to_targets.append(rot_to_target)
        batch = inputs_to_batch(tokenizer=self.tokenizer, instances=inputs)
        """
        batch.keys() = dict_keys(['input_ids', 'labels', 'attention_mask', 'images', 'prompts', 'historys', 'orientations', 'instructions_units'])
        """
        # import pdb; pdb.set_trace() # 检查 batch 内容，prompts 和 instructions_units 是不是文本形式
        inputs_device = {
            k: v.to(self.model.device)
            for k, v in batch.items()
            if "prompts" not in k
            and "instructions_units" not in k
            and "images" not in k
            and "historys" not in k
        }
        inputs_device["prompts"] = [item for item in batch["prompts"]]
        inputs_device["instructions_units"] = self._tokenize_instruction_units(
            batch["instructions_units"]
        )
        if getattr(self, "_ckpt_has_memory", False):
            inputs_device["slot_ids"] = torch.arange(len(episodes)).to(self.model.device)
            inputs_device["slot_starts"] = torch.tensor(
                [len(ep) == 1 for ep in episodes], dtype=torch.bool
            ).to(self.model.device)
        inputs_device["images"] = [item.to(self.model.device) for item in batch["images"]]
        inputs_device["historys"] = [
            item.to(device=self.model.device, dtype=self.model.dtype) for item in batch["historys"]
        ]
        inputs_device["orientations"] = inputs_device["orientations"].to(dtype=self.model.dtype)
        inputs_device["return_waypoints"] = True
        inputs_device["use_cache"] = False
        """
        inputs_device.keys() = dict_keys(['input_ids', 'labels', 'attention_mask', 'orientations', 'prompts', 'images', 'historys', 'return_waypoints', 'use_cache'])
        """
        return inputs_device, rot_to_targets

    def run_llm_model(self, inputs):
        waypoints_llm = self.model(**inputs).cpu().to(dtype=torch.float32).numpy()

        if not np.isfinite(waypoints_llm).all():
            print("[nan_check] raw LLM waypoint has NaN/Inf:", waypoints_llm, flush=True)

        waypoints_llm_new = []

        for waypoint in waypoints_llm:
            direction = waypoint[:3]
            scale = waypoint[3]

            direction_norm = np.linalg.norm(direction)

            if (
                not np.isfinite(direction).all()
                or not np.isfinite(scale)
                or not np.isfinite(direction_norm)
                or direction_norm < 1e-6
            ):
                print(
                    "[nan_guard] invalid LLM waypoint, use fallback local target:",
                    waypoint,
                    flush=True,
                )
                waypoint_new = np.array([2.0, 0.0, 0.0], dtype=np.float32)
            else:
                waypoint_new = direction / (1e-6 + direction_norm) * scale

            waypoints_llm_new.append(waypoint_new.astype(np.float32))

        return np.array(waypoints_llm_new, dtype=np.float32)

    def run_traj_model(self, episodes, waypoints_llm_new, rot_to_targets):
        inputs = prepare_data_to_traj_model(
            episodes, waypoints_llm_new, self.image_processor, rot_to_targets
        )

        if not torch.isfinite(inputs["target"]).all():
            print("[nan_check] traj_model input target has NaN/Inf:", inputs["target"], flush=True)

        waypoints_traj = self.traj_model(inputs, None)

        if not torch.isfinite(waypoints_traj).all():
            print("[nan_check] traj_model output has NaN/Inf:", waypoints_traj, flush=True)

        refined_waypoints = waypoints_traj.cpu().to(dtype=torch.float32).numpy()
        refined_waypoints = transform_to_world(refined_waypoints, episodes)

        if not all(np.isfinite(np.asarray(wp, dtype=np.float32)).all() for wp in refined_waypoints):
            print("[nan_check] transform_to_world output has NaN/Inf", flush=True)

        return refined_waypoints

    def eval(self):
        self.model.eval()
        self.traj_model.eval()

    def run(self, inputs, episodes, rot_to_targets):
        waypoints_llm_new = self.run_llm_model(inputs)
        refined_waypoints = self.run_traj_model(episodes, waypoints_llm_new, rot_to_targets)
        return refined_waypoints

    def predict_done(self, episodes, object_infos):
        prediction_dones = []
        if self.dino_moinitor is None:
            self.dino_moinitor = DinoMonitor.get_instance()
        for i in range(len(episodes)):
            prediction_done = self.dino_moinitor.get_dino_results(episodes[i], object_infos[i])
            prediction_dones.append(prediction_done)
        return prediction_dones
