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
    ):
        """
        memory_type: "waypoint_feat", "hidden_states"
        mode: "every_frame", "key_frame"
        """
        super(MemorySmall, self).__init__()
        self.mode = mode
        self.memory_type = memory_type
        self.bank: List[Optional[torch.Tensor]] = [
            None
        ] * batch_size  # [B][num_frames, 1, D](waypoint_feat) / [B][num_frames, N, D](hidden_states)
        self.batch_size = batch_size
        self.memory_size = memory_size

        self.memory_attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=8, dropout=0.1, batch_first=True
        )

        self.gate = nn.Parameter(torch.zeros(1))

    def reset_memory(self, slot_ids: Optional[List[int]] = None) -> None:
        if slot_ids is not None:
            for slot_id in slot_ids:
                self._reset_slot(slot_id)

    def _reset_slot(self, slot_id: int) -> None:
        self.bank[slot_id] = None

    def store_memory(self, working_memory: torch.Tensor) -> None:
        if self.mode == "every_frame":
            if self.memory_type == "waypoint_feat":
                assert working_memory.dim() == 2, "waypoint_feat should be of shape [B, D]"
                working_memory = working_memory.unsqueeze(1).detach()  # [B, 1, D]
            elif self.memory_type == "hidden_states":
                assert working_memory.dim() == 3, "hidden_states should be of shape [B, N, D]"
                working_memory = working_memory.detach()  # [B, N, D]
            else:
                raise NotImplementedError("Not implemented for this type of memory")

            for i in range(self.batch_size):
                if self.bank[i] is None:
                    self.bank[i] = working_memory[i : i + 1]
                else:
                    self.bank[i] = torch.cat(
                        [self.bank[i], working_memory[i : i + 1]], dim=0
                    )  # [num_frames, 1, D] or [num_frames, N, D]

        elif self.mode == "key_frame":
            if self.memory_type == "waypoint_feat":
                assert working_memory.dim() == 2, "waypoint_feat should be of shape [B, D]"
                working_memory = working_memory.unsqueeze(1).detach()  # [B, 1, D]
            elif self.memory_type == "hidden_states":
                assert working_memory.dim() == 3, "hidden_states should be of shape [B, N, D]"
                working_memory = working_memory.detach()  # [B, N, D]
            else:
                raise NotImplementedError("Not implemented for this type of memory")

            raise NotImplementedError("Key frame mode is not implemented yet")

        else:
            raise NotImplementedError("Not implemented for this mode of memory")

    def integrate_memory(self, working_memory: torch.Tensor) -> torch.Tensor:
        q = working_memory.unsqueeze(1) if self.memory_type == "waypoint_feat" else working_memory
        fused_list = []
        for i in range(self.batch_size):
            if self.bank[i] is None:
                fused_list.append(q[i : i + 1])
            elif self.bank[i] is not None:
                q_i = q[i : i + 1]  # [1, 1, D] or [1, N, D]
                kv = self.bank[i].reshape(
                    1, -1, q_i.size(-1)
                )  # [1, num_frames, D] or [1, num_frames * N, D]
                retrieved_i, _ = self.memory_attn(q_i, kv, kv)
                fused_list.append(q_i + self.gate * retrieved_i)
        fused_memory = torch.cat(fused_list, dim=0)  # [B, 1, D] or [B, N, D]
        return fused_memory.squeeze(1) if self.memory_type == "waypoint_feat" else fused_memory
