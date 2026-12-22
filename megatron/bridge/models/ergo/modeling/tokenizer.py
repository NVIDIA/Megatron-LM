# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Assistant-only loss masking for Ergo's Hugging Face chat template."""

import torch

from megatron.bridge.data.conversation_processing import (
    AssistantMaskBoundaryConfig,
    assistant_mask_boundary_config_from_markers,
)
from megatron.core.tokenizers.text.text_tokenizer import MegatronTokenizerText


class ErgoSFTTokenizer(MegatronTokenizerText):
    """Expose Ergo's assistant turns to Bridge without changing the HF chat template."""

    def assistant_mask_from_ids(
        self, conversation: list[dict], input_ids: torch.Tensor
    ) -> tuple[torch.Tensor, int] | None:
        """Read complete Ergo turns once, including reasoning, tool calls and the turn end."""
        # Ergo inserts a default system message when no system or developer turn is present.
        roles = [message["role"] for message in conversation]
        if not any(role in ("system", "developer") for role in roles):
            roles.insert(0, "system")

        if roles[-1] == "assistant" and not (
            conversation[-1].get("content") or conversation[-1].get("tool_calls")
        ):
            return None

        (header,) = self.tokenize("<ctrl0>")
        (end,) = self.tokenize("<ctrl100>")
        starts = (input_ids == header).nonzero().flatten().tolist()
        ends = (input_ids == end).nonzero().flatten().tolist()
        # Embedded delimiters or missing turns require the prefix-based fallback.
        if len(starts) != len(roles) or len(ends) != len(roles):
            return None

        assistant_header = self.tokenize("Assistant<ctrl0>")
        mask = torch.zeros_like(input_ids, dtype=torch.bool)
        content_start = len(input_ids)
        for role, start, stop in zip(roles, starts, ends):
            if start >= stop:
                return None
            if role != "assistant":
                continue
            if (
                input_ids[start + 1 - len(assistant_header) : start + 1].tolist()
                != assistant_header
            ):
                return None
            mask[start + 1 : stop + 1] = True

        if roles[-1] == "assistant":
            # Generation context includes the terminal assistant's reasoning block.
            (reasoning_end,) = self.tokenize("<ctrl2>")
            positions = (input_ids[starts[-1] + 1 : ends[-1]] == reasoning_end).nonzero()
            if positions.numel() != 1:
                return None
            content_start = starts[-1] + 2 + positions.item()
        return mask, content_start

    def assistant_mask_boundary_config(self) -> AssistantMaskBoundaryConfig:
        return assistant_mask_boundary_config_from_markers(
            self,
            assistant_start="Assistant<ctrl0>",
            assistant_end="<ctrl100>",
            role_start_markers={
                "system": "System<ctrl0>",
                "user": "User<ctrl0>",
                "tool": "CodeExecutor<ctrl0>",
            },
        )
