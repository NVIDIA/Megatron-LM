# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

import torch

from megatron.core import parallel_state


def _iter_qk_clip_modules(model_chunk):
    """Yield the attention modules of a model chunk that support QK clipping.

    HybridModel can hold attention in any layer and in nested MTP stacks, so its modules are
    searched recursively; other models keep the decoder-layer traversal.
    """
    # Imported here: the model modules import the optimizer package.
    from megatron.core.models.hybrid.hybrid_model import HybridModel
    from megatron.core.transformer.attention import Attention

    model_module = model_chunk.module.module
    if isinstance(model_module, HybridModel):
        for module in model_module.modules():
            if isinstance(module, Attention):
                yield module
        return
    for transformer_layer in model_module.decoder.layers:
        if hasattr(transformer_layer.self_attention, 'clip_qk'):
            yield transformer_layer.self_attention


def clip_qk(model, log_max_only=False) -> float:
    """
    Clips QK attention logits to prevent numerical instability.

    Args:
        model (List[MegatronModule]): Model chunks containing attention layers.
        log_max_only (bool): If True, only computes max logit without clipping.

    Returns:
        float: The maximum QK logit value across all chunks.
    """

    with torch.no_grad():
        log_max_attention_logit = 0
        for model_chunk in model:
            for attention in _iter_qk_clip_modules(model_chunk):
                current_max_attn_logits = attention.core_attention.current_max_attn_logits
                if current_max_attn_logits is None:
                    continue
                torch.distributed.all_reduce(
                    current_max_attn_logits,
                    op=torch.distributed.ReduceOp.MAX,
                    group=parallel_state.get_data_parallel_group(with_context_parallel=True),
                )
                layer_max_attention_logit = torch.max(current_max_attn_logits).item()
                if layer_max_attention_logit == float("-inf"):
                    continue
                log_max_attention_logit = max(log_max_attention_logit, layer_max_attention_logit)
                if not log_max_only:
                    attention.clip_qk()
                else:
                    # When qk-clip is disabled, clip_qk() is not called and
                    # would otherwise never reset current_max_attn_logits.
                    # Reset it in place so the logged value reflects the
                    # current step and keeps CUDA-graph-captured storage intact.
                    current_max_attn_logits.fill_(float("-inf"))

    return log_max_attention_logit
