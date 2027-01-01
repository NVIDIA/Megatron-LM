# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

"""Computes theoretical memory footprint for model training."""


import math

import torch

from megatron.training.vocab_utils import model_vocab_size

from .utils import is_hybrid_model, print_rank_0

NUM_BYTES_IN_MEGABYTE = 1024 * 1024


def _get_moe_layer_counts(transformer) -> tuple[int, int, int, list[int]]:
    """Split the transformer block into dense and MoE layers.

    Args:
        transformer: Transformer configuration.

    Returns:
        A tuple of (num_dense_layers, num_moe_layers, moe_ffn_hidden_size, moe_layer_pattern).
        A model without experts is reported as all-dense with a zero-sized expert FFN.
    """
    if transformer.num_moe_experts is None:
        return transformer.num_layers, 0, 0, [0] * transformer.num_layers

    if isinstance(transformer.moe_layer_freq, int):
        moe_layer_pattern = [
            1 if (i % transformer.moe_layer_freq == 0) else 0
            for i in range(transformer.num_layers)
        ]
    elif isinstance(transformer.moe_layer_freq, list):
        moe_layer_pattern = transformer.moe_layer_freq
        assert len(moe_layer_pattern) == transformer.num_layers, (
            f"Invalid length of moe_layer_pattern: {len(moe_layer_pattern)}, "
            f"expected {transformer.num_layers}, "
            f"current moe layer pattern: {transformer.moe_layer_freq}"
        )
    else:
        raise ValueError(f"Invalid moe_layer_freq: {transformer.moe_layer_freq}")

    num_moe_layers = sum(moe_layer_pattern)
    num_dense_layers = transformer.num_layers - num_moe_layers
    return num_dense_layers, num_moe_layers, transformer.moe_ffn_hidden_size, moe_layer_pattern


def compute_weight_and_optimizer_memory(
    model_config, optimizer, *, data_parallel_size: int, world_size: int, verbose=False
):
    transformer = model_config.transformer
    vocab_size = model_vocab_size(
        model_config.vocab_size,
        should_pad_vocab=model_config.should_pad_vocab,
        make_vocab_size_divisible_by=model_config.make_vocab_size_divisible_by,
        tensor_model_parallel_size=transformer.tensor_model_parallel_size,
    )
    swiglu = transformer.gated_linear_unit and transformer.activation_func is torch.nn.functional.silu
    # Attention projection size.
    query_projection_size = transformer.kv_channels * transformer.num_attention_heads
    query_projection_to_hidden_size_ratio = query_projection_size / transformer.hidden_size
    # MoE.
    num_experts = 1 if transformer.num_moe_experts is None else transformer.num_moe_experts
    gated_linear_multiplier = 3 / 2 if swiglu else 1

    shared_expert_ffn_hidden_size = (
        0
        if transformer.moe_shared_expert_intermediate_size is None
        else transformer.moe_shared_expert_intermediate_size
    )

    num_dense_layers, num_moe_layers, moe_ffn_hidden_size, moe_layer_pattern = (
        _get_moe_layer_counts(transformer)
    )
    assert num_dense_layers + num_moe_layers == transformer.num_layers
    if transformer.mtp_num_layers is not None:
        mtp_layer_is_moe = moe_layer_pattern[-1]
        mtp_num_moe_layers = mtp_layer_is_moe * transformer.mtp_num_layers
        mtp_num_dense_layers = (1 - mtp_layer_is_moe) * transformer.mtp_num_layers
    else:
        mtp_num_moe_layers = 0
        mtp_num_dense_layers = 0

    # RMSNorm does not have bias, but LayerNorm has.
    norm_size = 1 if transformer.normalization == "RMSNorm" else 2

    if transformer.multi_latent_attention:
        assert transformer.num_query_groups == transformer.num_attention_heads
        if transformer.q_lora_rank is None:
            q_term = transformer.hidden_size * transformer.num_attention_heads * (transformer.qk_head_dim + transformer.qk_pos_emb_head_dim)
        else:
            ## q lora + rope + q norm
            q_term = transformer.q_lora_rank * (transformer.hidden_size + transformer.num_attention_heads * (transformer.qk_head_dim + transformer.qk_pos_emb_head_dim) + norm_size)
        
        self_attn_term = (
            q_term

            ## kv lora + rope + kv norm
            + transformer.kv_lora_rank
            * (transformer.hidden_size + transformer.num_attention_heads * (transformer.qk_head_dim + transformer.v_head_dim) + norm_size)
            + transformer.hidden_size * transformer.qk_pos_emb_head_dim

            ## o proj
            + (transformer.num_attention_heads * transformer.v_head_dim) * transformer.hidden_size
        )
    else:
        self_attn_term = (
            2
            * transformer.hidden_size
            * transformer.hidden_size
            * (
                # Attention.
                (
                    (1 + (transformer.num_query_groups / transformer.num_attention_heads))
                    * query_projection_to_hidden_size_ratio
                )
            )
        )

    embedding_size = transformer.hidden_size * vocab_size
    final_layernorm = norm_size * transformer.hidden_size
    if (not model_config.share_embeddings_and_output_weights):
        num_parameters_in_embedding_layers = 2 * embedding_size
    else:
        num_parameters_in_embedding_layers = embedding_size

    attention_params = self_attn_term
    dense_mlp_params = 2 * transformer.hidden_size * transformer.ffn_hidden_size * gated_linear_multiplier
    shared_expert_params = 2 * transformer.hidden_size * shared_expert_ffn_hidden_size * gated_linear_multiplier
    # Latent MoE projects tokens down before routed experts and projects them back after
    # combine. Shared experts still operate on the full hidden dimension.
    routed_expert_hidden_size = (
        transformer.moe_latent_size if transformer.moe_latent_size is not None else transformer.hidden_size
    )
    routed_expert_params = (
        2 * routed_expert_hidden_size * moe_ffn_hidden_size * num_experts * gated_linear_multiplier
    )
    active_routed_expert_params = (
        2
        * routed_expert_hidden_size
        * moe_ffn_hidden_size
        * transformer.moe_router_topk
        * gated_linear_multiplier
        if transformer.num_moe_experts is not None
        else 0
    )
    latent_projection_params = (
        2 * transformer.hidden_size * transformer.moe_latent_size
        if transformer.num_moe_experts is not None and transformer.moe_latent_size is not None
        else 0
    )
    layernorm_params = 2 * transformer.hidden_size * norm_size
    router_params = (
        (transformer.hidden_size * num_experts) + (num_experts if transformer.add_bias_linear else 0)
        if transformer.num_moe_experts is not None
        else 0
    )
    shared_expert_gate_params = (
        transformer.hidden_size
        if shared_expert_ffn_hidden_size > 0 and getattr(transformer, "moe_shared_expert_gate", False)
        else 0
    )

    num_parameters_in_transformer_layer_dense = (
        attention_params + dense_mlp_params + layernorm_params
    )
    num_parameters_in_transformer_layer_moe = (
        attention_params
        + shared_expert_params
        + routed_expert_params
        + latent_projection_params
        + layernorm_params
        + router_params
        + shared_expert_gate_params
    )
    num_active_parameters_in_transformer_layer_moe = (
        attention_params
        + shared_expert_params
        + active_routed_expert_params
        + latent_projection_params
        + layernorm_params
        + router_params
        + shared_expert_gate_params
    )
    num_parameters_in_transformer_block = (
        num_parameters_in_transformer_layer_dense * num_dense_layers
        + num_parameters_in_transformer_layer_moe * num_moe_layers
        + final_layernorm
    )
    num_active_parameters_in_transformer_block = (
        num_parameters_in_transformer_layer_dense * num_dense_layers
        + num_active_parameters_in_transformer_layer_moe * num_moe_layers
        + final_layernorm
    )
    num_parameters_in_mtp_block = (
        num_parameters_in_transformer_layer_dense * mtp_num_dense_layers
        + num_parameters_in_transformer_layer_moe * mtp_num_moe_layers
    )
    num_total_parameters = (
        num_parameters_in_transformer_block
        + num_parameters_in_mtp_block
        + num_parameters_in_embedding_layers
    )
    num_active_parameters = (
        num_active_parameters_in_transformer_block
        + num_parameters_in_mtp_block
        + num_parameters_in_embedding_layers
    )
    if verbose:
        print(
            f"Number of parameters in transformer block in billions: "
            f"{num_parameters_in_transformer_block / 10**9: .2f}"
        )
        print(
            f"Number of active parameters in transformer block in billions: "
            f"{num_active_parameters_in_transformer_block / 10**9: .2f}"
        )
        if transformer.mtp_num_layers is not None:
            print(
                f"Number of parameters in mtp block in billions: "
                f"{num_parameters_in_mtp_block / 10**9: .2f}"
            )
        print(
            f"Number of parameters in embedding layers in billions: "
            f"{num_parameters_in_embedding_layers / 10**9:.2f}"
        )
        print(f"Total number of parameters in billions: {num_total_parameters / 10**9:.2f}")
        print(f"Total number of active parameters in billions: {num_active_parameters / 10**9:.2f}")

    expert_tensor_parallel_size = transformer.expert_tensor_parallel_size
    expert_model_parallel_size = transformer.expert_model_parallel_size
    expert_tensor_model_pipeline_parallel_size = (
        expert_tensor_parallel_size
        * expert_model_parallel_size
        * transformer.pipeline_model_parallel_size
    )
    expert_data_parallel_size = world_size // expert_tensor_model_pipeline_parallel_size

    # Split params by how they are held on each rank: regular TP, replicated, or EP/ETP.
    tp_sharded_params_in_transformer_block = (
        (attention_params + dense_mlp_params) * num_dense_layers
        + (attention_params + shared_expert_params) * num_moe_layers
    )
    replicated_params_in_transformer_block = (
        layernorm_params * num_dense_layers
        + (
            layernorm_params
            + latent_projection_params
            + router_params
            + shared_expert_gate_params
        )
        * num_moe_layers
        + final_layernorm
    )
    expert_sharded_params_in_transformer_block = routed_expert_params * num_moe_layers
    tp_sharded_params_in_mtp_block = (
        (attention_params + dense_mlp_params) * mtp_num_dense_layers
        + (attention_params + shared_expert_params) * mtp_num_moe_layers
    )
    replicated_params_in_mtp_block = (
        layernorm_params * mtp_num_dense_layers
        + (
            layernorm_params
            + latent_projection_params
            + router_params
            + shared_expert_gate_params
        )
        * mtp_num_moe_layers
    )
    expert_sharded_params_in_mtp_block = routed_expert_params * mtp_num_moe_layers

    # Most loaded model shard has 1/pp_size transformer layers, 1 mtp block, and 1 embedding layer.
    tp_sharded_params_on_most_loaded_shard = (
        (tp_sharded_params_in_transformer_block / transformer.pipeline_model_parallel_size)
        + tp_sharded_params_in_mtp_block
        + embedding_size
    ) / transformer.tensor_model_parallel_size
    replicated_params_on_most_loaded_shard = (
        replicated_params_in_transformer_block / transformer.pipeline_model_parallel_size
    ) + replicated_params_in_mtp_block
    expert_sharded_params_on_most_loaded_shard = (
        (expert_sharded_params_in_transformer_block / transformer.pipeline_model_parallel_size)
        + expert_sharded_params_in_mtp_block
    ) / (expert_tensor_parallel_size * expert_model_parallel_size)
    num_parameters_on_most_loaded_model_shard = (
        tp_sharded_params_on_most_loaded_shard
        + replicated_params_on_most_loaded_shard
        + expert_sharded_params_on_most_loaded_shard
    )
    if (not model_config.share_embeddings_and_output_weights) and transformer.pipeline_model_parallel_size == 1:
        tp_sharded_params_on_most_loaded_shard += embedding_size / transformer.tensor_model_parallel_size
        num_parameters_on_most_loaded_model_shard += embedding_size / transformer.tensor_model_parallel_size
    if verbose:
        print(
            f"Number of parameters in most loaded shard in billions: "
            f"{num_parameters_on_most_loaded_model_shard / 10**9:.4f}"
        )

    if transformer.pipeline_model_parallel_size > 1:
        # Other shards just have 1/pp_size transformer layers.
        num_parameters_on_other_model_shards = (
            tp_sharded_params_in_transformer_block
            / (transformer.pipeline_model_parallel_size * transformer.tensor_model_parallel_size)
            + replicated_params_in_transformer_block / transformer.pipeline_model_parallel_size
            + expert_sharded_params_in_transformer_block
            / (
                transformer.pipeline_model_parallel_size
                * expert_tensor_parallel_size
                * expert_model_parallel_size
            )
        )
        if verbose:
            print(
                f"Number of parameters in other shards in billions: "
                f"{num_parameters_on_other_model_shards / 10**9:.4f}"
            )

    def num_bytes_per_parameter(data_parallel_size):
        # This estimator assumes bf16 training: bf16 model params, fp32 main gradients,
        # fp32 main params, and fp32 Adam states. See docs/user-guide/features/dist_optimizer.md.
        return 18 if not optimizer.use_distributed_optimizer else 6 + (12 / data_parallel_size)

    weight_and_optimizer_memory = (
        (tp_sharded_params_on_most_loaded_shard + replicated_params_on_most_loaded_shard)
        * num_bytes_per_parameter(data_parallel_size)
        + expert_sharded_params_on_most_loaded_shard
        * num_bytes_per_parameter(expert_data_parallel_size)
    )

    return weight_and_optimizer_memory


def compute_activation_memory(
    model_config, num_microbatches, *, sequence_length: int, micro_batch_size: int, verbose=False
):
    transformer = model_config.transformer
    vocab_size = model_vocab_size(
        model_config.vocab_size,
        should_pad_vocab=model_config.should_pad_vocab,
        make_vocab_size_divisible_by=model_config.make_vocab_size_divisible_by,
        tensor_model_parallel_size=transformer.tensor_model_parallel_size,
    )
    # Using formula in Table 2 of https://arxiv.org/pdf/2205.05198.pdf.
    # We are trying to compute the maximum activation footprint, so all calculations in this
    # function are for the first pipeline stage.

    # TODO: This function needs to take into account query_projection_size potentially being
    # different from hidden_size.

    # Deliberately not modelled, and inaccurate to the extent they apply:
    # - Dropless routing is assumed. moe_expert_capacity_factor with
    #   moe_pad_expert_input_to_capacity scales the routed terms by the capacity factor.
    # - MTP layers are ignored, as they already are in the dense estimate.
    # - Latent MoE fc1/fc2 projection activations are ignored.
    # - The dense/MoE layer mix is taken globally. A model whose MoE layers are spread
    #   unevenly over pipeline stages (a dense prefix, say) will not have its first stage
    #   weighted exactly.

    num_dense_layers, num_moe_layers, moe_ffn_hidden_size, _ = _get_moe_layer_counts(transformer)

    seq_micro_batch = sequence_length * micro_batch_size
    seq_micro_batch_hidden = seq_micro_batch * transformer.hidden_size

    # This function is only reached under selective recompute, where recompute_modules decides
    # which submodules give up their saved activations.
    recompute_modules = set(transformer.recompute_modules or ())
    if transformer.recompute_granularity != "selective":
        recompute_modules = set()
    recompute_moe = "moe" in recompute_modules

    def mlp_intermediate_bytes_per_token(ffn_hidden_size, recompute_activation=False):
        """Saved intermediates of one MLP, in bytes per token.

        The FC1 output, whose width a gated linear unit doubles, plus the activation
        function's output. Both are held in 2 bytes per element.
        """
        fc1_output = 2 * ffn_hidden_size * (2 if transformer.gated_linear_unit else 1)
        activation_output = 0 if recompute_activation else 2 * ffn_hidden_size
        return fc1_output + activation_output

    # The per-layer footprint splits into a term that scales with hidden_size (the attention
    # block, both LayerNorms, the residuals and the dropout masks) and a term that scales with
    # the MLP intermediate size. Together they reproduce the 34 * s * b * h of the paper for a
    # non-gated MLP with ffn_hidden_size == 4 * hidden_size.
    attention_and_norm_memory = 18 * seq_micro_batch_hidden

    # Memory footprint from a dense transformer layer (self-attention and MLP).
    dense_mlp_memory = (
        0
        if "mlp" in recompute_modules
        else seq_micro_batch * mlp_intermediate_bytes_per_token(transformer.ffn_hidden_size)
    )
    dense_layer_memory = attention_and_norm_memory + dense_mlp_memory

    # Memory footprint from a MoE transformer layer. The dense MLP is replaced by an optional
    # shared expert, which still runs at hidden_size over every token, plus the routed experts.
    shared_expert_ffn_hidden_size = (
        0
        if transformer.moe_shared_expert_intermediate_size is None
        else transformer.moe_shared_expert_intermediate_size
    )
    shared_expert_memory = (
        0
        if recompute_moe or "shared_experts" in recompute_modules
        else seq_micro_batch * mlp_intermediate_bytes_per_token(shared_expert_ffn_hidden_size)
    )
    moe_layer_memory = attention_and_norm_memory + shared_expert_memory

    # Latent MoE projects tokens down before the routed experts, so the dispatcher and the
    # experts see moe_latent_size rather than hidden_size.
    routed_expert_hidden_size = (
        transformer.moe_latent_size
        if transformer.moe_latent_size is not None
        else transformer.hidden_size
    )
    # Dropless routing sends every token to moe_router_topk experts. Expert parallelism is
    # carved out of the data-parallel dimension, so every EP rank keeps its own microbatch and
    # dispatch does not reduce the per-rank token count. Under sequence parallelism a rank
    # holds s * b / tp tokens and the dispatcher gathers over expert-tensor parallelism, so a
    # rank ends up with topk * s * b * etp / tp dispatched tokens. Everything below is stated
    # before the final division by tp.
    routed_token_copies = transformer.moe_router_topk * seq_micro_batch if num_moe_layers > 0 else 0
    dispatched_tokens = routed_token_copies * transformer.expert_tensor_parallel_size
    # Permuted (dispatched) tokens plus the expert outputs held for the combine.
    dispatched_token_memory = (
        0 if recompute_moe else 4 * dispatched_tokens * routed_expert_hidden_size
    )
    # FC1 output and activation output inside each expert. The expert FFN width is sharded
    # over expert-tensor parallelism, which cancels the etp factor in dispatched_tokens.
    expert_intermediate_memory = (
        0
        if recompute_moe
        else routed_token_copies
        * mlp_intermediate_bytes_per_token(
            moe_ffn_hidden_size, recompute_activation="moe_act" in recompute_modules
        )
    )
    moe_layer_memory += dispatched_token_memory + expert_intermediate_memory

    if verbose:
        tp_mb = NUM_BYTES_IN_MEGABYTE * transformer.tensor_model_parallel_size
        print(
            "Activation memory footprint per dense transformer layer: "
            f"{dense_layer_memory / tp_mb:.1f} MB"
        )
        if num_moe_layers > 0:
            print(
                "Activation memory footprint per MoE transformer layer: "
                f"{moe_layer_memory / tp_mb:.1f} MB"
            )

    activation_memory = dense_layer_memory * num_dense_layers + moe_layer_memory * num_moe_layers

    # Now add activation memory required for input embeddings, last LayerNorm and output layer.

    # Input to embedding (pp_size microbatches in flight).
    activation_memory += (
        8 * sequence_length * micro_batch_size * transformer.pipeline_model_parallel_size
    )
    # Dropout in embedding layer (pp_size microbatches in flight).
    activation_memory += seq_micro_batch_hidden * transformer.pipeline_model_parallel_size

    # Multiply by interleaved PP memory factor.
    if transformer.virtual_pipeline_model_parallel_size is not None:
        interleaved_schedule_memory_penalty = 1 + (
            (transformer.pipeline_model_parallel_size - 1)
            / (transformer.pipeline_model_parallel_size * transformer.virtual_pipeline_model_parallel_size)
        )
        in_flight_microbatches = math.ceil(
            interleaved_schedule_memory_penalty * transformer.pipeline_model_parallel_size
        )
        if verbose:
            print(
                f"Memory penalty from interleaved schedule: {interleaved_schedule_memory_penalty:.2f}"
            )
            print(f"Number of in-flight microbatches: {in_flight_microbatches}")
        activation_memory *= interleaved_schedule_memory_penalty

    # If using non-interleaved schedule, number of microbatches in pipeline can be less than pp_size,
    # so discount accordingly.
    if transformer.virtual_pipeline_model_parallel_size is None and transformer.pipeline_model_parallel_size > 1:
        if num_microbatches is not None:
            activation_memory *= min(1, num_microbatches / transformer.pipeline_model_parallel_size)
            in_flight_microbatches = min(num_microbatches, transformer.pipeline_model_parallel_size)
        else:
            in_flight_microbatches = transformer.pipeline_model_parallel_size
        if verbose:
            print(f"Number of in-flight microbatches: {in_flight_microbatches}")

    if transformer.pipeline_model_parallel_size == 1:
        # Inputs to output layer and CE loss.
        activation_memory += (
            seq_micro_batch_hidden * 4 * (1 + (vocab_size / transformer.hidden_size))
        )

    # Activation memory is partitioned by TP size due to tensor and sequence model parallelism.
    # The routed-expert terms above are already expressed in the same pre-division units.
    return activation_memory / transformer.tensor_model_parallel_size


def compute_activation_memory_without_sp(
    model_config, num_microbatches, *, sequence_length: int, micro_batch_size: int, verbose=False
):
    transformer = model_config.transformer
    vocab_size = model_vocab_size(
        model_config.vocab_size,
        should_pad_vocab=model_config.should_pad_vocab,
        make_vocab_size_divisible_by=model_config.make_vocab_size_divisible_by,
        tensor_model_parallel_size=transformer.tensor_model_parallel_size,
    )
    """Compute activation memory without sequence parallelism"""

    # 4. Compute per-layer memory
    per_layer_memory = sequence_length * micro_batch_size * transformer.hidden_size * (10 + (24 / transformer.tensor_model_parallel_size))

    if verbose:
        print(
            f"Activation memory footprint per transformer layer (precise, without SP): "
            f"{per_layer_memory / NUM_BYTES_IN_MEGABYTE:.1f} MB"
        )

    # 5. Multiply by number of layers
    total_activation_memory = per_layer_memory * transformer.num_layers

    # 6. Add embedding activations
    # Input to embedding (pp_size microbatches in flight)
    total_activation_memory += (
        8 * sequence_length * micro_batch_size * transformer.pipeline_model_parallel_size
    )
    # Dropout in embedding layer (pp_size microbatches in flight)
    total_activation_memory += (
        sequence_length
        * micro_batch_size
        * transformer.hidden_size
        * transformer.pipeline_model_parallel_size
    )

    # 7. Handle pipeline parallelism schedules
    # Multiply by interleaved PP memory factor
    if transformer.virtual_pipeline_model_parallel_size is not None:
        interleaved_schedule_memory_penalty = 1 + (
            (transformer.pipeline_model_parallel_size - 1)
            / (transformer.pipeline_model_parallel_size * transformer.virtual_pipeline_model_parallel_size)
        )
        in_flight_microbatches = math.ceil(
            interleaved_schedule_memory_penalty * transformer.pipeline_model_parallel_size
        )
        if verbose:
            print(
                f"Memory penalty from interleaved schedule: {interleaved_schedule_memory_penalty:.2f}"
            )
            print(f"Number of in-flight microbatches: {in_flight_microbatches}")
        total_activation_memory *= interleaved_schedule_memory_penalty

    # If using non-interleaved schedule, number of microbatches in pipeline can be less than pp_size
    if transformer.virtual_pipeline_model_parallel_size is None and transformer.pipeline_model_parallel_size > 1:
        if num_microbatches is not None:
            total_activation_memory *= min(1, num_microbatches / transformer.pipeline_model_parallel_size)
            in_flight_microbatches = min(num_microbatches, transformer.pipeline_model_parallel_size)
        else:
            in_flight_microbatches = transformer.pipeline_model_parallel_size
        if verbose:
            print(f"Number of in-flight microbatches: {in_flight_microbatches}")

    # 8. Add output layer memory if needed
    if transformer.pipeline_model_parallel_size == 1:
        # Logits calculation
        logits_size = sequence_length * micro_batch_size * vocab_size
        # The output projection is partitioned across TP
        logits_size /= transformer.tensor_model_parallel_size

        # Outputs from final layer norm
        final_ln_output = sequence_length * micro_batch_size * transformer.hidden_size

        total_activation_memory += (logits_size + final_ln_output) * 2  # multiply by 2 for bytes

    # 9. Add buffer for optimizer and miscellaneous temporaries (5% overhead)
    overhead_factor = 1.05
    total_activation_memory *= overhead_factor

    return total_activation_memory


def report_theoretical_memory(
    cfg, *, sequence_length: int, micro_batch_size: int, data_parallel_size: int,
    world_size: int, num_microbatches=None, verbose=False
):
    if is_hybrid_model(cfg.model):
        print("Theoretical memory footprints not yet supported for hybrid Mamba-Transformer models.")
        return

    weight_and_optimizer_memory = (
        compute_weight_and_optimizer_memory(
            cfg.model, cfg.optimizer, data_parallel_size=data_parallel_size,
            world_size=world_size, verbose=verbose
        ) / NUM_BYTES_IN_MEGABYTE
    )

    # Choose the appropriate activation memory calculation based on parallelism strategy
    if cfg.model.transformer.sequence_parallel and cfg.model.transformer.recompute_granularity == 'selective':
        print_rank_0("compute_activation_memory with SP")
        activation_memory = (
            compute_activation_memory(
                cfg.model, num_microbatches=num_microbatches, sequence_length=sequence_length,
                micro_batch_size=micro_batch_size, verbose=verbose
            )
            / NUM_BYTES_IN_MEGABYTE
        )
    else:
        print_rank_0("compute_activation_memory_without_sp")
        activation_memory = (
            compute_activation_memory_without_sp(
                cfg.model, num_microbatches=num_microbatches, sequence_length=sequence_length,
                micro_batch_size=micro_batch_size, verbose=verbose
            )
            / NUM_BYTES_IN_MEGABYTE
        )

    total_memory = weight_and_optimizer_memory + activation_memory

    print(
        f"Theoretical memory footprints: weight and optimizer={weight_and_optimizer_memory:.2f} MB, "
        f"activation={activation_memory:.2f} MB, total={total_memory:.2f} MB\n"
    )

    return weight_and_optimizer_memory, activation_memory, total_memory
