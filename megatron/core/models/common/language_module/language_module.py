# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import inspect
import logging
import warnings
from typing import Optional, Tuple, Union

import torch
from torch import Tensor

from megatron.core.config_logger import has_config_logger_enabled
from megatron.core.dist_checkpointing.mapping import ShardedStateDict
from megatron.core.inference.utils import lm_head_can_emit
from megatron.core.models.backends import backend_slot, get_backend_from_config
from megatron.core.ops.loss.backends import select_cross_entropy
from megatron.core.pipeline_parallel.utils import (
    is_pp_first_stage,
    is_pp_last_stage,
    is_vp_first_stage,
    is_vp_last_stage,
)
from megatron.core.process_groups_config import (
    _FALLBACK_REMOVED_IN,
    _FALLBACK_WARNING_SKIP_PREFIXES,
    ProcessGroupCollection,
    warn_global_process_group_fallback,
)
from megatron.core.tensor_observation import is_observing_tensor
from megatron.core.tensor_parallel.layers import log_lm_head_chunking_once
from megatron.core.transformer.cuda_graphs import CudaGraphManager
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.multi_token_prediction import tie_word_embeddings_state_dict
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.utils import ensure_metadata_has_dp_cp_group, set_attention_backend
from megatron.core.utils import get_pg_rank, get_pg_size, make_tp_sharded_tensor_for_checkpoint


def _validate_supplied_collection(owner: str, pg_collection: ProcessGroupCollection) -> None:
    """Check a caller's collection before a language model is built on it."""
    groups = vars(pg_collection)
    for pg_name in ('tp', 'cp', 'pp'):
        if pg_name not in groups:
            raise ValueError(
                f"{owner} pg_collection must explicitly define {pg_name}: the group this rank "
                "belongs to, or None when torch.distributed is not initialized."
            )
    if 'embd' not in groups:
        warnings.warn(
            f"{owner} was given a pg_collection without an embd field and treats it as "
            "embd=None. Set embd explicitly, to None when it is unused; a missing embd becomes "
            f"an error in Megatron Core {_FALLBACK_REMOVED_IN}.",
            FutureWarning,
            skip_file_prefixes=_FALLBACK_WARNING_SKIP_PREFIXES,
        )
    for pg_name in ('tp', 'cp', 'pp', 'embd'):
        if groups.get(pg_name) == torch.distributed.GroupMember.NON_GROUP_MEMBER:
            remedy = (
                "use None on ranks outside the embedding group"
                if pg_name == 'embd'
                else "pass the group this rank belongs to"
            )
            raise ValueError(f"{owner} {pg_name} cannot be NON_GROUP_MEMBER; {remedy}.")
    if torch.distributed.is_initialized():
        for pg_name in ('tp', 'cp', 'pp'):
            if groups[pg_name] is None:
                raise ValueError(
                    f"{owner} requires a participating {pg_name} group when "
                    "torch.distributed is initialized, including for singleton dimensions."
                )


class LanguageModule(MegatronModule):
    """Base language module that has common helper functions used across GPT, BERT etc.

    Args:
        config (TransformerConfig): Input transformer config for the model
        pg_collection (ProcessGroupCollection): Explicit model communication groups with
            ``tp``, ``cp``, ``pp``, and ``embd`` fields. Once distributed is initialized,
            ``tp``, ``cp``, and ``pp`` must be participating groups, including singleton
            dimensions. Use ``embd=None`` on nonparticipating embedding stages; PyTorch's
            NON_GROUP_MEMBER sentinel is not a usable group. Explicit None fields are
            permitted for offline model construction. Omitting the collection, or its
            ``embd`` field, is deprecated: an omitted collection falls back to the global
            groups in ``megatron.core.parallel_state`` without these checks, and an omitted
            ``embd`` is treated as None. Both warn and become errors in Megatron Core 0.23.
            With tied output weights or MTP across distributed pipeline ranks, a stage holding
            the word embeddings or a copy of them needs a usable ``embd`` group once distributed
            is initialized; ``embd=None`` there also warns until 0.23 (T5 raises already).
        require_embedding_group (bool): Require this stage to participate in the resolved
            embedding group, including when the collection is omitted.
    """

    def __init__(
        self,
        config: TransformerConfig,
        pg_collection: Optional[ProcessGroupCollection] = None,
        *,
        require_embedding_group: bool = False,
    ) -> None:
        super().__init__(config=config)
        self._pg_collection_supplied = pg_collection is not None
        if pg_collection is None:
            # The global grid is only a compatibility default: a model built on independent grids
            # (vision encoder + LLM, GTP, MIMO) would get the wrong groups from it. The deprecated
            # path skips the collection-wide checks applied to a caller's collection.
            warn_global_process_group_fallback(type(self).__name__)
            pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        else:
            _validate_supplied_collection(type(self).__name__, pg_collection)
        self.pg_collection = pg_collection
        self.cp_group = pg_collection.cp
        self.tp_group = pg_collection.tp
        self.pp_group = pg_collection.pp
        # A collection without an embd field is deprecated and treated as embd=None, whatever
        # object carries the groups.
        self.embd_group = getattr(pg_collection, 'embd', None)
        if require_embedding_group and self.embd_group in (
            None,
            torch.distributed.GroupMember.NON_GROUP_MEMBER,
        ):
            raise ValueError(
                f"{type(self).__name__} tied pipeline embedding/output stages "
                "require a usable embd group"
            )
        set_attention_backend(self.config)
        self.vp_stage = None
        self.vp_size = self.config.virtual_pipeline_model_parallel_size
        # Choose the cross entropy implementation once, here, rather than on every forward.
        # select_cross_entropy checks TE >= 2.7.0 for full-iteration CUDA graphs here.
        self.vocab_parallel_cross_entropy = backend_slot(
            backend=get_backend_from_config(config),
            name="vocab_parallel_cross_entropy",
            default=lambda: select_cross_entropy(
                cross_entropy_loss_fusion=getattr(config, "cross_entropy_loss_fusion", False),
                cross_entropy_fusion_impl=getattr(config, "cross_entropy_fusion_impl", "native"),
                cuda_graph_impl=getattr(config, "cuda_graph_impl", None),
            ),
        )

    def _setup_mtp_cuda_graphs(self):
        """Wrap `compute_mtp_single_step` with a CudaGraphManager.

        One manager serves the draft steps and the commit pass (`compute_logits=False`): every
        graphed call passes a `cache_key` that names its graph, and the commit pass's
        ("mtp_commit", padded_count) keys are distinct from the draft steps' ("mtp", ...) and
        ("mtp_kv", ...) keys. Replay also checks non-tensor arguments, `compute_logits`
        included, against the captured call.

        Must be called by subclasses after `self.mtp` is created.
        """
        if self.config.cuda_graph_impl == "local":
            self._mtp_cudagraph_manager = CudaGraphManager(
                self.config,
                base_module=self,
                function_name="compute_mtp_single_step",
                need_backward=False,
                inline_capture=True,
            )

    def _is_in_embd_group(self):
        if self.embd_group is None:
            return False
        if torch.distributed.get_rank() in torch.distributed.get_process_group_ranks(
            self.embd_group
        ):
            if getattr(self, 'mtp_process', False):
                return True
            if (
                torch.distributed.get_rank()
                == torch.distributed.get_process_group_ranks(self.embd_group)[0]
            ):
                return is_vp_first_stage(self.vp_stage, self.vp_size) and is_pp_first_stage(
                    self.pp_group
                )
            elif (
                torch.distributed.get_rank()
                == torch.distributed.get_process_group_ranks(self.embd_group)[-1]
            ):
                return is_vp_last_stage(self.vp_stage, self.vp_size) and is_pp_last_stage(
                    self.pp_group
                )
            else:
                return True
        return False

    # pylint: disable=line-too-long
    def compute_language_model_loss(
        self, labels: Tensor, logits: Tensor, return_argmax: bool = False
    ) -> Union[Tensor, Tuple[Tensor, Optional[Tensor]]]:
        """Computes the language model loss (Cross entropy across vocabulary)

        Args:
            labels (Tensor): The labels of dimension [batch size, seq length]
            logits (Tensor): The final logits returned by the output layer of the transformer model
            return_argmax (bool): Also return the argmax of the logits over the full vocabulary,
                [seq length, batch size], when the cross entropy finds it in the same pass (TE's
                fused cross entropy), else None.

        Returns:
            Tensor: Loss tensor of dimensions [batch size, sequence_length], with return_argmax
            as a tuple with the argmax.
        """
        # [b s] => [s b]
        labels = labels.transpose(0, 1).contiguous()
        argmax = None
        parameters = inspect.signature(self.vocab_parallel_cross_entropy).parameters
        kwargs = {}
        if "batch_invariant_tp_shards" in parameters:
            # The batch-invariant softmax denominator uses the row-parallel shard definition.
            kwargs["batch_invariant_tp_shards"] = self.config.batch_invariant_tp_shards
        if return_argmax and "return_argmax" in parameters:
            loss, argmax = self.vocab_parallel_cross_entropy(
                logits, labels, self.tp_group, return_argmax=True, **kwargs
            )
        else:
            loss = self.vocab_parallel_cross_entropy(logits, labels, self.tp_group, **kwargs)
        # [s b] => [b, s]
        loss = loss.transpose(0, 1).contiguous()
        if return_argmax:
            return loss, argmax
        return loss

    def can_chunk_lm_head_loss(
        self,
        labels: Optional[Tensor],
        loss_mask: Optional[Tensor],
        output_weight: Optional[Tensor],
        runtime_gather_output: Optional[bool],
    ) -> bool:
        """Whether the main LM head runs over sequence chunks (``lm_head_loss_num_chunks``).

        The config rejects at build time what it can; the conditions checked here are only
        known per call. A head that cannot be chunked takes the plain path, and says so once.
        """
        num_chunks = getattr(self.config, "lm_head_loss_num_chunks", 1)
        if num_chunks <= 1 or labels is None:
            # Off, or the caller wants the logits themselves.
            return False
        supports = getattr(self.output_layer, "supports_chunked_loss", None)
        if loss_mask is None:
            # The loss mask is the gradient that the loss function sends back.
            reason = "the model was called without a loss mask"
        elif supports is None or not supports(output_weight, runtime_gather_output):
            reason = (
                "the output layer does not support it here (biased or GTP frozen weight, output "
                "gathered across tensor-parallel ranks, deferred embedding wgrad, CPU "
                "offloading or a forward hook that is given the logits)"
            )
        elif is_observing_tensor("output_logits"):
            reason = "the output logits are being observed"
        elif has_config_logger_enabled(self.config):
            reason = "the config logger is recording logits"
        elif not self.config.calculate_per_token_loss and torch.is_grad_enabled():
            # The other reductions divide by counts that only the schedule has.
            reason = "calculate_per_token_loss is off"
        else:
            log_lm_head_chunking_once(
                f"LM head: projecting and scoring the sequence in {num_chunks} chunks "
                "(lm_head_loss_num_chunks)."
            )
            return True
        log_lm_head_chunking_once(
            f"LM head: lm_head_loss_num_chunks={num_chunks} is set but the main head is NOT "
            f"chunked, because {reason}."
        )
        return False

    def compute_chunked_lm_head_loss(
        self,
        hidden_states: Tensor,
        labels: Tensor,
        loss_mask: Tensor,
        output_weight: Optional[Tensor],
    ) -> Tensor:
        """Output projection and cross entropy over sequence chunks.

        Same result as ``output_layer`` followed by ``compute_language_model_loss``, without the
        logits of the whole sequence. See ``LinearCrossEntropyChunked``.

        Args:
            hidden_states (Tensor): Final hidden states, [seq length, batch size, hidden size]
            labels (Tensor): The labels of dimension [batch size, seq length]
            loss_mask (Tensor): The loss mask of dimension [batch size, seq length]
            output_weight (Tensor): Shared embedding/output weight, if any

        Returns:
            Tensor: Loss tensor of dimensions [batch size, sequence_length]
        """

        def chunk_loss_fn(logits: Tensor, start: int, end: int) -> Tensor:
            return self.compute_language_model_loss(
                labels[:, start:end], self._scale_logits(logits)
            )

        upstream = None
        head_weight = self.output_layer.weight if output_weight is None else output_weight
        # The head weight alone can need the gradient: hidden states that arrive detached
        # still train it.
        if torch.is_grad_enabled() and (hidden_states.requires_grad or head_weight.requires_grad):
            # The loss function sums loss * loss_mask and the schedule scales that sum by
            # grad_scale_func, so this is the gradient that will reach the per-token loss.
            upstream = loss_mask.to(torch.float32)
            if self.config.grad_scale_func is not None:
                upstream = upstream * self.config.grad_scale_func(
                    torch.ones(1, device=upstream.device)
                ).to(upstream.dtype)

        return self.output_layer.forward_chunked_loss(
            hidden_states,
            chunk_loss_fn,
            upstream,
            self.config.lm_head_loss_num_chunks,
            weight=output_weight,
        )

    def setup_embeddings_and_output_layer(self) -> None:
        """Sets up embedding layer in first stage and output layer in last stage.

        This function initalizes word embeddings in the final stage when we are
        using pipeline parallelism and sharing word embeddings, and sets up param
        attributes on the embedding and output layers.

        Parameter attributes set:
        - `is_embedding_or_output_parameter`: True for embedding + output layer weights.
          Used by decoupled_lr, Muon optimizer, and other Megatron features.
        - `is_embedding_parameter`: True for MuP "embedding-class" parameters.
          Used by MuP for table-8 style optimizer grouping (base LR/eps for vector-like params).
        """

        # Mark embedding and output layer for decoupled_lr and other features.
        # This is the original Megatron attribute used by decoupled_lr, Muon, FSDP, etc.
        # Include MTP-stage embedding too: it is a duplicated copy of the pre_process
        # embedding (kept in sync via cross-stage all-reduce). Without this tag, the
        # LayerWise distributed optimizer routes it to its Muon-managed buffer and
        # `_emit_bucket(shared_embedding=True)` replicates the (vocab x hidden) tensor
        # across all dp_size shards, blowing up the chunk's buffer by ~8x.
        if (self.pre_process or getattr(self, 'mtp_process', False)) and hasattr(self, 'embedding'):
            self.embedding.word_embeddings.weight.is_embedding_or_output_parameter = True
        if (
            self.post_process
            and hasattr(self, 'output_layer')
            and self.output_layer.weight is not None
        ):
            self.output_layer.weight.is_embedding_or_output_parameter = True

        # Mark embedding-class parameters for MuP optimizer grouping.
        # Under MuP table-8-style grouping, embeddings/output use base LR/eps while
        # hidden matrix-like params use width-scaled LR/eps.
        mtp_process = getattr(self, 'mtp_process', False)
        if self.config.use_mup and (self.pre_process or mtp_process) and hasattr(self, 'embedding'):
            for param in self.embedding.parameters():
                param.is_embedding_parameter = True
        if (
            self.config.use_mup
            and self.post_process
            and hasattr(self, 'output_layer')
            and self.output_layer.weight is not None
        ):
            self.output_layer.weight.is_embedding_parameter = True

        # If share_embeddings_and_output_weights is True, we need to maintain duplicated
        # embedding weights in post processing stage. If use Multi-Token Prediction (MTP),
        # we also need to maintain duplicated embedding weights in mtp process stage.
        # So we need to copy embedding weights from pre processing stage as initial parameters
        # in these cases.
        if not self.share_embeddings_and_output_weights and not getattr(
            self.config, 'mtp_num_layers', 0
        ):
            return

        if self.config.pipeline_model_parallel_size == 1:
            # When the input embedding and the output projection share the same
            # weight tensor on the same pipeline stage, that weight is touched by
            # two different backward producers:
            #   1. The output projection (TE / Megatron TP linear with fused
            #      wgrad accumulation), which writes its wgrad directly into
            #      ``weight.main_grad`` and signals so via
            #      ``weight.grad_added_to_main_grad = True``.
            #   2. ``torch.nn.Embedding`` backward, which produces a real
            #      gradient that flows into ``weight.grad`` via AccumulateGrad.
            #
            # Setting ``zero_out_wgrad`` here tells the DDP post-acc-grad hook
            # in ``DistributedDataParallel._make_backward_post_hook`` to *also*
            # add ``weight.grad`` (the embedding contribution) into
            # ``weight.main_grad`` before the all-reduce, so the two paths are
            # combined exactly once. Without this flag the hook would skip the
            # add for ``grad_added_to_main_grad=True`` params, dropping the
            # embedding's contribution.
            self.shared_embedding_or_output_weight().zero_out_wgrad = True
            return

        self._warn_if_shared_embedding_is_unsynchronized()

        # The shared embedding weights need to be materialized before they are all-reduced.
        self._materialize_shared_embedding_weight()

        if (
            is_vp_first_stage(self.vp_stage, self.vp_size)
            and is_pp_first_stage(self.pp_group)
            and self.pre_process
            and not self.post_process
        ):
            self.shared_embedding_or_output_weight().shared_embedding = True

        if (
            (self.post_process and self.share_embeddings_and_output_weights)
            or getattr(self, 'mtp_process', False)
        ) and not self.pre_process:
            assert not (
                is_vp_first_stage(self.vp_stage, self.vp_size) and is_pp_first_stage(self.pp_group)
            )
            # set weights of the duplicated embedding to 0 here,
            # then copy weights from pre processing stage using all_reduce below.
            weight = self.shared_embedding_or_output_weight()
            weight.data.fill_(0)
            weight.shared = True
            weight.shared_embedding = True
            # The input table's post-update transforms must also reach its tied copies.
            weight.is_word_embedding_parameter = True
            # Keep optimizer grouping consistent for tied embedding/output copies.
            if self.config.use_mup:
                weight.is_embedding_parameter = True

        # Parameters are shared between the word embeddings layers, and the
        # heads at the end of the model. In a pipelined setup with more than
        # one stage, the initial embedding layer and the head are on different
        # workers, so we do the following:
        # 1. Create a second copy of word_embeddings on the last stage, with
        #    initial parameters of 0.0.
        # 2. Do an all-reduce between the first and last stage to ensure that
        #    the two copies of word_embeddings start off with the same
        #    parameter values.
        # 3. In the training loop, before an all-reduce between the grads of
        #    the two word_embeddings layers to ensure that every applied weight
        #    update is the same on both stages.

        # Ensure that first and last stages have the same initial parameter
        # values.
        if torch.distributed.is_initialized():
            if self._is_in_embd_group():
                weight = self.shared_embedding_or_output_weight()
                weight.data = weight.data.cuda()
                torch.distributed.all_reduce(weight.data, group=self.embd_group)

        elif not getattr(LanguageModule, "embedding_warning_printed", False):
            logging.getLogger(__name__).warning(
                "Distributed processes aren't initialized, so the output layer "
                "is not initialized with weights from the word embeddings. "
                "If you are just manipulating a model this is fine, but "
                "this needs to be handled manually. If you are training "
                "something is definitely wrong."
            )
            LanguageModule.embedding_warning_printed = True

    def _warn_if_shared_embedding_is_unsynchronized(self) -> None:
        """Warn when a caller's collection leaves a cross-stage embedding copy unsynchronized.

        With tied output weights or MTP and more than one pipeline stage, the first stage owns the
        word embeddings and a later stage keeps a copy that is initialized and kept in sync over
        ``embd_group``. With ``embd_group`` None on one of these stages, the copy starts at zero
        and is never synchronized. T5 already rejects this case in its constructor.
        """
        if (
            not getattr(self, '_pg_collection_supplied', False)
            or self.embd_group is not None
            or not torch.distributed.is_initialized()
        ):
            return
        if torch.distributed.get_world_size() < get_pg_size(self.pp_group):
            # Checkpoint converters build all target stages in one process using fake groups
            # larger than the executing world, and populate each tied copy themselves.
            return
        keeps_copy = (self.post_process and self.share_embeddings_and_output_weights) or getattr(
            self, 'mtp_process', False
        )
        if not (self.pre_process or keeps_copy):
            return
        warnings.warn(
            f"{type(self).__name__} shares its word embeddings across pipeline stages (tied "
            "output weights or MTP), but its pg_collection has embd=None on this stage, so the "
            "copies are never synchronized. Pass the embedding group of the stages that hold "
            "them; this becomes an error in Megatron Core "
            f"{_FALLBACK_REMOVED_IN}.",
            FutureWarning,
            skip_file_prefixes=_FALLBACK_WARNING_SKIP_PREFIXES,
        )

    def _materialize_shared_embedding_weight(self) -> None:
        """Give a shared embedding copy that was built on the meta device storage and values."""
        if not torch.distributed.is_initialized() or not self._is_in_embd_group():
            return
        weight = self.shared_embedding_or_output_weight()
        if weight is None or not weight.is_meta:
            return
        owner = next(
            module
            for module in self.modules()
            if any(param is weight for param in module.parameters(recurse=False))
        )
        old_params = dict(owner.named_parameters(recurse=False))
        device = torch.cuda.current_device()
        has_initializer = hasattr(owner, "reset_parameters")
        # Owners without an initializer get their values from the checkpoint;
        # zero the storage so the tied-copy all-reduce cannot accidentally sum NaNs.
        allocate = torch.empty_like if has_initializer else torch.zeros_like
        owner._apply(lambda t: allocate(t, device=device) if t.is_meta else t, recurse=False)
        if has_initializer:
            owner.reset_parameters()
        # reset_parameters may replace the Parameter objects (TE does); keep their attributes.
        for name, old_param in old_params.items():
            new_param = owner.get_parameter(name)
            if new_param is old_param:
                continue
            new_param.requires_grad_(old_param.requires_grad)
            for attr, value in vars(old_param).items():
                if not attr.startswith("_") and not hasattr(new_param, attr):
                    setattr(new_param, attr, value)

    def _scale_logits(self, logits: Tensor) -> Tensor:
        """Apply MuP output scaling to logits.

        When MuP is enabled, scales logits by mup_output_mult (auto-set to 1/width_mult
        if left at default) to keep output variance stable across widths.

        Args:
            logits (Tensor): Raw logits from the output layer.

        Returns:
            Tensor: Scaled logits if MuP is enabled and mup_output_mult != 1.0,
                    otherwise unchanged logits.
        """
        if not self.config.use_mup:
            return logits
        if self.config.mup_output_mult != 1.0:
            return logits * self.config.mup_output_mult
        return logits

    def shared_embedding_or_output_weight(self) -> Tensor:
        """Gets the embedding weight or output logit weights when share embedding and output weights set to True
          or when use Multi-Token Prediction (MTP).

        Returns:
            Tensor: During pre processing or MTP process it returns the input embeddings weight while during post processing it returns the final output layers weight
        """
        if self.pre_process or getattr(self, 'mtp_process', False):
            # Multi-Token Prediction (MTP) need both embedding layer and output layer.
            # So there will be both embedding layer and output layer in the mtp process stage.
            # When share_embeddings_and_output_weights is True, the embedding weight is the
            # canonical shared weight and is passed to the output layer during forward.
            assert hasattr(
                self, 'embedding'
            ), f"embedding is needed in this pipeline stage, but it is not initialized."
            return self.embedding.word_embeddings.weight
        elif self.post_process:
            return self.output_layer.weight
        return None

    @property
    def lm_head_can_emit_fp32(self) -> bool:
        """Whether the LM head can emit fp32 logits; reads the batch-invariant mode flag live."""
        return lm_head_can_emit(self.output_layer, torch.float32)

    @torch.inference_mode()
    def compute_mtp_single_step(
        self,
        hidden_states: Tensor,
        next_token_ids: Tensor,
        position_ids: Tensor,
        depth: Optional[int] = None,
        eager: bool = False,
        cache_key=None,
        mtp_inference_context=None,
        compute_logits: bool = True,
    ) -> tuple:
        """Compute a single MTP depth for speculative decoding.

        This is called after speculative token verification to compute MTP
        predictions conditioned on verified tokens only.

        Args:
            hidden_states (Tensor): Hidden states at last accepted positions.
            next_token_ids (Tensor): Correct next token IDs [1, N].
            position_ids (Tensor): Position IDs for the next tokens [1, N].
            depth (int, optional): MTP depth index. Only needed when `mtp_use_repeated_layer` is
                False (each depth uses a distinct layer). Omit for repeated-layer models so that a
                single CUDA graph can serve all depths.
            eager, cache_key: The `CudaGraphManager` works by monkey-patching this argument onto the
                function signature. Explictly including them removes the need for a monkey-patch,
                and makes it straightforward to call the same method with and without eager mode.
                These arguments are consumed by `CudaGraphManager`, if it exists.
            mtp_inference_context: Inference context whose metadata routes the MTP layer's
                draft-attention KV writes and reads, when the MTP KV cache is enabled.
            compute_logits (bool): Run the output layer. The speculative-decoding commit pass
                passes False: it needs only the MTP layer's KV writes, so the output layer and its
                logits are skipped, and the hidden states are not returned either.

        Returns:
            tuple: (new_hidden_states, logits [N, 1, vocab_size]), or (None, None) when
            `compute_logits` is False. A CUDA graph keeps the tensors its function returns
            alive, one set per graph, so the commit pass returns none.
        """
        # CudaGraphManager consumes these args, if it exists
        del eager, cache_key
        layer_idx = 0 if depth is None else depth
        mtp_hidden = self.mtp.layers[layer_idx].forward_single_position(
            hidden_states=hidden_states,
            next_token_ids=next_token_ids,
            position_ids=position_ids,
            embedding=self.embedding,
            inference_context=mtp_inference_context,
        )
        if not compute_logits:
            return None, None

        output_weight = None
        if self.share_embeddings_and_output_weights:
            output_weight = self.shared_embedding_or_output_weight()

        # Speculative decoding is inference-only, and inference consumes logits in fp32: emit
        # them so when the head can, upcast otherwise.
        logits, _ = self.output_layer(
            mtp_hidden,
            weight=output_weight,
            runtime_gather_output=True,
            output_dtype=torch.float32 if self.lm_head_can_emit_fp32 else None,
        )
        # MuP scaling first: a bf16 head scales in bf16, as training does, then the upcast.
        logits = self._scale_logits(logits).float()

        return mtp_hidden, logits

    def sharded_state_dict(
        self,
        prefix: str = '',
        sharded_offsets: Tuple[Tuple[int, int, int]] = (),
        metadata: Optional[dict] = None,
    ) -> ShardedStateDict:
        """Sharded state dict implementation that handles the output layer weights tying.

        Args:
            prefix (str): Module name prefix.
            sharded_offsets (tuple): PP related offsets, expected to be empty at this module level.
            metadata (Optional[Dict]): metadata controlling sharded state dict creation.

        Returns:
            ShardedStateDict: sharded state dict for the LanguageModel
        """
        assert not sharded_offsets, "Unexpected sharded offsets"

        # Guard for cases metadata is not provided
        metadata = ensure_metadata_has_dp_cp_group(metadata)

        sharded_state_dict = super().sharded_state_dict(prefix, sharded_offsets, metadata)

        first_stage_word_emb_key = f'{prefix}embedding.word_embeddings.weight'
        output_layer_weight_key = f'{prefix}output_layer.weight'
        output_layer_bias_key = f'{prefix}output_layer.bias'

        # Multi-Token Prediction (MTP) needs embedding layer in mtp process stage.
        # If MTP is not placed in the pre processing stage, we need to maintain a copy of
        # embedding layer in the mtp process stage and tie it to the embedding in the pre
        # processing stage.
        # Note: MTP loss is computed at post_process stage, so the output_layer on mtp_process
        # rank doesn't need special tying - it's not used for loss computation.
        if getattr(self, 'mtp_process', False) and not self.pre_process:
            emb_weight = self.embedding.word_embeddings.weight
            tie_word_embeddings_state_dict(
                sharded_state_dict,
                emb_weight,
                first_stage_word_emb_key,
                tp_group=self.tp_group,
                dp_cp_group=metadata['dp_cp_group'],
            )
        if self.share_embeddings_and_output_weights:
            self.tie_embeddings_and_output_weights_state_dict(
                sharded_state_dict, output_layer_weight_key, first_stage_word_emb_key, metadata
            )
        elif self.post_process:
            # Make sure the output layer follows the embeddings padding logic
            sharded_state_dict[output_layer_weight_key].allow_shape_mismatch = True

        # Regardless of sharing the output weights with embeddings, we must handle the bias padding
        if self.post_process and output_layer_bias_key in sharded_state_dict:
            sharded_state_dict[output_layer_bias_key].allow_shape_mismatch = True

        return sharded_state_dict

    def tie_embeddings_and_output_weights_state_dict(
        self,
        sharded_state_dict: ShardedStateDict,
        output_layer_weight_key: str,
        first_stage_word_emb_key: str,
        metadata: dict = {},
    ) -> None:
        """Ties the embedding and output weights in a given sharded state dict.

        Args:
            sharded_state_dict (ShardedStateDict): state dict with the weight to tie
            output_layer_weight_key (str): key of the output layer weight in the state dict.
                This entry will be replaced with a tied version
            first_stage_word_emb_key (str): this must be the same as the
                ShardedTensor.key of the first stage word embeddings.

        Returns: None, acts in-place
        """
        if not self.post_process:
            # No output layer
            assert output_layer_weight_key not in sharded_state_dict, sharded_state_dict.keys()
            return

        if self.pre_process:
            # Output layer is equivalent to the embedding already
            return

        # If use Multi-Token Prediction (MTP), we need maintain both embedding layer and output
        # layer in mtp process stage. In this case, if share_embeddings_and_output_weights is True,
        # the shared weights will be stored in embedding layer, and output layer will not have
        # any weight.
        if getattr(self, 'mtp_process', False):
            # No output layer
            assert output_layer_weight_key not in sharded_state_dict, sharded_state_dict.keys()
            return

        # Replace the default output layer with a one sharing the weights with the embedding
        del sharded_state_dict[output_layer_weight_key]
        tensor = self.shared_embedding_or_output_weight()
        last_stage_word_emb_replica_id = (
            1,  # copy of first stage embedding
            0,
            get_pg_rank(metadata['dp_cp_group']),
        )

        sharded_state_dict[output_layer_weight_key] = make_tp_sharded_tensor_for_checkpoint(
            tensor=tensor,
            key=first_stage_word_emb_key,
            replica_id=last_stage_word_emb_replica_id,
            allow_shape_mismatch=True,
            tp_group=self.tp_group,
            dp_cp_group=metadata['dp_cp_group'],
        )
