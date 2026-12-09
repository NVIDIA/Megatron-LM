# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Container validation is read-only; runtime initialization owns derivation."""

import copy
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from megatron.core.datasets.gpt_dataset import GPTDatasetConfig, MockGPTDataset
from megatron.core.models.common.embeddings.language_model_embedding import LanguageModelEmbedding
from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
from megatron.core.rerun_state_machine import RerunStateMachine
from megatron.core.transformer import TransformerConfig
from megatron.training import global_vars
from megatron.training.config import (
    AlgorithmConfigContainer,
    CheckpointConfig,
    InferenceConfigContainer,
    InferenceSetupConfig,
    RLConfig,
    RootConfigContainer,
)
from megatron.training.config.comm_overlap import CommOverlapConfig
from megatron.training.config.dataset_config import DataConfig
from megatron.training.config.mixed_precision import MixedPrecisionConfig, bf16_mixed
from megatron.training.datasets.sft_dataset import MockSFTDataset, SFTDatasetConfig
from megatron.training.models import (
    BertModelConfig,
    GPTModelConfig,
    HybridModelConfig,
    LLaVAModelConfig,
    MimoBuildConfig,
    T5ModelConfig,
)
from megatron.training.models.base import ModelConfig
from megatron.training.models.distillation import DistillationConfig


@pytest.mark.parametrize("as_string", [False, True], ids=["object", "recipe"])
@pytest.mark.parametrize("invalid_optimizer", [False, True], ids=["valid", "invalid"])
def test_mixed_precision_validation_preserves_live_configs(
    run_config, as_string, invalid_optimizer
):
    cfg = run_config
    cfg.mixed_precision = "bf16_mixed" if as_string else bf16_mixed()
    if invalid_optimizer:
        cfg.optimizer.optimizer = "sgd"
        cfg.optimizer.use_precision_aware_optimizer = True
        cfg.optimizer.optimizer_cpu_offload = True
    before = copy.deepcopy(cfg.to_dict())

    for _ in range(2):
        if invalid_optimizer:
            with pytest.raises(AssertionError, match="only supported with adam"):
                cfg.validate()
        else:
            cfg.validate()
        assert cfg.to_dict() == before
        assert not cfg._finalized


@pytest.mark.parametrize("effective_gather", [False, True], ids=["disable", "enable"])
def test_mixed_precision_validation_uses_effective_ddp_for_cpu_offload(
    run_config, effective_gather
):
    cfg = run_config
    cfg.optimizer.optimizer_cpu_offload = True
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.ddp.fp8_param_gather = not effective_gather
    cfg.mixed_precision = bf16_mixed()
    cfg.mixed_precision.fp8 = "e4m3"
    cfg.mixed_precision.fp8_recipe = "tensorwise"
    cfg.mixed_precision.fp8_param_gather = effective_gather

    if effective_gather:
        with pytest.raises(AssertionError, match="fp8-recipe delayed"):
            cfg.validate()
    else:
        cfg.validate()


@pytest.mark.parametrize("as_string", [False, True], ids=["object", "recipe"])
def test_mixed_precision_finalization_applies_overrides_before_derivation(run_config, as_string):
    cfg = run_config
    cfg.train.micro_batch_size = 1
    cfg.mixed_precision = "bf16_mixed" if as_string else bf16_mixed()
    cfg.model.transformer.fp16 = True
    cfg.model.transformer.params_dtype = torch.float16
    cfg.optimizer.fp16 = True
    cfg.optimizer.params_dtype = torch.float16
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.ddp.reduce_scatter_with_fp32_accumulation = True

    cfg.finalize()

    assert isinstance(cfg.mixed_precision, MixedPrecisionConfig)
    assert cfg.model.transformer.bf16 is True
    assert cfg.model.transformer.fp16 is False
    assert cfg.model.transformer.params_dtype == torch.bfloat16
    assert cfg.model.transformer.pipeline_dtype == torch.bfloat16
    assert cfg.optimizer.bf16 is True
    assert cfg.optimizer.fp16 is False
    assert cfg.optimizer.params_dtype == torch.bfloat16
    assert cfg.ddp.grad_reduce_in_fp32 is True
    assert cfg.ddp.reduce_scatter_with_fp32_accumulation is False
    assert cfg._finalized

    resolved = copy.deepcopy(cfg.to_dict())
    cfg.finalize()
    assert cfg.to_dict() == resolved


def test_mixed_precision_reaches_non_proxy_model_transformer(run_config, monkeypatch):
    cfg = run_config
    cfg.train.micro_batch_size = 1
    cfg.model = BertModelConfig(transformer=cfg.model.transformer, seq_length=16)
    cfg.mixed_precision = "bf16_mixed"
    before = copy.deepcopy(cfg.to_dict())
    validated_transformers = []
    validate_model = BertModelConfig.validate

    def validate_effective_model(model):
        validated_transformers.append(model.transformer)
        assert model.transformer.bf16 is True
        assert model.transformer.params_dtype == torch.bfloat16
        validate_model(model)

    monkeypatch.setattr(BertModelConfig, "validate", validate_effective_model)
    cfg.validate()

    assert validated_transformers
    assert all(transformer is not cfg.model.transformer for transformer in validated_transformers)
    assert cfg.to_dict() == before
    assert not cfg._finalized

    cfg.finalize()

    assert cfg.model.transformer.bf16 is True
    assert cfg.model.transformer.params_dtype == torch.bfloat16
    assert cfg.model.transformer.pipeline_dtype == torch.bfloat16
    assert cfg.optimizer.bf16 is True
    assert cfg.optimizer.params_dtype == torch.bfloat16
    assert cfg._finalized


@pytest.mark.parametrize(
    "recipe,dtype", [("bf16_mixed", torch.bfloat16), ("fp16_mixed", torch.float16)]
)
@pytest.mark.parametrize("fp32_residual", [False, True])
def test_mixed_precision_pipeline_buffers_match_residual_dtype(
    run_config, monkeypatch, recipe, dtype, fp32_residual
):
    monkeypatch.setattr("megatron.training.config.container.safe_get_world_size", lambda: 2)
    cfg = run_config
    cfg.train.micro_batch_size = 1
    cfg.mixed_precision = recipe
    cfg.model.transformer = TransformerConfig(
        num_layers=2,
        hidden_size=32,
        num_attention_heads=4,
        pipeline_model_parallel_size=2,
        pipeline_dtype=dtype,
        fp32_residual_connection=fp32_residual,
        batch_p2p_sync=False,
    )
    before = copy.deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    cfg.finalize()
    transformer = cfg.model.transformer
    expected_dtype = torch.float32 if fp32_residual else dtype
    assert transformer.params_dtype == dtype
    assert cfg.optimizer.params_dtype == dtype
    assert transformer.pipeline_dtype == expected_dtype

    # Exercise Core's residual conversion without distributed embedding initialization.
    embedding = LanguageModelEmbedding.__new__(LanguageModelEmbedding)
    torch.nn.Module.__init__(embedding)
    embedding.config = transformer
    embedding.word_embeddings = torch.nn.Embedding(8, transformer.hidden_size, dtype=dtype)
    embedding.add_position_embedding = False
    embedding.reduce_scatter_embeddings = False
    embedding.tokentype_embeddings = None
    embedding.embedding_dropout = torch.nn.Identity()
    residual = embedding(torch.tensor([[1, 2]]), position_ids=None)

    # Keep native receive allocation, but use CPU tensors and skip transport.
    communicator = P2PCommunicator.__new__(P2PCommunicator)
    communicator.config = transformer
    communicator.pp_group = None
    communicator.prev_rank = 0
    communicator.next_rank = 0
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    monkeypatch.setattr(
        "megatron.core.pipeline_parallel.p2p_communication._batched_p2p_ops", lambda **kwargs: []
    )
    recv_prev, recv_next, _ = communicator._communicate(
        tensor_send_next=None,
        tensor_send_prev=None,
        recv_prev=True,
        recv_next=True,
        tensor_shape=residual.shape,
    )
    assert residual.dtype == recv_prev.dtype == recv_next.dtype == expected_dtype


@pytest.mark.parametrize("with_mixed_precision", [False, True])
@pytest.mark.parametrize("effective_grad_reduce", [False, True], ids=["disable", "enable"])
def test_comm_overlap_validation_uses_private_effective_configs(
    run_config, monkeypatch, with_mixed_precision, effective_grad_reduce
):
    monkeypatch.setattr("megatron.training.config.container.safe_get_world_size", lambda: 2)
    cfg = run_config
    cfg.optimizer.use_distributed_optimizer = True
    cfg.ddp.overlap_grad_reduce = not effective_grad_reduce
    cfg.model.transformer.batch_p2p_comm = True
    cfg.comm_overlap = CommOverlapConfig(
        tp_comm_overlap=True,  # TP=1 disables this on the private overlap config.
        data_parallel_size=None,  # Only DP-dependent defaults wait for finalization.
        overlap_param_gather=True,
        overlap_grad_reduce=effective_grad_reduce,
    )
    if with_mixed_precision:
        cfg.mixed_precision = "bf16_mixed"
    before = copy.deepcopy(cfg.to_dict())
    overlap_before = copy.deepcopy(vars(cfg.comm_overlap))

    for _ in range(2):
        if effective_grad_reduce:
            cfg.validate()
        else:
            with pytest.raises(AssertionError, match="overlap-grad-reduce"):
                cfg.validate()
        assert cfg.to_dict() == before
        # Serialization omits the dynamically captured user overrides.
        assert vars(cfg.comm_overlap) == overlap_before
        assert not cfg._finalized


@pytest.mark.parametrize(
    "live,section,refused",
    [(False, True, True), (True, False, False)],
    ids=["section-enables", "section-disables"],
)
def test_distillation_rule_reads_the_validated_training_container(
    run_config, monkeypatch, live, section, refused
):
    # The root's distillation rule checks the student as it will train: with comm_overlap
    # applied, which validation does on a private copy, not as the live container has it.
    monkeypatch.setattr("megatron.training.config.comm_overlap.HAVE_TE", True)
    transformer = run_config.model.transformer
    transformer.tensor_model_parallel_size = 2
    transformer.sequence_parallel = True
    transformer.tp_comm_overlap = live
    run_config.comm_overlap = CommOverlapConfig(tp_comm_overlap=section)
    teacher = GPTModelConfig(transformer=copy.deepcopy(transformer), seq_length=16, vocab_size=128)
    root = RootConfigContainer(
        training=run_config,
        algorithm=AlgorithmConfigContainer(
            distillation=DistillationConfig(teacher_load="/teacher", teacher_model=teacher)
        ),
    )

    if refused:
        with pytest.raises(ValueError, match="incompatible with tp_comm_overlap"):
            root.validate()
    else:
        root.validate()


def test_comm_overlap_explicit_disable_overrides_optimizer_during_validation(
    run_config, monkeypatch
):
    cfg = run_config
    cfg.train.micro_batch_size = 1
    cfg.optimizer.use_distributed_optimizer = True
    cfg.optimizer.overlap_param_gather = True
    cfg.ddp.overlap_grad_reduce = False
    cfg.comm_overlap = CommOverlapConfig(tp_comm_overlap=False, overlap_param_gather=False)
    before = copy.deepcopy(cfg.to_dict())
    overlap_before = copy.deepcopy(vars(cfg.comm_overlap))
    monkeypatch.setattr(
        "megatron.training.config.container.safe_get_world_size",
        Mock(side_effect=AssertionError("offline validation must not inspect the launch")),
    )

    cfg.validate()
    assert cfg.to_dict() == before
    assert vars(cfg.comm_overlap) == overlap_before

    monkeypatch.setattr("megatron.training.config.container.safe_get_world_size", lambda: 2)
    cfg.finalize()
    assert cfg.optimizer.overlap_param_gather is False
    assert cfg.ddp.overlap_grad_reduce is True
    assert cfg._finalized


@pytest.mark.parametrize("launch_world_size", [1, 4])
def test_comm_overlap_validates_offline_and_finalizes_against_launch(
    run_config, monkeypatch, launch_world_size
):
    cfg = run_config
    cfg.train.micro_batch_size = 1
    cfg.model.transformer.context_parallel_size = 2
    cfg.optimizer.use_distributed_optimizer = True
    cfg.comm_overlap = CommOverlapConfig(tp_comm_overlap=False)
    before = copy.deepcopy(cfg.to_dict())
    overlap_before = copy.deepcopy(vars(cfg.comm_overlap))
    monkeypatch.setattr(
        "megatron.training.config.container.safe_get_world_size",
        Mock(side_effect=AssertionError("offline validation must not inspect the launch")),
    )

    cfg.validate()
    assert cfg.to_dict() == before
    assert vars(cfg.comm_overlap) == overlap_before

    monkeypatch.setattr(
        "megatron.training.config.container.safe_get_world_size", lambda: launch_world_size
    )
    if launch_world_size == 1:
        with pytest.raises(ValueError, match="divisible"):
            cfg.finalize()
        assert cfg.to_dict() == before
        assert vars(cfg.comm_overlap) == overlap_before
        assert not cfg._finalized
    else:
        cfg.finalize()
        assert cfg.comm_overlap.data_parallel_size == 2
        assert cfg.optimizer.overlap_param_gather is True
        assert cfg.ddp.overlap_grad_reduce is True
        assert cfg._finalized


@pytest.mark.parametrize("launch_world_size", [1, 2])
def test_comm_overlap_defers_derived_optimizer_checks_until_dp_is_known(
    run_config, monkeypatch, launch_world_size
):
    cfg = run_config
    cfg.train.micro_batch_size = 1
    cfg.optimizer.use_distributed_optimizer = True
    cfg.comm_overlap = CommOverlapConfig(tp_comm_overlap=False, overlap_grad_reduce=False)
    before = copy.deepcopy(cfg.to_dict())
    monkeypatch.setattr(
        "megatron.training.config.container.safe_get_world_size",
        Mock(side_effect=AssertionError("offline validation must not inspect the launch")),
    )
    cfg.validate()
    assert cfg.to_dict() == before

    monkeypatch.setattr(
        "megatron.training.config.container.safe_get_world_size", lambda: launch_world_size
    )
    if launch_world_size == 2:
        with pytest.raises(AssertionError, match="overlap-grad-reduce"):
            cfg.finalize()
        assert not cfg._finalized
    else:
        cfg.finalize()
        assert cfg.optimizer.overlap_param_gather is False
        assert cfg.ddp.overlap_grad_reduce is False
        assert cfg._finalized


def test_comm_overlap_rejects_explicit_bucket_conflict_offline(run_config, monkeypatch):
    cfg = run_config
    cfg.optimizer.use_distributed_optimizer = True
    cfg.ddp.num_buckets = 4
    cfg.comm_overlap = CommOverlapConfig(tp_comm_overlap=False, bucket_size=1024)
    before = copy.deepcopy(cfg.to_dict())
    monkeypatch.setattr(
        "megatron.training.config.container.safe_get_world_size",
        Mock(side_effect=AssertionError("offline validation must not inspect the launch")),
    )
    with pytest.raises(ValueError, match="ddp.num_buckets and comm_overlap.bucket_size"):
        cfg.validate()
    assert cfg.to_dict() == before


@pytest.mark.parametrize("dp_size", [1, 4])
def test_comm_overlap_finalization_applies_layout_defaults(run_config, monkeypatch, dp_size):
    # PP=2, VP=2 exercises model overlap and DP-dependent optimizer alignment.
    monkeypatch.setattr(
        "megatron.training.config.container.safe_get_world_size", lambda: 2 * dp_size
    )
    cfg = run_config
    cfg.train.micro_batch_size = 1
    transformer = cfg.model.transformer
    transformer.num_layers = 4
    transformer.pipeline_model_parallel_size = 2
    transformer.virtual_pipeline_model_parallel_size = 2
    transformer.overlap_p2p_comm = False
    transformer.batch_p2p_comm = True
    cfg.optimizer.use_distributed_optimizer = True
    cfg.comm_overlap = CommOverlapConfig(tp_comm_overlap=False, data_parallel_size=99)

    cfg.finalize()

    assert cfg.comm_overlap.data_parallel_size == dp_size
    assert transformer.overlap_p2p_comm is True
    assert transformer.batch_p2p_comm is False
    assert cfg.ddp.align_param_gather is (dp_size > 1)
    assert cfg.optimizer.overlap_param_gather is (dp_size > 1)
    assert cfg.ddp.overlap_param_gather is (dp_size > 1)
    assert cfg.ddp.overlap_grad_reduce is (dp_size > 1)
    assert cfg.ddp.bucket_size == (128 * 1024 * 1024 if dp_size > 1 else None)
    assert cfg._finalized

    resolved = copy.deepcopy(cfg.to_dict())
    overlap_resolved = copy.deepcopy(vars(cfg.comm_overlap))
    cfg.finalize()
    assert cfg.to_dict() == resolved
    assert vars(cfg.comm_overlap) == overlap_resolved


@pytest.mark.parametrize("operation", ["validate", "finalize"])
@pytest.mark.parametrize("with_mixed_precision", [False, True])
def test_container_applies_precision_before_expert_overlap_checks(
    run_config, monkeypatch, operation, with_mixed_precision
):
    monkeypatch.setattr("megatron.training.config.container.safe_get_world_size", lambda: 2)
    monkeypatch.setattr(
        "megatron.training.config.comm_overlap.is_torch_min_version", lambda _: True
    )
    cfg = run_config
    cfg.train.micro_batch_size = 1
    transformer = cfg.model.transformer
    transformer.expert_model_parallel_size = 2
    transformer.num_moe_experts = 2
    transformer.moe_token_dispatcher_type = "alltoall"
    cfg.comm_overlap = CommOverlapConfig(
        tp_comm_overlap=False, overlap_moe_expert_parallel_comm=True
    )
    if with_mixed_precision:
        cfg.mixed_precision = "bf16_mixed"
    before = copy.deepcopy(cfg.to_dict())
    overlap_before = copy.deepcopy(vars(cfg.comm_overlap))

    if with_mixed_precision:
        getattr(cfg, operation)()
    else:
        with pytest.raises(AssertionError, match="bf16 or fp16"):
            getattr(cfg, operation)()

    if with_mixed_precision and operation == "finalize":
        assert transformer.bf16 is True
        assert transformer.overlap_moe_expert_parallel_comm is True
        assert cfg.optimizer.bf16 is True
        assert cfg._finalized
    else:
        assert cfg.to_dict() == before
        assert vars(cfg.comm_overlap) == overlap_before
        assert not cfg._finalized


@pytest.mark.parametrize("packed", [False, True])
def test_dataset_content_limit_and_execution_bound_are_distinct(run_config, packed):
    cfg = run_config
    cfg.train.micro_batch_size = 1
    cfg.model.seq_length = 64
    cfg.model.transformer.max_seq_length_per_sample = 32 if packed else None
    cfg.data = DataConfig(
        dataset=(SFTDatasetConfig if packed else GPTDatasetConfig)(
            random_seed=1234,
            sequence_length=8,
            reset_position_ids=False,
            reset_attention_mask=False,
            eod_mask_loss=False,
        ),
        dataset_type=MockSFTDataset if packed else MockGPTDataset,
    )
    before = copy.deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before
    if packed:
        assert cfg.data.dataset.packed_sequence_length is None
    else:
        assert not hasattr(cfg.data.dataset, "packed_sequence_length")
    cfg.finalize()
    assert cfg.data.dataset.sequence_length == 8
    assert cfg.model.transformer.max_seq_length_per_sample == (32 if packed else 8)
    saved = cfg.to_dict()
    restored = type(cfg).from_dict(saved)
    restored.finalize()
    assert type(restored.data.dataset) is (SFTDatasetConfig if packed else GPTDatasetConfig)
    assert restored.model.transformer.max_seq_length_per_sample == (32 if packed else 8)
    assert restored.to_dict() == saved


@pytest.mark.parametrize("position_embedding_type", ["learned_absolute", "rope", "relative"])
def test_t5_input_widths_do_not_follow_position_capacity(position_embedding_type):
    model = T5ModelConfig(
        transformer=TransformerConfig(
            num_layers=2, hidden_size=32, num_attention_heads=4, max_seq_length_per_sample=32
        ),
        seq_length=128,
        encoder_num_layers=2,
        encoder_seq_length=16,
        decoder_seq_length=32,
        position_embedding_type=position_embedding_type,
    )
    model.validate()
    model.finalize()
    assert model.encoder_seq_length == 16
    assert model.transformer.max_seq_length_per_sample == 32
    model.seq_length = 16
    if position_embedding_type == "learned_absolute":
        with pytest.raises(ValueError, match="position capacity.*decoder_seq_length"):
            model.validate()
        model.encoder_seq_length = None
        with pytest.raises(ValueError, match="position capacity.*encoder_seq_length"):
            model.validate()
        model.encoder_seq_length = 16
    else:
        model.validate()
    model.seq_length = 128
    model.transformer.max_seq_length_per_sample = 16
    with pytest.raises(ValueError, match="decoder_seq_length"):
        model.validate()


def test_bert_callback_validates_learned_position_capacity(run_config):
    run_config.model = BertModelConfig(transformer=run_config.model.transformer, seq_length=32)
    run_config.model.transformer.max_seq_length_per_sample = 64
    assert run_config.data.dataset is None
    with pytest.raises(ValueError, match="BERT position capacity"):
        run_config.validate()
    run_config.model.seq_length = 128
    before = copy.deepcopy(run_config.to_dict())
    run_config.validate()
    assert run_config.to_dict() == before


def test_llava_requires_the_language_execution_width():
    """The resolved text + image + padding width is an input; the container never derives it
    from the text-only dataset length."""
    transformer = TransformerConfig(num_layers=2, hidden_size=32, num_attention_heads=4)
    model = LLaVAModelConfig(transformer=transformer, seq_length=32)
    with pytest.raises(ValueError, match="requires transformer.max_seq_length_per_sample"):
        model.validate()
    transformer.max_seq_length_per_sample = 64
    with pytest.raises(ValueError, match="LLaVA position capacity"):
        model.validate()
    model.position_embedding_type = "rope"
    model.validate()


@pytest.mark.parametrize(
    "cp,global_layout,linear_layout,rejected",
    [
        (1, "contiguous", "auto", False),
        (2, "zigzag", "auto", False),
        (2, "contiguous", "auto", True),
        (2, "auto", "contiguous", True),
    ],
)
def test_llava_config_keeps_its_legacy_cp_boundary(cp, global_layout, linear_layout, rejected):
    transformer = TransformerConfig(
        num_layers=2,
        hidden_size=32,
        num_attention_heads=4,
        context_parallel_size=cp,
        global_cp_layout=global_layout,
        linear_attention_cp_layout=linear_layout,
        max_seq_length_per_sample=32,
    )
    model = LLaVAModelConfig(transformer=transformer, seq_length=32)
    if rejected:
        with pytest.raises(
            ValueError, match="LLaVA context parallelism.*global_cp_layout='zigzag'"
        ):
            model.validate()
    else:
        model.validate()


@pytest.mark.parametrize(
    "bound,capacity,error", [(33, 64, "alignment"), (64, 32, "position capacity"), (32, 64, None)]
)
def test_sft_pack_validates_physical_shape(run_config, bound, capacity, error):
    cfg = run_config
    cfg.model.seq_length = capacity
    cfg.model.position_embedding_type = "learned_absolute"
    cfg.model.transformer.max_seq_length_per_sample = bound
    cfg.model.transformer.context_parallel_size = 2
    cfg.data = DataConfig(
        dataset=SFTDatasetConfig(
            random_seed=1234,
            sequence_length=9,
            reset_position_ids=False,
            reset_attention_mask=False,
            eod_mask_loss=False,
        ),
        dataset_type=MockSFTDataset,
    )
    if error is None:
        # Conversation truncation need not align; the emitted pack must.
        cfg.validate()
    else:
        with pytest.raises(ValueError, match=error):
            cfg.validate()


def test_legacy_sft_config_requires_matching_execution_width(run_config):
    cfg = run_config
    cfg.model.transformer.max_seq_length_per_sample = 32
    cfg.data = DataConfig(
        dataset=GPTDatasetConfig(
            random_seed=1234,
            sequence_length=16,
            reset_position_ids=False,
            reset_attention_mask=False,
            eod_mask_loss=False,
        ),
        dataset_type=MockSFTDataset,
    )
    with pytest.raises(ValueError, match="Use SFTDatasetConfig"):
        cfg.validate()
    cfg.model.transformer.max_seq_length_per_sample = 16
    cfg.validate()


@pytest.mark.parametrize("inference", [False, True])
@pytest.mark.parametrize(
    "transformer_impl,cuda_graph_impl",
    [
        ("transformer_engine", "transformer_engine"),
        ("transformer_engine", "local"),
        ("local", "local"),
    ],
)
def test_validation_is_read_only_and_finalization_runs_once(
    monkeypatch, run_config, inference, transformer_impl, cuda_graph_impl
):
    transformer = TransformerConfig(
        num_layers=2, hidden_size=32, num_attention_heads=4, transformer_impl=transformer_impl
    )
    # Native configs can enable graphs after construction, before runtime setup.
    transformer.cuda_graph_impl = cuda_graph_impl
    model = GPTModelConfig(transformer=transformer, vocab_size=128, seq_length=16)
    cfg = (
        InferenceConfigContainer(
            model=model, checkpoint=CheckpointConfig(), inference=InferenceSetupConfig()
        )
        if inference
        else run_config
    )
    cfg.model = model
    rl_run = None
    if not inference:
        cfg.train.micro_batch_size = 1
        cfg.train.global_batch_size = 8
        # The root container checks the RL section and applies its DDP layout. The
        # deployment shares the training model and the run's RNG section, as the entry point's.
        rl_run = RootConfigContainer(
            training=cfg,
            inference=InferenceConfigContainer(
                model=cfg.model,
                checkpoint=CheckpointConfig(),
                inference=InferenceSetupConfig(),
                rng=cfg.rng,
            ),
            algorithm=AlgorithmConfigContainer(
                rl=RLConfig(perform_rl_step=True, rl_offload_optimizer_during_inference=True)
            ),
        )
    before = copy.deepcopy(cfg.to_dict())
    for _ in range(2):
        cfg.validate()
        if rl_run is not None:
            rl_run.validate()
        assert cfg.to_dict() == before
        assert not cfg._finalized

    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", None)
    rng_finalize = Mock(wraps=cfg.rng.finalize_model_config)
    monkeypatch.setattr(cfg.rng, "finalize_model_config", rng_finalize)
    model_finalize = Mock(wraps=model.finalize)
    monkeypatch.setattr(model, "finalize", model_finalize)
    if rl_run is not None:
        rl_run.finalize()
        assert cfg.ddp.grad_buffer_offload
    cfg.finalize()
    assert cfg._finalized
    assert cfg.rng.te_rng_tracker is (transformer_impl == "transformer_engine")
    assert transformer.use_te_rng_tracker is cfg.rng.te_rng_tracker
    after = copy.deepcopy(cfg.to_dict())
    cfg.validate()
    cfg.finalize()
    assert cfg.to_dict() == after
    # The deployment's finalize runs the RNG finalizer on the shared model first; the pretrain
    # container's finalize runs it again with the same result.
    assert rng_finalize.call_args_list == [call(model)] * (1 if rl_run is None else 2)
    assert model_finalize.call_args_list == [call()] * (1 if rl_run is None else 2)
    assert "_finalized" not in after
    assert copy.deepcopy(cfg)._finalized


@pytest.mark.parametrize(
    "eval_interval,eval_iters,rl_training_cuda_graphs,expected",
    [
        (10, 100, False, True),
        (10, 0, False, False),
        (None, 100, False, False),
        (None, 0, True, True),
    ],
    ids=["periodic-validation", "no-eval-iters", "final-validation-only", "rl-training-graphs"],
)
def test_finalization_captures_eval_cuda_graphs_only_when_replayed(
    monkeypatch, run_config, eval_interval, eval_iters, rl_training_cuda_graphs, expected
):
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", None)
    run_config.model.transformer.cuda_graph_impl = "local"
    run_config.train.micro_batch_size = 1
    run_config.train.global_batch_size = 8
    run_config.validation.eval_interval = eval_interval
    run_config.validation.eval_iters = eval_iters
    run = run_config
    if rl_training_cuda_graphs:
        run = RootConfigContainer(
            training=run_config,
            inference=InferenceConfigContainer(
                model=run_config.model,
                checkpoint=CheckpointConfig(),
                inference=InferenceSetupConfig(),
                rng=run_config.rng,
            ),
            algorithm=AlgorithmConfigContainer(
                rl=RLConfig(perform_rl_step=True, rl_training_cuda_graphs=True)
            ),
        )

    run.finalize()

    assert run_config.model.transformer.cuda_graph_capture_eval is expected


@pytest.mark.parametrize(
    "model,message",
    [
        (None, "Training requires a model config"),
        (ModelConfig(), "Training requires model.transformer"),
        (BertModelConfig(transformer=None, seq_length=16), "Training requires model.transformer"),
    ],
)
def test_training_requires_model_transformer(monkeypatch, run_config, model, message):
    run_config.model = model
    derive = Mock(side_effect=AssertionError("Invalid configs must not begin derivation"))
    monkeypatch.setattr(run_config, "_finalize", derive)
    for check in (run_config.validate, run_config.validate, run_config.finalize):
        with pytest.raises(ValueError, match=message):
            check()
        assert run_config.model is model
        assert not run_config._finalized
    derive.assert_not_called()


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("tensor_model_parallel_size", 0, "Parallel sizes must be positive"),
        ("pipeline_model_parallel_size", 0, "Parallel sizes must be positive"),
        ("context_parallel_size", 0, "Parallel sizes must be positive"),
        ("gtp_weight_remat_size", 0, "Parallel sizes must be positive"),
        ("tensor_parallel_num_sequence_shards", 0, "must be positive"),
    ],
)
def test_validate_topology_without_launch_state(monkeypatch, run_config, field, value, error):
    monkeypatch.setattr(
        "megatron.training.config.container.safe_get_world_size",
        Mock(side_effect=AssertionError("validate must not inspect the launch")),
    )
    # This recipe needs more ranks than the current test process group.
    run_config.model.transformer.pipeline_model_parallel_size = 8
    before = copy.deepcopy(run_config.to_dict())
    run_config.validate()
    run_config.validate()
    assert run_config.to_dict() == before
    monkeypatch.setattr(run_config.model.transformer, field, value)
    invalid = copy.deepcopy(run_config.to_dict())
    with pytest.raises(ValueError, match=error):
        run_config.validate()
    assert run_config.to_dict() == invalid


def test_optimizer_precision_override_is_reported(run_config, caplog):
    run_config.train.micro_batch_size = 1
    run_config.model.transformer.bf16 = True
    with caplog.at_level("WARNING", logger="megatron.training.config.container"):
        run_config.finalize()
    assert run_config.optimizer.bf16
    assert "bf16" in caplog.text and "Overriding optimizer precision" in caplog.text
    caplog.clear()
    run_config.finalize()
    assert not caplog.records


@pytest.mark.parametrize("old_recipe", [None, "tensorwise"])
def test_optimizer_recipe_warning_only_for_conflicts(run_config, caplog, old_recipe):
    run_config.train.micro_batch_size = 1
    run_config.model.transformer.fp8 = "hybrid"
    run_config.optimizer.fp8_recipe = old_recipe
    with caplog.at_level("WARNING", logger="megatron.training.config.container"):
        run_config.finalize()
    assert run_config.optimizer.fp8_recipe == run_config.model.transformer.fp8_recipe == "delayed"
    assert ("fp8_recipe" in caplog.text) == (old_recipe is not None)


@pytest.mark.parametrize(
    "model_recipe,optimizer_recipe", [("delayed", None), ("tensorwise", "delayed")]
)
def test_optimizer_validation_uses_model_precision(run_config, model_recipe, optimizer_recipe):
    run_config.train.micro_batch_size = 1
    run_config.model.transformer.fp8 = "hybrid"
    run_config.model.transformer.fp8_recipe = model_recipe
    run_config.optimizer.fp8_recipe = optimizer_recipe
    run_config.optimizer.optimizer_cpu_offload = True
    run_config.optimizer.use_precision_aware_optimizer = True
    run_config.ddp.fp8_param_gather = True
    before = copy.deepcopy(run_config.to_dict())

    for _ in range(2):
        if model_recipe == "delayed":
            run_config.validate()
        else:
            with pytest.raises(AssertionError, match="delayed"):
                run_config.validate()
        assert run_config.to_dict() == before
        assert not run_config._finalized

    if model_recipe == "delayed":
        run_config.finalize()
        assert run_config.optimizer.fp8_recipe == model_recipe
    else:
        with pytest.raises(AssertionError, match="delayed"):
            run_config.finalize()
        assert run_config.to_dict() == before


@pytest.mark.parametrize("invalid_policy", ["ddp_offload", "model_pipeline"])
def test_invalid_configuration_is_not_partially_finalized(monkeypatch, run_config, invalid_policy):
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", None)
    transformer = TransformerConfig(num_layers=2, hidden_size=32, num_attention_heads=4)
    transformer.cuda_graph_impl = "transformer_engine"
    run_config.model = GPTModelConfig(transformer=transformer, vocab_size=128, seq_length=16)
    run_config.train.micro_batch_size = 1
    run_config.train.global_batch_size = 8
    rl_run = RootConfigContainer(
        training=run_config,
        inference=InferenceConfigContainer(
            model=None, checkpoint=CheckpointConfig(), inference=InferenceSetupConfig()
        ),
        algorithm=AlgorithmConfigContainer(
            rl=RLConfig(perform_rl_step=True, rl_offload_optimizer_during_inference=True)
        ),
    )
    if invalid_policy == "ddp_offload":
        transformer.fp8 = "hybrid"
        run_config.ddp.fp8_param_gather = True
        # Validate optimizer policy before the DDP mirrors are finalized.
        run_config.ddp.reuse_grad_buf_for_mxfp8_param_ag = False
        run_config.optimizer.reuse_grad_buf_for_mxfp8_param_ag = True
        error, message = ValueError, "parameters share the gradient-buffer storage"
    else:
        # Native recipes can edit model layout before startup; validate it before RNG derivation.
        transformer.num_layers = 4
        transformer.pipeline_model_parallel_size = 2
        transformer.virtual_pipeline_model_parallel_size = 3
        monkeypatch.setattr("megatron.training.config.container.safe_get_world_size", lambda: 2)
        error, message = AssertionError, "Make sure the number of model chunks"
    before = copy.deepcopy(run_config.to_dict())
    if invalid_policy == "ddp_offload":
        # The RL rule lives on the root container, not on the pretrain container.
        checks = [lambda: rl_run.validate(), lambda: rl_run.validate(), lambda: rl_run.finalize()]
    else:
        checks = [run_config.validate, run_config.validate, run_config.finalize]
    for check in checks:
        with pytest.raises(error, match=message):
            check()
        assert run_config.to_dict() == before
        assert not run_config._finalized
        assert not run_config.rng.te_rng_tracker

    if invalid_policy == "model_pipeline":
        with pytest.raises(error, match=message):
            run_config.model.finalize()
        assert run_config.to_dict() == before

    # A rejected configuration remains editable and can be finalized after correction.
    if invalid_policy == "ddp_offload":
        run_config.ddp.reuse_grad_buf_for_mxfp8_param_ag = False
        run_config.optimizer.reuse_grad_buf_for_mxfp8_param_ag = False
    else:
        transformer.virtual_pipeline_model_parallel_size = 2
    rl_run.finalize()
    assert run_config._finalized
    assert run_config.ddp.grad_buffer_offload
    assert run_config.rng.te_rng_tracker


@pytest.mark.parametrize(
    "optimizer, use_distributed_optimizer, use_layer_wise_distributed_optimizer",
    [
        ("adam", True, False),
        ("sgd", True, False),
        ("muon", True, False),
        ("dist_muon", False, False),
        ("muon", False, True),
    ],
)
def test_finalization_preserves_distributed_optimizer_intent(
    monkeypatch,
    run_config,
    optimizer,
    use_distributed_optimizer,
    use_layer_wise_distributed_optimizer,
):
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", SimpleNamespace(batch_parallel_size=1))
    run_config.train.micro_batch_size = 1
    run_config.optimizer.optimizer = optimizer
    run_config.optimizer.use_distributed_optimizer = use_distributed_optimizer
    run_config.optimizer.use_layer_wise_distributed_optimizer = use_layer_wise_distributed_optimizer
    run_config.ddp.use_distributed_optimizer = use_distributed_optimizer

    run_config.finalize()

    layer_wise = optimizer in ("muon", "dist_muon")
    assert run_config.optimizer.use_layer_wise_distributed_optimizer is layer_wise
    assert run_config.optimizer.use_distributed_optimizer is use_distributed_optimizer
    # Both LayerWise layouts retain DistOpt buffers for their scalar sibling.
    assert run_config.ddp.use_distributed_optimizer is (use_distributed_optimizer or layer_wise)


@pytest.mark.parametrize(
    "version, disable_symmetric_registration, model_overrides",
    [(1, False, True), (1, True, True), (2, False, True), (2, False, False)],
)
def test_megatron_fsdp_finalization(
    monkeypatch, run_config, caplog, version, disable_symmetric_registration, model_overrides
):
    monkeypatch.delenv("CUDA_DEVICE_MAX_CONNECTIONS", raising=False)
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", SimpleNamespace(batch_parallel_size=1))
    transformer = TransformerConfig(num_layers=2, hidden_size=32, num_attention_heads=4)
    transformer.gradient_accumulation_fusion = model_overrides
    transformer.deallocate_pipeline_outputs = model_overrides
    run_config.model = GPTModelConfig(transformer=transformer, vocab_size=128, seq_length=16)
    run_config.train.micro_batch_size = 1
    run_config.checkpoint.ckpt_format = "fsdp_dtensor"
    ddp = run_config.ddp
    ddp.use_megatron_fsdp = True
    ddp.megatron_fsdp_version = version
    ddp.nccl_ub = True
    ddp.disable_symmetric_registration = disable_symmetric_registration
    ddp.average_in_collective = True
    ddp.overlap_grad_reduce = True
    run_config.optimizer.use_distributed_optimizer = True
    run_config.optimizer.overlap_param_gather = True

    for _ in range(2):
        before = copy.deepcopy(run_config.to_dict())
        run_config.validate()
        assert run_config.to_dict() == before
        run_config.finalize()
        assert not ddp.use_custom_fsdp
        assert ddp.fsdp_manual_registration is (version == 1)
        assert ddp.fsdp_double_buffer is (version == 1)
        assert ddp.average_in_collective is (version != 1 or disable_symmetric_registration)
        assert ddp.use_distributed_optimizer is (version == 1)
        assert run_config.optimizer.use_distributed_optimizer is (version == 1)
        assert ddp.overlap_grad_reduce is (version == 1)
        assert ddp.overlap_param_gather is (version == 1)
        assert run_config.optimizer.overlap_param_gather is (version == 1)
        if version == 2:
            assert not transformer.gradient_accumulation_fusion
            assert not transformer.deallocate_pipeline_outputs
            assert not ddp.fsdp_all_gather_in_start_param_sync
    for field in ("gradient_accumulation_fusion", "deallocate_pipeline_outputs"):
        warnings = [
            message
            for message in caplog.messages
            if f"Disabling model.transformer.{field}" in message
        ]
        assert len(warnings) == int(version == 2 and model_overrides)


@pytest.mark.parametrize("expert_override", [None, "no_shard"])
def test_ddp_finalization_respects_recipe_edits(run_config, expert_override):
    ddp = run_config.ddp
    ddp.expert_data_parallel_sharding_strategy = expert_override
    ddp.data_parallel_sharding_strategy = "optim_grads_params"
    ddp.outer_dp_sharding_strategy = "optim"
    ddp.megatron_fsdp_max_pool_double_buffer = True
    before = copy.deepcopy(run_config.to_dict())
    ddp.validate()
    assert run_config.to_dict() == before
    ddp.finalize()
    assert ddp.expert_data_parallel_sharding_strategy == (expert_override or "optim_grads_params")
    assert ddp.expert_outer_dp_sharding_strategy == "optim"
    assert ddp.fsdp_double_buffer
    resolved = copy.deepcopy(run_config.to_dict())
    ddp.finalize()
    assert run_config.to_dict() == resolved


@pytest.mark.parametrize("storage", ["dict", "yaml"])
@pytest.mark.parametrize(
    "model_cls",
    [
        GPTModelConfig,
        HybridModelConfig,
        BertModelConfig,
        T5ModelConfig,
        LLaVAModelConfig,
        MimoBuildConfig,
    ],
)
def test_serialization_starts_a_new_lifecycle(
    monkeypatch, run_config, model_cls, storage, tmp_path
):
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", None)
    kwargs = {"encoder_num_layers": 2} if model_cls is T5ModelConfig else {}
    run_config.model = model_cls(
        transformer=run_config.model.transformer, seq_length=16, vocab_size=128, **kwargs
    )
    if isinstance(run_config.model, ModelConfig):
        # Preserve builder metadata without treating it as a constructor keyword.
        run_config.model.builder = "megatron.training.models.gpt.GPTModelBuilder"
    if model_cls is LLaVAModelConfig:
        # The application resolves the language execution width before building the container.
        run_config.model.transformer.max_seq_length_per_sample = 16
    run_config.train.micro_batch_size = 1
    run_config.finalize()
    # Training attaches live objects to the transformer; checkpoint metadata must omit them.
    transformer = run_config.model.transformer
    transformer.timers = object()
    transformer.grad_scale_func = lambda value: value
    transformer.no_sync_func = [lambda: None]
    transformer.experimental_attention_variant_loss_scale_func = lambda value: value
    serialized = run_config.to_dict()
    assert "_finalized" not in serialized
    for name in (
        "timers",
        "grad_scale_func",
        "no_sync_func",
        "experimental_attention_variant_loss_scale_func",
    ):
        assert name not in serialized["model"]["transformer"]
    if storage == "yaml":
        path = tmp_path / "run_config.yaml"
        run_config.to_yaml(path)
        restored = type(run_config).from_yaml(path)
    else:
        restored = type(run_config).from_dict(serialized)
    assert type(restored.model) is model_cls
    assert restored.model.transformer.timers is None
    assert restored.model.transformer.grad_scale_func is None
    assert restored.model.transformer.no_sync_func is None
    assert not restored._finalized
    assert restored.to_dict() == serialized
    restored.finalize()
    assert restored._finalized
    assert restored.to_dict() == serialized


@pytest.mark.parametrize(
    "section,field,invalid,valid",
    [
        ("rerun_state_machine", "rerun_mode", "report_stats", "report_determinism_stats"),
        ("rerun_state_machine", "error_injection_type", "unknown", "persistent_error"),
    ],
)
def test_resiliency_validation_observes_recipe_edits(run_config, section, field, invalid, valid):
    config = getattr(run_config, section)
    setattr(config, field, invalid)
    before = copy.deepcopy(run_config.to_dict())
    for _ in range(2):
        with pytest.raises(ValueError):
            run_config.validate()
        assert run_config.to_dict() == before
        assert not run_config._finalized
    setattr(config, field, valid)
    before = copy.deepcopy(run_config.to_dict())
    run_config.validate()
    run_config.validate()
    assert run_config.to_dict() == before


@pytest.mark.parametrize("native_model", [False, True])
@pytest.mark.parametrize(
    "fp16,loss_scale,fake",
    [(False, None, False), (True, None, False), (True, 128, False), (False, None, True)],
)
@pytest.mark.parametrize("loss_check,grad_check", [(True, False), (False, True), (True, True)])
def test_rerun_nan_normalization_is_central(
    monkeypatch, run_config, native_model, fp16, loss_scale, fake, loss_check, grad_check
):
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", SimpleNamespace(batch_parallel_size=1))
    run_config.train.micro_batch_size = 1
    run_config.optimizer.fp16 = fp16
    run_config.optimizer.loss_scale = loss_scale
    run_config.dist.fake_process_group = fake
    if native_model:
        transformer = TransformerConfig(num_layers=2, hidden_size=32, num_attention_heads=4)
        transformer.fp16 = fp16
        run_config.model = GPTModelConfig(transformer=transformer, vocab_size=128, seq_length=16)
    run_config.rerun_state_machine.check_for_nan_in_loss = loss_check
    run_config.ddp.check_for_nan_in_grad = grad_check
    # Model precision is authoritative, including the fixture's FP32 model when
    # only optimizer.fp16 was changed. Finalization must not use that stale optimizer value.
    model_fp16 = run_config.model.transformer.fp16
    before = copy.deepcopy(run_config.to_dict())
    run_config.validate()
    assert run_config.to_dict() == before
    run_config.finalize()
    assert run_config.optimizer.fp16 == model_fp16
    disabled = fake or (model_fp16 and loss_scale is None)
    assert run_config.rerun_state_machine.check_for_nan_in_loss == (loss_check and not disabled)
    assert run_config.ddp.check_for_nan_in_grad == (grad_check and not disabled)


def test_tracker_iterations_are_merged_once_without_mutating_cli(monkeypatch, run_config, tmp_path):
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", SimpleNamespace(batch_parallel_size=1))
    tracker = tmp_path / "rejected.txt"
    tracker.write_text(
        "".join(
            f"ts=now node=test device=0 jobID={job} rank=0 iteration={iteration} "
            "status=RERUN_DISABLED result=nan message='loss'\n"
            for iteration in (3, 5)
            for job in (1, 2)
        )
    )
    run_config.train.micro_batch_size = 1
    cli_skips = [1, 3]
    run_config.train.iterations_to_skip = cli_skips
    run_config.rerun_state_machine.result_rejected_tracker_filename = str(tracker)
    read_tracker = Mock(wraps=RerunStateMachine.get_skipped_iterations_from_tracker_file)
    monkeypatch.setattr(RerunStateMachine, "get_skipped_iterations_from_tracker_file", read_tracker)
    run_config.validate()
    run_config.validate()
    read_tracker.assert_not_called()
    run_config.finalize()
    run_config.finalize()
    read_tracker.assert_called_once_with(str(tracker))
    assert run_config.train.iterations_to_skip == [1, 3, 5]
    assert cli_skips == [1, 3]
    restored = type(run_config).from_dict(run_config.to_dict())
    restored.finalize()
    assert restored.train.iterations_to_skip == [1, 3, 5]


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize(
    "policy,expected", [("automatic", 40000000), ("count", 4096), ("size", 1024)]
)
def test_ddp_bucket_resolution_is_idempotent_and_round_trips(
    run_config, tmp_path, overlap, policy, expected
):
    from megatron.core.distributed import DistributedDataParallelConfig

    with pytest.raises(AssertionError, match="Cannot specify both"):
        DistributedDataParallelConfig(num_buckets=2, bucket_size=1024).validate()
    run_config.ddp = DistributedDataParallelConfig(
        overlap_grad_reduce=overlap,
        num_buckets=2 if policy == "count" else None,
        bucket_size=1024 if policy == "size" else None,
    )
    ddp = run_config.ddp
    for _ in range(2):
        ddp.resolve_bucket_size(num_parameters=8192, data_parallel_size=2)
        ddp.validate()
        assert ddp._bucket_size_resolved
        assert ddp.bucket_size == (expected if overlap else None)
    path = str(tmp_path / "run_config.yaml")
    run_config.to_yaml(path)
    restored = type(run_config).from_yaml(path)
    assert restored.ddp._bucket_size_resolved
    restored.ddp.validate()
    restored.ddp.resolve_bucket_size(num_parameters=8192, data_parallel_size=2)
    assert restored.to_dict()["ddp"] == run_config.to_dict()["ddp"]
    if policy == "count":
        # A restored count remains authoritative when rebuilding wrappers for a new run.
        restored.ddp.num_buckets = 4
        restored.ddp.resolve_bucket_size(num_parameters=8192, data_parallel_size=2)
        assert restored.ddp.bucket_size == (2048 if overlap else None)


@pytest.mark.parametrize("overlap_grad_reduce", [False, True])
@pytest.mark.parametrize("overlap_optimizer_step", [False, True])
def test_frozen_training_config_disables_optimizer_gather_without_cli_args(
    monkeypatch, run_config, caplog, overlap_grad_reduce, overlap_optimizer_step
):
    run_config.train.micro_batch_size = 1
    run_config.train.global_batch_size = 8
    run_config.train.freeze_all_layers = True
    run_config.optimizer.use_distributed_optimizer = True
    run_config.optimizer.overlap_param_gather = True
    run_config.optimizer.overlap_param_gather_with_optimizer_step = overlap_optimizer_step
    run_config.ddp.use_distributed_optimizer = True
    run_config.ddp.overlap_param_gather = True
    run_config.ddp.overlap_grad_reduce = overlap_grad_reduce
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", None)

    before = copy.deepcopy(run_config.to_dict())
    for _ in range(2):
        run_config.validate()
        assert run_config.to_dict() == before
        assert not run_config._finalized

    with caplog.at_level("WARNING", logger="megatron.training.config.container"):
        run_config.finalize()

    assert "freeze_all_layers" in caplog.text
    assert "use_distributed_optimizer" in caplog.text and "overlap_param_gather" in caplog.text
    assert not run_config.optimizer.use_distributed_optimizer
    assert not run_config.optimizer.overlap_param_gather
    assert not run_config.optimizer.overlap_param_gather_with_optimizer_step
    assert not run_config.ddp.use_distributed_optimizer
    assert not run_config.ddp.overlap_param_gather
    if overlap_optimizer_step:
        assert "overlap_param_gather_with_optimizer_step" in caplog.text


def test_frozen_validation_ignores_optimizer_local_overlap_prerequisites(run_config):
    run_config.train.freeze_all_layers = True
    # Neither prerequisite of this flag is enabled; freezing makes all three irrelevant.
    run_config.optimizer.overlap_param_gather_with_optimizer_step = True
    before = copy.deepcopy(run_config.to_dict())
    run_config.validate()
    assert run_config.to_dict() == before


@pytest.mark.parametrize("checkpoint_case", ["legacy_without_gloo", "parameter_only_save"])
def test_frozen_checkpoint_validation_uses_the_effective_optimizer(run_config, checkpoint_case):
    run_config.train.freeze_all_layers = True
    run_config.optimizer.use_distributed_optimizer = True
    run_config.optimizer.overlap_param_gather = True
    if checkpoint_case == "legacy_without_gloo":
        run_config.checkpoint.ckpt_format = "torch"
        run_config.dist.use_gloo_process_groups = False
    else:
        run_config.checkpoint.save = "/save"
        run_config.checkpoint.save_params_interval = 2
    before = copy.deepcopy(run_config.to_dict())
    run_config.validate()
    assert run_config.to_dict() == before


@pytest.mark.parametrize("optimizer", ["muon", "dist_muon"])
def test_frozen_validation_preserves_layer_wise_optimizer_selection(run_config, optimizer):
    run_config.train.micro_batch_size = 1
    run_config.train.freeze_all_layers = True
    run_config.optimizer.optimizer = optimizer
    run_config.optimizer.use_distributed_optimizer = True
    run_config.optimizer.muon_tp_mode = "layer_sharded"
    run_config.optimizer.muon_split_qkv = False
    before = copy.deepcopy(run_config.to_dict())
    run_config.validate()
    assert run_config.to_dict() == before
    run_config.finalize()
    assert run_config.optimizer.optimizer == "muon"
    assert run_config.optimizer.use_layer_wise_distributed_optimizer
    assert not run_config.optimizer.use_distributed_optimizer


@pytest.mark.parametrize(
    "overlap_grad_reduce,overlap_optimizer_step,checkpoint_format,error",
    [
        (False, False, "torch_dist", "overlap-grad-reduce"),
        (True, True, "torch_dist", "distributed checkpointing"),
        (True, True, "torch", "interleaved pipeline parallelism"),
        (True, False, "torch_dist", None),
        (True, True, "torch", None),
    ],
)
def test_unfrozen_training_retains_optimizer_overlap_validation(
    run_config, overlap_grad_reduce, overlap_optimizer_step, checkpoint_format, error
):
    run_config.train.micro_batch_size = 1
    run_config.optimizer.use_distributed_optimizer = True
    run_config.optimizer.overlap_param_gather = True
    run_config.optimizer.overlap_param_gather_with_optimizer_step = overlap_optimizer_step
    run_config.ddp.overlap_grad_reduce = overlap_grad_reduce
    run_config.checkpoint.ckpt_format = checkpoint_format
    if overlap_optimizer_step and error is None:
        transformer = run_config.model.transformer
        transformer.num_layers = 4
        transformer.pipeline_model_parallel_size = 2
        transformer.virtual_pipeline_model_parallel_size = 2
    before = copy.deepcopy(run_config.to_dict())
    if error is None:
        run_config.validate()
    else:
        with pytest.raises(AssertionError, match=error):
            run_config.validate()
    assert run_config.to_dict() == before


@pytest.mark.parametrize("with_convenience_config", [False, True])
@pytest.mark.parametrize(
    "fp8, fp4, expected_recipe",
    [(None, None, None), ("e4m3", None, "tensorwise"), (None, "e2m1", "tensorwise")],
    ids=["bf16", "fp8", "nvfp4"],
)
def test_container_preserves_effective_optimizer_recipe(
    run_config, monkeypatch, with_convenience_config, fp8, fp4, expected_recipe
):
    cfg = run_config
    cfg.train.micro_batch_size = 1
    cfg.optimizer.fp8_recipe = "delayed"
    monkeypatch.setattr(
        "megatron.training.config.mixed_precision.is_te_min_version", lambda version: True
    )
    if with_convenience_config:
        cfg.mixed_precision = bf16_mixed()
        cfg.mixed_precision.fp8 = fp8
        cfg.mixed_precision.fp4 = fp4
    else:
        cfg.model.transformer.bf16 = True
        cfg.model.transformer.params_dtype = torch.bfloat16
        cfg.model.transformer.fp8 = fp8
        cfg.model.transformer.fp4 = fp4
        cfg.model.transformer.fp8_recipe = "tensorwise"
    before = copy.deepcopy(cfg.to_dict())

    cfg.validate()
    assert cfg.to_dict() == before
    cfg.finalize()

    assert cfg.optimizer.fp8_recipe == expected_recipe
    if with_convenience_config:
        assert cfg.model.transformer.fp8_recipe == expected_recipe
        assert cfg.mixed_precision.fp8_recipe == "tensorwise"
    else:
        assert cfg.model.transformer.fp8_recipe == "tensorwise"
    cfg.finalize()
    assert cfg.optimizer.fp8_recipe == expected_recipe
