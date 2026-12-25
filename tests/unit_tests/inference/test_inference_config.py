# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import dataclasses
import sys
import types
from argparse import ArgumentParser
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from megatron.core.activations import squared_relu
from megatron.core.inference.config import (
    AsyncScheduleMode,
    ImageProcessingConfig,
    InferenceConfig,
    KVCacheManagementMode,
    MambaInferenceStateConfig,
    MediaCacheCoordinatorPolicy,
    MediaPromptSpec,
    MultimodalPromptConfig,
    VideoProcessingConfig,
    check_ssm_chunking,
)
from megatron.core.inference.moe import InferenceGroupedGemmBackend
from megatron.core.inference.quantization.utils import resolve_mxfp8_backend
from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.gated_delta_product import GatedDeltaProductMixer
from megatron.core.ssm.mamba_mixer import MambaMixer
from megatron.core.ssm.ops.gdp.common import CHUNK_SIZE as GDP_CHUNK_SIZE
from megatron.core.transformer.enums import InferenceCudaGraphScope
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.arguments import _add_inference_args
from megatron.training.config.inference_config import InferenceSetupConfig


class TestInferenceConfig:
    @pytest.mark.parametrize("backend", list(InferenceGroupedGemmBackend))
    def test_grouped_gemm_backend_parses_config_value(self, backend):
        assert InferenceGroupedGemmBackend.from_config(backend.value) is backend
        assert InferenceGroupedGemmBackend.from_config(backend) is backend

    def test_grouped_gemm_backend_reports_supported_config_values(self):
        with pytest.raises(
            ValueError,
            match="inference_grouped_gemm_backend must be one of.*'flashinfer'.*'torch'.*'vllm'",
        ):
            InferenceGroupedGemmBackend.from_config("unknown")

    @pytest.mark.parametrize(
        ("grouped_gemm_backend", "expected_backend"),
        [
            ("torch", "triton"),
            (InferenceGroupedGemmBackend.TORCH, "triton"),
            ("flashinfer", "triton"),
            (InferenceGroupedGemmBackend.FLASHINFER, "triton"),
            ("vllm", "triton"),
            (InferenceGroupedGemmBackend.VLLM, "triton"),
        ],
    )
    def test_resolve_mxfp8_backend(self, grouped_gemm_backend, expected_backend):
        assert resolve_mxfp8_backend(grouped_gemm_backend) == expected_backend

    def test_resolve_mxfp8_backend_rejects_unsupported_backend(self):
        with pytest.raises(ValueError, match="does not support inference_grouped_gemm_backend"):
            resolve_mxfp8_backend("unknown")

    @staticmethod
    def _hybrid_model(layer_type_list, experimental_attention_variant="gdn"):
        return SimpleNamespace(
            config=SimpleNamespace(
                params_dtype=torch.bfloat16,
                batch_invariant_mode=False,
                experimental_attention_variant=experimental_attention_variant,
            ),
            decoder=SimpleNamespace(layer_type_list=layer_type_list, layers=[]),
        )

    def test_mamba_inference_state_config_rejects_mixed_recurrent_layers(self):
        """Mamba and GDN cannot share one state shape and prefill chunk size."""
        model = self._hybrid_model([Symbols.MAMBA, Symbols.GDN])

        with pytest.raises(ValueError, match="mixing Mamba and GDN"):
            MambaInferenceStateConfig.from_model(model)

    def test_mamba_inference_state_config_rejects_gdn2(self):
        """GDN2 should fail explicitly instead of missing the GDN inference hooks."""
        model = self._hybrid_model([Symbols.GDN], experimental_attention_variant="gdn2")

        with pytest.raises(NotImplementedError, match="GDN2"):
            MambaInferenceStateConfig.from_model(model)

    def test_mutual_exclusivity_with_transformer_config(self):
        """
        Ensure mutual exclusivity between fields in `InferenceConfig` and
        `TransformerConfig`.
        """
        dynamic_inference_config_fields = set(dataclasses.fields(InferenceConfig))
        transformer_config_fields = set(dataclasses.fields(TransformerConfig))
        assert len(dynamic_inference_config_fields.intersection(transformer_config_fields)) == 0

    @pytest.mark.parametrize(
        "async_sched_mode, expected",
        [
            (None, AsyncScheduleMode.ASYNC),
            ("legacy", AsyncScheduleMode.LEGACY),
            (AsyncScheduleMode.LEGACY, AsyncScheduleMode.LEGACY),
            ("async", AsyncScheduleMode.ASYNC),
            (AsyncScheduleMode.ASYNC, AsyncScheduleMode.ASYNC),
        ],
    )
    def test_async_sched_mode_default_and_coercion(self, async_sched_mode, expected):
        """Ensure async scheduling mode defaults to async and accepts strings."""
        kwargs = {} if async_sched_mode is None else {"async_sched_mode": async_sched_mode}
        assert InferenceConfig(**kwargs).async_sched_mode == expected

    @pytest.mark.parametrize("invalid_mode", ["serial", "overlap", "invalid"])
    def test_async_sched_mode_rejects_invalid_value(self, invalid_mode):
        """Ensure invalid async scheduling modes fail during config construction."""
        with pytest.raises(ValueError):
            InferenceConfig(async_sched_mode=invalid_mode)

    def test_routing_alpha_accepts_values_above_one(self):
        """Alpha is a load coefficient, not a blend weight, so 1 is not a ceiling.

        The routing tests reach the scorer through a hand-built coordinator, so
        they never exercise this validation; a value they rely on would have been
        rejected on the real config path.
        """
        assert InferenceConfig(prefix_caching_routing_alpha=5.0).prefix_caching_routing_alpha == 5.0

    def test_routing_alpha_must_be_non_negative(self):
        """A negative alpha would reward load instead of penalising it."""
        with pytest.raises(ValueError, match="prefix_caching_routing_alpha"):
            InferenceConfig(prefix_caching_routing_alpha=-0.1)

    def test_media_cache_routing_weight_must_be_non_negative(self):
        with pytest.raises(ValueError, match="media_cache_routing_weight"):
            InferenceConfig(media_cache_routing_weight=-1.0)

    def test_media_cache_coordinator_policy_defaults_to_affinity(self):
        assert (
            InferenceConfig().media_cache_coordinator_policy == MediaCacheCoordinatorPolicy.AFFINITY
        )

    def test_resolve_pg_collection_does_not_store_the_global_groups(self, monkeypatch):
        """The inference context and controller read ``pg_collection`` and treat None as unset."""
        global_groups = ProcessGroupCollection(tp=object())
        monkeypatch.setattr(
            ProcessGroupCollection,
            "use_mpu_process_groups",
            classmethod(lambda cls, required_pgs=None: global_groups),
        )

        config = InferenceConfig()
        assert config.resolve_pg_collection() is global_groups
        assert config.pg_collection is None

        explicit_groups = ProcessGroupCollection(tp=object())
        config = InferenceConfig(pg_collection=explicit_groups)
        assert config.resolve_pg_collection() is explicit_groups
        assert config.pg_collection is explicit_groups

    def test_multimodal_prompt_config_builds_independent_specs_from_dict(self):
        config = MultimodalPromptConfig.from_dict(
            {
                "image_spec": {"model_token": "<image>", "prefix": "<img>"},
                "video_spec": {
                    "model_token": "<video>",
                    "suffix": "</video>",
                    "expansion_mode": "temporal_patch",
                    "include_frame_timestamps_for_nemotron_vl": True,
                },
                "content_part_order": "media_first",
            }
        )

        assert config.content_part_order == "media_first"
        assert config.get_spec("image") == MediaPromptSpec(model_token="<image>", prefix="<img>")
        assert config.get_spec("video") == MediaPromptSpec(
            model_token="<video>",
            suffix="</video>",
            expansion_mode="temporal_patch",
            include_frame_timestamps_for_nemotron_vl=True,
        )
        with pytest.raises(ValueError, match="Unsupported media modality"):
            config.get_spec("audio")

    def test_multimodal_prompt_config_partial_override_preserves_wrapper_defaults(self):
        defaults = MultimodalPromptConfig(
            video_spec=MediaPromptSpec(model_token="<image>", prefix="<img>", suffix="</img>"),
            content_part_order="media_first",
        )

        config = MultimodalPromptConfig.from_dict(
            {
                "video_spec": {
                    "expansion_mode": "temporal_patch",
                    "include_frame_timestamps_for_nemotron_vl": True,
                }
            },
            defaults=defaults,
        )

        assert config.video_spec == MediaPromptSpec(
            model_token="<image>",
            prefix="<img>",
            suffix="</img>",
            expansion_mode="temporal_patch",
            include_frame_timestamps_for_nemotron_vl=True,
        )
        assert config.content_part_order == "media_first"

    def test_multimodal_prompt_config_rejects_invalid_content_part_order(self):
        with pytest.raises(ValueError, match="content_part_order"):
            MultimodalPromptConfig(content_part_order="interleave")

    def test_media_prompt_timestamps_require_temporal_expansion(self):
        with pytest.raises(ValueError, match="requires"):
            MediaPromptSpec(include_frame_timestamps_for_nemotron_vl=True)

    @pytest.mark.parametrize(
        ("kwargs", "error"),
        [
            ({"dynamic_resolution_rounding_mode": "floor"}, "rounding_mode"),
            ({"dynamic_resolution_resize_mode": "nearest"}, "resize_mode"),
            ({"dynamic_resolution_model_length": 4}, "greater than 4"),
        ],
    )
    def test_image_processing_config_rejects_invalid_dynamic_resolution_options(
        self, kwargs, error
    ):
        with pytest.raises(ValueError, match=error):
            ImageProcessingConfig(patch_dim=14, **kwargs)

    def test_video_processing_config_preserves_image_contract_and_defaults(self):
        image_config = ImageProcessingConfig(
            patch_dim=14, dynamic_resolution=True, pixel_shuffle=True
        )

        video_config = VideoProcessingConfig(image_config=image_config)

        assert video_config.image_config is image_config
        assert video_config.num_frames == 8
        assert video_config.temporal_patch_size == 1
        assert video_config.video_maintain_aspect_ratio is True
        assert video_config.frame_manifest_magic is None

    @pytest.mark.parametrize(
        "cli_args, expected",
        [
            ([], "async"),
            (["--inference-dynamic-batching-async-sched-mode", "async"], "async"),
            (["--inference-dynamic-batching-async-sched-mode", "legacy"], "legacy"),
        ],
    )
    def test_async_sched_argparse_plumbing(self, cli_args, expected):
        """Ensure the CLI defaults to async and supports an explicit legacy opt-out."""
        parser = _add_inference_args(ArgumentParser())
        args = parser.parse_args(cli_args)
        assert args.inference_dynamic_batching_async_sched_mode == expected

    def test_multimodal_argparse_plumbing(self):
        """Ensure the CLI exposes multimodal inference settings."""
        parser = _add_inference_args(ArgumentParser())
        args = parser.parse_args(
            [
                "--inference-dynamic-batching-async-sched-mode",
                "async",
                "--inference-dynamic-batching-media-cache-coordinator-policy",
                "load_balanced",
                "--inference-dynamic-batching-media-cache-routing-weight",
                "2.5",
                "--inference-dynamic-batching-vision-embedding-cache-max-bytes",
                "1048576",
                "--inference-dynamic-batching-allow-stale-multimodal-embeddings",
            ]
        )
        assert args.inference_dynamic_batching_async_sched_mode == "async"
        assert args.inference_dynamic_batching_media_cache_coordinator_policy == "load_balanced"
        assert args.inference_dynamic_batching_media_cache_routing_weight == 2.5
        assert args.inference_dynamic_batching_vision_embedding_cache_max_bytes == 1048576
        assert args.inference_dynamic_batching_allow_stale_multimodal_embeddings is True

    @pytest.mark.parametrize("invalid_mode", ["serial", "overlap"])
    def test_async_sched_argparse_rejects_removed_modes(self, invalid_mode):
        """Ensure the CLI rejects removed async scheduling modes."""
        parser = _add_inference_args(ArgumentParser())
        with pytest.raises(SystemExit):
            parser.parse_args(["--inference-dynamic-batching-async-sched-mode", invalid_mode])

    @pytest.mark.parametrize(
        "setup_mode, expected",
        [
            (None, AsyncScheduleMode.ASYNC),
            ("async", AsyncScheduleMode.ASYNC),
            ("legacy", AsyncScheduleMode.LEGACY),
        ],
    )
    def test_inference_setup_config_maps_async_sched_mode(self, setup_mode, expected):
        """Ensure declarative inference config maps async scheduling mode to runtime config."""
        model = SimpleNamespace(
            position_embedding_type="rope",
            max_sequence_length=4096,
            pg_collection="pg",
            decoder=SimpleNamespace(layer_type_list=None),
            config=SimpleNamespace(inference_cuda_graph_scope=InferenceCudaGraphScope.none),
        )
        kwargs = (
            {}
            if setup_mode is None
            else {"inference_dynamic_batching_async_sched_mode": setup_mode}
        )
        setup_config = InferenceSetupConfig(**kwargs)

        inference_config = setup_config.to_inference_config(model=model, verbose=False)

        assert inference_config.async_sched_mode == expected

    def test_gc_mode_flag_reaches_runtime_config(self):
        """Ensure --inference-gc-mode defaults to defer_full, maps onto InferenceConfig and
        is validated."""
        assert InferenceConfig().gc_mode == "defer_full"
        with pytest.raises(ValueError, match="Unsupported gc_mode"):
            InferenceConfig(gc_mode="disable")
        parser = _add_inference_args(ArgumentParser())
        assert parser.parse_args([]).inference_gc_mode == "defer_full"
        args = parser.parse_args(["--inference-gc-mode", "default"])
        model = SimpleNamespace(
            position_embedding_type="rope",
            max_sequence_length=4096,
            pg_collection="pg",
            decoder=SimpleNamespace(layer_type_list=None),
            config=SimpleNamespace(inference_cuda_graph_scope=InferenceCudaGraphScope.none),
        )
        setup_config = InferenceSetupConfig(inference_gc_mode=args.inference_gc_mode)

        inference_config = setup_config.to_inference_config(model=model, verbose=False)

        assert inference_config.gc_mode == "default"

    def test_inference_setup_config_maps_disaggregation_fields(self):
        """Ensure declarative inference config maps disaggregation fields."""
        model = SimpleNamespace(
            position_embedding_type="rope",
            max_sequence_length=4096,
            pg_collection="pg",
            decoder=SimpleNamespace(layer_type_list=None),
            config=SimpleNamespace(inference_cuda_graph_scope=InferenceCudaGraphScope.none),
        )
        shards = "tp=1,role=prefill+tp=1,role=decode"
        setup_config = InferenceSetupConfig(
            inference_dynamic_batching_async_sched_mode="async",
            inference_shards=shards,
            disagg_kv_transport_backend="nccl",
            disagg_kv_transfer_fabric_memory=False,
        )

        inference_config = setup_config.to_inference_config(model=model, verbose=False)

        assert inference_config.async_sched_mode == AsyncScheduleMode.ASYNC
        assert inference_config.disaggregation_shards == shards
        assert inference_config.kv_transport_backend == "nccl"
        assert inference_config.kv_transfer_fabric_memory is False

    def test_inference_setup_config_maps_hybrid_layer_types(self):
        """A hybrid model without recurrent layers still passes its layer types to the context."""
        layer_type_list = [Symbols.MLA, Symbols.MOE] * 2
        model = SimpleNamespace(
            position_embedding_type="rope",
            max_sequence_length=4096,
            pg_collection="pg",
            decoder=SimpleNamespace(layer_type_list=layer_type_list),
            config=SimpleNamespace(inference_cuda_graph_scope=InferenceCudaGraphScope.none),
        )

        inference_config = InferenceSetupConfig().to_inference_config(model=model, verbose=False)

        assert inference_config.mamba_inference_state_config is None
        assert inference_config.layer_type_list == layer_type_list

    def test_inference_setup_config_maps_multimodal_fields(self):
        """Ensure declarative inference config maps multimodal fields to runtime config."""
        model = SimpleNamespace(
            position_embedding_type="rope",
            max_sequence_length=4096,
            pg_collection="pg",
            decoder=SimpleNamespace(layer_type_list=None),
            config=SimpleNamespace(inference_cuda_graph_scope=InferenceCudaGraphScope.none),
        )
        setup_config = InferenceSetupConfig(
            inference_dynamic_batching_async_sched_mode="async",
            inference_dynamic_batching_media_cache_coordinator_policy="load_balanced",
            inference_dynamic_batching_media_cache_routing_weight=2.5,
            inference_dynamic_batching_vision_embedding_cache_max_bytes=1048576,
            inference_dynamic_batching_allow_stale_multimodal_embeddings=True,
        )

        inference_config = setup_config.to_inference_config(model=model, verbose=False)

        assert inference_config.async_sched_mode == AsyncScheduleMode.ASYNC
        assert (
            inference_config.media_cache_coordinator_policy
            == MediaCacheCoordinatorPolicy.LOAD_BALANCED
        )
        assert inference_config.media_cache_routing_weight == 2.5
        assert inference_config.vision_embedding_cache_max_bytes == 1048576
        assert inference_config.allow_stale_multimodal_embeddings is True

    def test_offset_sampling_seed_argparse_plumbing(self):
        """Ensure the CLI can select a shared sampling seed across DP ranks."""
        parser = _add_inference_args(ArgumentParser())
        default_args = parser.parse_args([])
        assert default_args.offset_sampling_seed_by_dp_rank is True

        disabled_args = parser.parse_args(["--use-same-sampling-seed-across-dp-ranks"])
        assert disabled_args.offset_sampling_seed_by_dp_rank is False

    def test_inference_setup_config_maps_offset_sampling_seed_by_dp_rank(self):
        """Ensure declarative inference config maps DP seed offset to runtime config."""
        model = SimpleNamespace(
            position_embedding_type="rope",
            max_sequence_length=4096,
            pg_collection="pg",
            decoder=SimpleNamespace(layer_type_list=None),
            config=SimpleNamespace(inference_cuda_graph_scope=InferenceCudaGraphScope.none),
        )
        setup_config = InferenceSetupConfig(offset_sampling_seed_by_dp_rank=False)

        inference_config = setup_config.to_inference_config(model=model, verbose=False)

        assert inference_config.offset_sampling_seed_by_dp_rank is False

    def test_kv_cache_policy_is_an_inference_setting(self, monkeypatch):
        """Both flag spellings fill the section; the policy and the CUDA-graph gate come from the
        section and the model, not from the caller."""
        parser = _add_inference_args(ArgumentParser())
        default_args = parser.parse_args([])
        assert default_args.kv_cache_management_mode == "persist"
        assert default_args.static_kv_memory_pointers is False
        for argv in (
            [
                "--inference-kv-cache-management-mode",
                "offload",
                "--inference-static-kv-memory-pointers",
            ],
            ["--rl-kv-cache-management-mode", "offload", "--rl-persist-cuda-graphs"],
        ):
            args = parser.parse_args(argv)
            assert (args.kv_cache_management_mode, args.static_kv_memory_pointers) == (
                "offload",
                True,
            )
        for negation in ("--no-inference-static-kv-memory-pointers", "--no-rl-persist-cuda-graphs"):
            assert parser.parse_args([negation]).static_kv_memory_pointers is False

        monkeypatch.setitem(
            sys.modules, "torch_memory_saver", types.ModuleType("torch_memory_saver")
        )
        setup_config = InferenceSetupConfig(
            kv_cache_management_mode="offload",
            static_kv_memory_pointers=True,
            inference_dynamic_batching_num_cuda_graphs=4,
        )
        for scope, expected_num_cuda_graphs in (
            (InferenceCudaGraphScope.none, None),
            (InferenceCudaGraphScope.block, 4),
        ):
            model = SimpleNamespace(
                position_embedding_type="rope",
                max_sequence_length=4096,
                pg_collection="pg",
                decoder=SimpleNamespace(layer_type_list=None),
                config=SimpleNamespace(inference_cuda_graph_scope=scope),
            )
            inference_config = setup_config.to_inference_config(model=model, verbose=False)
            assert inference_config.kv_cache_management_mode == KVCacheManagementMode.OFFLOAD
            assert inference_config.static_kv_memory_pointers is True
            assert inference_config.num_cuda_graphs == expected_num_cuda_graphs

    @pytest.mark.parametrize(
        "kwargs, saver_installed, match",
        [
            ({}, False, None),
            (dict(kv_cache_management_mode="recompute"), False, None),
            (
                dict(
                    kv_cache_management_mode="recompute",
                    static_kv_memory_pointers=True,
                    inference_dynamic_batching_unified_memory_level=1,
                ),
                False,
                None,
            ),
            (dict(kv_cache_management_mode="offload", static_kv_memory_pointers=True), True, None),
            (
                dict(kv_cache_management_mode="offload"),
                True,
                "requires --inference-static-kv-memory-pointers",
            ),
            (
                dict(
                    kv_cache_management_mode="offload",
                    static_kv_memory_pointers=True,
                    inference_dynamic_batching_unified_memory_level=1,
                ),
                True,
                "incompatible with UVM",
            ),
            (
                dict(kv_cache_management_mode="recompute", static_kv_memory_pointers=True),
                False,
                "torch_memory_saver",
            ),
        ],
    )
    def test_kv_cache_policy_validation(self, monkeypatch, kwargs, saver_installed, match):
        """Offload needs fixed addresses, UVM makes offload pointless, and fixed addresses for a
        cache that leaves GPU memory need UVM or torch_memory_saver."""
        saver = types.ModuleType("torch_memory_saver") if saver_installed else None
        monkeypatch.setitem(sys.modules, "torch_memory_saver", saver)
        with pytest.raises(ValueError, match=match) if match else nullcontext():
            InferenceSetupConfig(**kwargs).validate()


def _ssm_model(mixers):
    """A stand-in model exposing only what `MambaInferenceStateConfig.from_model` reads."""
    from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols

    layers = [SimpleNamespace(mixer=mixer) for mixer in mixers]
    decoder = SimpleNamespace(
        layer_type_list=[Symbols.MAMBA] * len(mixers),
        layers=layers,
        physical_layers=lambda: tuple(layers),
        mamba_state_shapes_per_request=lambda: ((16, 4), (2, 8, 16)),
    )
    return SimpleNamespace(
        decoder=decoder,
        config=SimpleNamespace(params_dtype=torch.bfloat16, batch_invariant_mode=False),
    )


def _mamba_mixer(chunk_size=128):
    return SimpleNamespace(chunk_size=chunk_size, ssm_inference_chunk_size=chunk_size)


def _gdp_mixer(chunk_size=128, num_householder=2):
    return SimpleNamespace(
        chunk_size=chunk_size,
        ssm_inference_chunk_size=GDP_CHUNK_SIZE,
        num_householder=num_householder,
    )


class TestSSMChunkAlignment:
    """The chunk-alignment quantum threaded through `MambaInferenceStateConfig`.

    A mixer's `chunk_size` is not always the chunk length its inference kernels
    run at: the forked Gated Delta Product prefill kernels chunk at a fixed 64
    whatever `chunk_size` says. Scheduling decisions that must land on a chunk
    boundary read `ssm_chunk_alignment`, so this is the seam where a wrong answer
    turns into silently unrecordable state boundaries.
    """

    @pytest.mark.internal
    def test_mixer_classes_expose_the_inference_chunk_size(self):
        """Both mixers answer the same question, so `from_model` can ask uniformly."""
        assert isinstance(MambaMixer.ssm_inference_chunk_size, property)
        assert isinstance(GatedDeltaProductMixer.ssm_inference_chunk_size, property)
        # GDP's answer is a constant, so it can be read without an instance.
        assert GatedDeltaProductMixer.ssm_inference_chunk_size.fget(None) == GDP_CHUNK_SIZE
        assert GDP_CHUNK_SIZE == 64

    @pytest.mark.internal
    def test_mamba_only_model_aligns_to_the_mamba_chunk_size(self):
        config = MambaInferenceStateConfig.from_model(_ssm_model([_mamba_mixer(128)] * 3))
        assert config.mamba_chunk_size == 128
        assert config.ssm_chunk_alignment == 128
        assert config.gdp_num_householder == 0

    @pytest.mark.internal
    def test_gdp_only_model_aligns_to_the_gdp_kernel_chunk_size(self):
        """The training-path `chunk_size` of 128 must not be mistaken for the real one."""
        config = MambaInferenceStateConfig.from_model(_ssm_model([_gdp_mixer(chunk_size=128)] * 3))
        assert config.ssm_chunk_alignment == GDP_CHUNK_SIZE
        assert config.gdp_num_householder == 2
        # mamba_chunk_size keeps its old meaning -- it sizes the Mamba2 chunk
        # metadata buffers, which a GDP-only model never reads.
        assert config.mamba_chunk_size == 128

    @pytest.mark.internal
    def test_stack_without_a_recurrent_layer_reports_no_chunking(self):
        """A pipeline stage of pure attention/MLP layers has nothing to report."""
        from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols
        from megatron.core.ssm.ssm_inference import ssm_chunking

        layer_types = [Symbols.ATTENTION, Symbols.MLP]
        assert ssm_chunking(layer_types, [SimpleNamespace(), SimpleNamespace()]) is None

    @pytest.mark.internal
    @pytest.mark.parametrize(
        "mixers",
        [
            pytest.param([_mamba_mixer(128), _gdp_mixer()], id="mamba-then-gdp"),
            pytest.param([_gdp_mixer(), _mamba_mixer(128)], id="gdp-then-mamba"),
            pytest.param([_mamba_mixer(128), _mamba_mixer(64)], id="differing-chunk-size"),
            pytest.param(
                [_gdp_mixer(num_householder=2), _gdp_mixer(num_householder=3)],
                id="differing-householder",
            ),
        ],
    )
    def test_heterogeneous_stack_is_rejected(self, mixers):
        """The SSM stack is assumed homogeneous; a mixed one must fail loudly.

        Nothing downstream models a per-mixer alignment quantum or per-mixer
        chunk descriptors, so silently applying the first layer's answer to every
        other layer would mis-align boundaries rather than error.
        """
        with pytest.raises(AssertionError, match="every SSM layer must share one chunking"):
            MambaInferenceStateConfig.from_model(_ssm_model(mixers))

    @pytest.mark.internal
    def test_heterogeneous_stack_names_the_offending_layers(self):
        """The message must point at a layer, not just at two tuples of numbers."""
        mixers = [_mamba_mixer(128), _mamba_mixer(128), _gdp_mixer()]
        with pytest.raises(AssertionError, match=r"layer 0 has .* but layer 2 has"):
            MambaInferenceStateConfig.from_model(_ssm_model(mixers))

    @pytest.mark.internal
    def test_alignment_defaults_to_the_mamba_chunk_size(self):
        """Hand-built configs that predate the field keep their old behaviour."""
        config = MambaInferenceStateConfig(
            layer_type_list=["M"],
            conv_states_shape=(16, 4),
            ssm_states_shape=(2, 8, 16),
            conv_states_dtype=torch.bfloat16,
            ssm_states_dtype=torch.bfloat16,
            mamba_chunk_size=64,
        )
        assert config.ssm_chunk_alignment == 64

    @staticmethod
    def _check(config, model):
        check_ssm_chunking(
            model, config.mamba_chunk_size, config.ssm_chunk_alignment, config.gdp_num_householder
        )

    @pytest.mark.internal
    @pytest.mark.parametrize(
        "mixer", [_mamba_mixer(128), _mamba_mixer(256), _gdp_mixer()], ids=["mamba", "256", "gdp"]
    )
    def test_config_from_model_matches_the_model_chunking(self, mixer):
        model = _ssm_model([mixer] * 2)
        self._check(MambaInferenceStateConfig.from_model(model), model)

    @pytest.mark.internal
    @pytest.mark.parametrize(
        ("mixer", "chunking"),
        [
            pytest.param(
                _mamba_mixer(128), dict(ssm_chunk_alignment=256), id="coarser-mamba-alignment"
            ),
            pytest.param(_gdp_mixer(chunk_size=64), dict(mamba_chunk_size=128), id="gdp-default"),
            pytest.param(_gdp_mixer(), dict(ssm_chunk_alignment=128), id="coarser-gdp-alignment"),
        ],
    )
    def test_chunking_the_kernels_and_allocator_support_is_accepted(self, mixer, chunking):
        """The alignment quantum may be any multiple of the inference kernels' chunk, as the
        prefix-cache allocator accepts; GDP prefill chunks at its own fixed size, so
        `mamba_chunk_size` does not matter there."""
        model = _ssm_model([mixer] * 2)
        self._check(
            dataclasses.replace(MambaInferenceStateConfig.from_model(model), **chunking), model
        )

    @pytest.mark.internal
    @pytest.mark.parametrize(
        ("mixer", "chunking"),
        [
            pytest.param(
                _mamba_mixer(128),
                dict(mamba_chunk_size=256, ssm_chunk_alignment=256),
                id="larger-context-chunk",
            ),
            pytest.param(
                _mamba_mixer(128),
                dict(mamba_chunk_size=64, ssm_chunk_alignment=64),
                id="smaller-context-chunk",
            ),
            pytest.param(
                _mamba_mixer(256),
                dict(mamba_chunk_size=128, ssm_chunk_alignment=128),
                id="default-chunk-for-another-mixer-chunk",
            ),
            pytest.param(_mamba_mixer(128), dict(ssm_chunk_alignment=192), id="mamba-alignment"),
            pytest.param(_gdp_mixer(num_householder=2), dict(gdp_num_householder=3), id="gdp"),
            pytest.param(_gdp_mixer(), dict(ssm_chunk_alignment=96), id="gdp-alignment"),
        ],
    )
    def test_chunking_that_differs_from_the_model_is_rejected(self, mixer, chunking):
        """Prefill chunk boundaries come from the context, the kernels' chunk from the mixer.

        A larger context chunk makes prefill outputs and states wrong and reads past the
        kernels' buffers; a smaller one caches the wrong batch-invariant state. An alignment
        off the kernels' chunk cannot be converted to a chunk row.
        """
        model = _ssm_model([mixer] * 2)
        config = dataclasses.replace(MambaInferenceStateConfig.from_model(model), **chunking)
        with pytest.raises(ValueError, match="does not match the model's SSM layers"):
            self._check(config, model)

    @pytest.mark.internal
    def test_language_model_of_a_multimodal_wrapper_is_checked(self):
        """The decoder is found the way the inference controller finds the language model."""
        language_model = _ssm_model([_mamba_mixer(128)] * 2)
        config = dataclasses.replace(
            MambaInferenceStateConfig.from_model(language_model),
            mamba_chunk_size=256,
            ssm_chunk_alignment=256,
        )
        with pytest.raises(ValueError, match="does not match the model's SSM layers"):
            self._check(config, SimpleNamespace(language_model=language_model))

    @pytest.mark.internal
    def test_model_without_a_reachable_decoder_checks_no_chunking(self):
        """A wrapper that exposes neither a decoder nor a language model has nothing to check;
        the context's config was built from the language model the caller resolved."""
        config = MambaInferenceStateConfig.from_model(_ssm_model([_mamba_mixer(128)]))
        self._check(config, SimpleNamespace(config=SimpleNamespace()))

    @pytest.mark.internal
    def test_stage_without_a_recurrent_layer_checks_no_chunking(self):
        """No layer on a pure attention/MLP pipeline stage reads the chunk boundaries."""
        from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols

        layers = (SimpleNamespace(), SimpleNamespace())
        model = SimpleNamespace(
            decoder=SimpleNamespace(
                layer_type_list=[Symbols.ATTENTION, Symbols.MLP], physical_layers=lambda: layers
            )
        )
        config = MambaInferenceStateConfig.from_model(_ssm_model([_mamba_mixer(64)]))
        self._check(config, model)


def test_shortcut_overlap_model_validation():
    model_config = TransformerConfig(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        num_moe_experts=4,
        moe_router_topk=1,
        moe_router_pre_softmax=True,
        moe_router_dtype="fp32",
        moe_shortcut_connection=True,
        moe_token_dispatcher_type="alltoall",
        expert_tensor_parallel_size=1,
        transformer_impl="inference_optimized",
        normalization="RMSNorm",
        add_bias_linear=False,
        params_dtype=torch.bfloat16,
        bf16=True,
        inference_grouped_gemm_backend="vllm",
        inference_moe_token_dispatcher_type="nvls",
        activation_func=squared_relu,
    )
    config = InferenceConfig(inference_shortcut_moe_overlap=True, verbose=False)
    for backend in InferenceGroupedGemmBackend:
        for mxfp8 in (False, True):
            candidate = dataclasses.replace(
                model_config,
                inference_grouped_gemm_backend=backend,
                fp8="hybrid" if mxfp8 else None,
                fp8_recipe="mxfp8" if mxfp8 else "delayed",
                fp8_param=mxfp8,
                activation_func_tanh_clamp_scale=16.0,
            )
            if mxfp8 and backend != InferenceGroupedGemmBackend.FLASHINFER:
                with pytest.raises(ValueError, match="fp8_recipe='mxfp8' and"):
                    config.validate_shortcut_moe_model(candidate)
            else:
                config.validate_shortcut_moe_model(candidate)
                if mxfp8:
                    candidate.activation_func_tanh_clamp_scale = None
                    with pytest.raises(ValueError, match="unclamped MXFP8 overlap"):
                        config.validate_shortcut_moe_model(candidate)
    # Non-MXFP8 FP8 recipes stay rejected, even with FlashInfer experts.
    for backend in ("vllm", "flashinfer"):
        candidate = dataclasses.replace(model_config, inference_grouped_gemm_backend=backend)
        candidate.fp8 = "e4m3"
        with pytest.raises(ValueError, match="fp8_recipe='mxfp8' and"):
            config.validate_shortcut_moe_model(candidate)
    model_config.fp4 = "nvfp4"
    with pytest.raises(ValueError, match="FP4 requires further testing"):
        config.validate_shortcut_moe_model(model_config)


def test_shortcut_overlap_parallelism_validation():
    """TP>1 is accepted with sequence parallelism; CP>1 and TP-stream hazards are not."""
    model_config = TransformerConfig(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        num_moe_experts=2,
        moe_router_topk=1,
        moe_router_pre_softmax=True,
        moe_router_dtype="fp32",
        moe_shortcut_connection=True,
        moe_token_dispatcher_type="alltoall",
        transformer_impl="inference_optimized",
        normalization="RMSNorm",
        add_bias_linear=False,
        params_dtype=torch.bfloat16,
        bf16=True,
        inference_moe_token_dispatcher_type="nvls",
        tensor_model_parallel_size=2,
        sequence_parallel=True,
    )
    config = InferenceConfig(inference_shortcut_moe_overlap=True, verbose=False)
    config.validate_shortcut_moe_model(model_config)
    config.validate_shortcut_moe_model(
        dataclasses.replace(model_config, expert_tensor_parallel_size=2)
    )
    rejected = {
        "requires CP=1": dict(context_parallel_size=2),
        "requires sequence_parallel": dict(sequence_parallel=False),
        # TransformerConfig already rejects these two for Shortcut MoE; the overlap
        # validator repeats the check because either one would race the streams.
        "moe_shared_expert_overlap": dict(moe_shared_expert_overlap=True),
        "inference_fuse_tp_communication": dict(inference_fuse_tp_communication=True),
    }
    for message, overrides in rejected.items():
        candidate = dataclasses.replace(model_config)
        for name, value in overrides.items():
            setattr(candidate, name, value)
        with pytest.raises(ValueError, match=message):
            config.validate_shortcut_moe_model(candidate)


def test_shortcut_overlap_setup_validation():
    assert not InferenceSetupConfig().inference_shortcut_moe_overlap
    InferenceSetupConfig(
        inference_shortcut_moe_overlap=True, inference_dynamic_batching=True
    ).validate()
    # Speculative decoding (MTP) composes with the overlap.
    InferenceSetupConfig(
        inference_shortcut_moe_overlap=True,
        inference_dynamic_batching=True,
        num_speculative_tokens=2,
    ).validate()
    InferenceConfig(inference_shortcut_moe_overlap=True, num_speculative_tokens=2, verbose=False)
    for overrides in ({"inference_dynamic_batching": False}, {"use_legacy_static_engine": True}):
        settings = dict(inference_shortcut_moe_overlap=True, inference_dynamic_batching=True)
        settings.update(overrides)
        with pytest.raises(ValueError, match="Shortcut MoE overlap"):
            InferenceSetupConfig(**settings).validate()


def test_shortcut_overlap_cli_and_runtime_config():
    parser = ArgumentParser()
    _add_inference_args(parser)
    for flags, expected in (
        ([], False),
        (["--inference-shortcut-moe-overlap"], True),
        (["--inference-shortcut-moe-overlap", "--no-inference-shortcut-moe-overlap"], False),
    ):
        args = parser.parse_args(flags)
        setup = InferenceSetupConfig(
            inference_shortcut_moe_overlap=args.inference_shortcut_moe_overlap,
            inference_dynamic_batching=True,
        )
        model = SimpleNamespace(
            config=SimpleNamespace(inference_cuda_graph_scope=InferenceCudaGraphScope.none),
            position_embedding_type="none",
            max_sequence_length=256,
            pg_collection=None,
            modules=lambda: [],
            decoder=SimpleNamespace(layer_type_list=None),
        )
        runtime = setup.to_inference_config(model, verbose=False)
        assert runtime.inference_shortcut_moe_overlap is expected
