# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Contiguous CP with caller-supplied row partitions, compared against the full sequence."""

import os

import pytest
import torch

from megatron.core.models.engram.config import EngramConfig
from megatron.core.models.engram.engram import Engram
from megatron.core.packed_seq_params import PackedSeqParams
from tests.unit_tests.test_utilities import Utils

from ._test_utils import make_module_config, make_pg_collection, write_tokenizer_map

pytestmark = pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) not in (2, 4, 8),
    reason="requires torchrun with two, four, or eight ranks",
)

# Must be at least (kernel_size - 1) * max_ngram_order = 9 so the SP convolution halo is
# a single-hop exchange; the runtime guard in Engram enforces the same bound.
_SEQUENCE_PER_RANK = 12
_BATCH_SIZE = 2
_HIDDEN_SIZE = 8


def _build_module(
    tmp_path,
    tp_group,
    sequence_parallel,
    cp_group=None,
    kernel_size=4,
    cp_layout="zigzag",
):
    artifact = tmp_path / "map.json"
    if not artifact.exists():
        write_tokenizer_map(artifact, vocab_size=32, layer_ids=(1,))
    engram_config = EngramConfig(
        global_vocab_sizes=(17, 19),
        layer_ids=(1,),
        max_ngram_order=3,
        num_hash_heads=2,
        memory_dim=8,
        kernel_size=kernel_size,
        hash_seed=0,
        boundary_token_id=0,
        tokenizer_map_path=str(artifact),
    )
    torch.manual_seed(2026)
    config = make_module_config(sequence_parallel=sequence_parallel)
    # The layout the layer of this module runs in under context parallelism.
    config.linear_cp_layout = cp_layout
    module = Engram(
        config=config,
        engram_config=engram_config,
        layer_number=1,
        pg_collection=make_pg_collection(tp=tp_group, cp=cp_group),
    )
    with torch.no_grad():
        module.short_conv.weight.normal_(mean=0.0, std=0.05)
    return module.to(torch.cuda.current_device())


@pytest.mark.parametrize("kernel_size", [1, 4])
@pytest.mark.parametrize("layout", ["unpacked", "packed", "packed_padded_documents"])
@pytest.mark.parametrize("cp_size", [2, 4])
def test_contiguous_cp_gradients_match_full_sequence_reference(
    tmp_path_factory, cp_size, layout, kernel_size
):
    """Compare the local output and input gradient and every CP-reduced parameter gradient."""
    Utils.initialize_distributed()
    rank = torch.distributed.get_rank()
    if torch.distributed.get_world_size() < cp_size:
        pytest.skip(f"requires at least {cp_size} ranks")
    cp_group = torch.distributed.new_group(ranks=list(range(cp_size)))
    if rank >= cp_size:
        return
    device = torch.device("cuda", torch.cuda.current_device())
    tmp_path = tmp_path_factory.getbasetemp()

    module = _build_module(
        tmp_path,
        None,
        sequence_parallel=False,
        cp_group=cp_group,
        kernel_size=kernel_size,
        cp_layout="contiguous",
    )
    reference_module = _build_module(
        tmp_path, None, sequence_parallel=False, kernel_size=kernel_size
    )
    for parameter, ref_param in zip(module.parameters(), reference_module.parameters()):
        torch.testing.assert_close(parameter, ref_param)

    # Every slice holds the convolution history of 9 positions.
    full_sequence = _SEQUENCE_PER_RANK * cp_size
    batch_size = 1 if layout != "unpacked" else _BATCH_SIZE
    generator = torch.Generator(device="cpu").manual_seed(14)
    tokens = torch.randint(
        0, 32, (batch_size, full_sequence), generator=generator, dtype=torch.int64
    ).to(device)
    hidden_full = torch.randn(
        full_sequence, batch_size, _HIDDEN_SIZE, generator=generator, dtype=torch.float64
    ).to(device)
    projection = torch.randn(
        full_sequence, batch_size, _HIDDEN_SIZE, generator=generator, dtype=torch.float64
    ).to(device)

    packed_seq_params = reference_packed_seq_params = None
    if layout != "unpacked":
        # Three documents; the second straddles the first rank boundary, and the last ends
        # three positions before the row does.
        document_ends = [_SEQUENCE_PER_RANK - 5, _SEQUENCE_PER_RANK + 7, full_sequence - 3]
        positions = torch.tensor([0, *document_ends], dtype=torch.int32, device=device)
        token_counts = positions
        if layout == "packed_padded_documents":
            # The documents hold 2, 1 and 1 tokens less than the positions they occupy.
            padding = torch.tensor([2, 1, 1], dtype=torch.int32, device=device)
            token_counts = torch.cat((positions[:1], (positions.diff() - padding).cumsum(0)))
        packed_seq_params = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=token_counts,
            cu_seqlens_q_padded=positions if layout == "packed_padded_documents" else None,
        )
        packed_seq_params.cp_partition_mode = "contiguous"
        reference_packed_seq_params = PackedSeqParams(qkv_format="thd", cu_seqlens_q=positions)

    cp_rank = rank
    local_slice = slice(cp_rank * _SEQUENCE_PER_RANK, (cp_rank + 1) * _SEQUENCE_PER_RANK)
    local_hidden = hidden_full[local_slice].clone().requires_grad_()
    hidden_full.requires_grad_()
    local_output = module(local_hidden, tokens[:, local_slice], packed_seq_params)
    reference_output = reference_module(hidden_full, tokens, reference_packed_seq_params)

    (local_output * projection[local_slice]).sum().backward()
    (reference_output * projection).sum().backward()
    # The CP sum that DDP's reduction over dp_cp performs.
    for parameter in module.parameters():
        torch.distributed.all_reduce(parameter.grad, group=cp_group)

    # Compared after the last collective, so a rank that fails leaves no other rank in one.
    torch.testing.assert_close(local_output, reference_output[local_slice])
    torch.testing.assert_close(local_hidden.grad, hidden_full.grad[local_slice])
    for (name, parameter), ref_param in zip(
        module.named_parameters(), reference_module.parameters()
    ):
        assert parameter.grad is not None, name
        torch.testing.assert_close(parameter.grad, ref_param.grad, msg=name)
