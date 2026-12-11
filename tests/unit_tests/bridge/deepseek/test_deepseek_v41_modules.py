# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""DeepSeek-V4.1 modules against a port of the reference forward pass. Runs on the CPU.

The reference reads a state dict keyed by the released checkpoint's tensor names; the modules
under test are loaded from the same tensors through ``checkpoint_names``, the name tables the
bridge builds its mappings from. Megatron Core's MoE is not built here: both sides use the
same dense feed-forward stand-in.
"""

import threading
from types import SimpleNamespace

import pytest
import torch

from megatron.bridge.models.deepseek.deepseek_v41.modeling import (
    checkpoint_names,
    engram,
    ops,
    sparse_attention,
)
from tests.unit_tests.bridge.deepseek import deepseek_v41_reference as reference

VOCAB = 40


def _config():
    """Six blocks: window, Full r2, Reuse r2, Full r1 + candidate source, Reuse r1, Reindex r1."""
    return SimpleNamespace(
        num_layers=12,
        hidden_size=32,
        num_attention_heads=4,
        v_head_dim=16,
        qk_pos_emb_head_dim=8,
        q_lora_rank=12,
        output_projection_groups=2,
        output_projection_lora_rank=6,
        layernorm_epsilon=1e-20,
        csa_window_size=4,
        attention_rotary_base=10000.0,
        csa_compress_rotary_base=160000.0,
        original_max_position_embeddings=16,
        rotary_scaling_factor=4.0,
        beta_fast=32.0,
        beta_slow=1.0,
        # Physical layers: the attention layer of block i is layer 2 * i.
        csa_compress_ratios=[0, 0, 2, 0, 2, 0, 1, 0, 1, 0, 1, 0],
        csa2_kv_source_layers=[2, 6],
        csa2_index_source_layers=[2, 6, 10],
        csa2_candidate_source_layer=6,
        csa2_candidate_topk_blocks=2,
        csa2_candidate_block_size=2,
        dsa_indexer_n_heads=16,
        dsa_indexer_head_dim=12,
        dsa_indexer_topk=3,
        mhc_num_residual_streams=4,
        mhc_epsilon=1e-6,
        mhc_sinkhorn_iterations=20,
        mhc_init_gating_factor=0.01,
        engram_layers=[2, 6],
        engram_max_ngram_size=3,
        engram_n_heads=2,
        engram_head_dim=8,
        engram_table_vocab_size=50,
        engram_pad_token_id=2,
        engram_freeze_tables=False,
    )


def _load_hyper_connection(module, released, prefix):
    table = checkpoint_names.HYPER_CONNECTION_NAMES
    with torch.no_grad():
        module.mapping_proj.weight.copy_(released[f"{prefix}_{table['mapping_proj.weight']}"])
        module.bias.copy_(released[f"{prefix}_{table['bias']}"])
        for index, name in enumerate(("alpha_pre", "alpha_post", "alpha_res")):
            getattr(module, name).copy_(released[f"{prefix}_{table[name]}"][index : index + 1])


def _load_engram(module, released, prefix):
    """Split the released layer-wide table into the per-head tables, in table order."""
    with torch.no_grad():
        fused = released[prefix + checkpoint_names.ENGRAM_TABLE_NAME]
        for table in module.embedding.tables:
            rows = slice(
                table.fused_row_offset, table.fused_row_offset + table.global_num_embeddings
            )
            table.weight.copy_(fused[rows])
        assert rows.stop == fused.size(0)
        for name, released_name in checkpoint_names.ENGRAM_NAMES.items():
            parameter = module.get_parameter(name)
            parameter.copy_(released[f"{prefix}engram.{released_name}"].reshape(parameter.shape))


class _LocalStack(torch.nn.Module):
    """The modules under test, composed as the hybrid layers compose them."""

    def __init__(self, config, constants, sd):
        super().__init__()
        self.config, self.sd = config, sd
        self.attention = torch.nn.ModuleList()
        self.attention_hc = torch.nn.ModuleList()
        self.ffn_hc = torch.nn.ModuleList()
        self.engrams = torch.nn.ModuleDict()
        self.final_norm = sparse_attention.V41RMSNorm(config.hidden_size, config.layernorm_epsilon)
        blocks = reference.engram_blocks(config)
        for block in range(reference.depth(config)):
            role = sparse_attention.csa2_layer_role(config, 2 * block + 1)
            branch = sparse_attention.V41AttentionBranch(config, role)
            self.attention.append(branch)
            self.attention_hc.append(sparse_attention.V41HyperConnection(config))
            self.ffn_hc.append(sparse_attention.V41HyperConnection(config))
            prefix = f"layers.{block}."
            table = checkpoint_names.attention_names(
                role.compress_ratio, role.is_kv_source, role.is_index_source
            )
            assert set(table) == {name for name, _ in branch.named_parameters()}
            with torch.no_grad():
                for name, parameter in branch.named_parameters():
                    parameter.copy_(sd[prefix + table[name]])
            loaded = {prefix + released_name for released_name in table.values()}
            released = {key for key in sd if key.startswith(prefix + "attn")}
            assert loaded == released, sorted(loaded ^ released)
            _load_hyper_connection(self.attention_hc[-1], sd, prefix + "hc_attn")
            _load_hyper_connection(self.ffn_hc[-1], sd, prefix + "hc_ffn")
            if block in blocks:
                layer = blocks.index(block)
                module = engram.V41Engram(
                    config,
                    constants["table_sizes"][layer],
                    constants["multiplier_rows"][layer],
                    constants["token_map"],
                )
                _load_engram(module, sd, prefix)
                self.engrams[str(block)] = module
        with torch.no_grad():
            self.final_norm.weight.copy_(sd["norm.weight"])

    def forward(self, input_ids):
        config, sd = self.config, self.sd
        n = config.mhc_num_residual_streams
        streams = sd["embed.weight"][input_ids].repeat(1, 1, n)
        state, pre_mix = sparse_attention.CSA2State(), None
        self.last_state = state
        for block in range(reference.depth(config)):
            prefix = f"layers.{block}."
            if str(block) in self.engrams:
                streams = self.engrams[str(block)](streams, input_ids)
            streams, pre_mix = self.attention_hc[block](
                streams, pre_mix, lambda x, b=block: self.attention[b](x, state)
            )
            streams, pre_mix = self.ffn_hc[block](
                streams,
                pre_mix,
                lambda x, p=prefix: reference.dense_ffn(
                    sd,
                    p + "ffn.",
                    config,
                    reference.rms_norm(x, sd[p + "ffn_norm.weight"], config.layernorm_epsilon),
                ),
            )
        return self.final_norm(ops.aggregate_streams(streams, pre_mix, n))


@pytest.fixture
def stack():
    torch.manual_seed(7)
    config = _config()
    constants = reference.engram_constants(config, torch.randint(0, VOCAB // 2, (VOCAB,)))
    sd = reference.released_state(config, VOCAB, constants, dense_ffn_width=64)
    return config, constants, sd, _LocalStack(config, constants, sd)


@pytest.mark.parametrize("seq_len", [1, 3, 13, 24])
def test_stack_matches_reference_forward(stack, seq_len):
    config, constants, sd, local = stack
    input_ids = torch.randint(0, VOCAB, (2, seq_len))
    expected = reference.forward(sd, config, constants, input_ids, ffn=reference.dense_ffn)
    actual = local(input_ids)
    assert actual.shape == (2, seq_len, config.hidden_size)
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)


def test_every_row_is_an_independent_causal_document(stack):
    _, _, _, local = stack
    input_ids = torch.randint(0, VOCAB, (2, 17))
    whole = local(input_ids)
    # A prefix sees the same past, and a row does not see the other row.
    torch.testing.assert_close(local(input_ids[:, :9]), whole[:, :9], rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(local(input_ids[1:]), whole[1:], rtol=2e-4, atol=2e-4)


def test_gradients_reach_every_trainable_parameter_and_skip_the_indexer(stack):
    _, _, _, local = stack
    input_ids = torch.randint(0, VOCAB, (2, 13))
    local(input_ids).square().mean().backward()
    for name, parameter in local.named_parameters():
        if ".indexer." in name:
            assert not parameter.requires_grad and parameter.grad is None, name
        else:
            assert parameter.grad is not None and bool(parameter.grad.abs().sum() > 0), name


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
def test_indexer_loss_trains_the_indexer_and_nothing_else(sparse):
    torch.manual_seed(7)
    config = _config()
    constants = reference.engram_constants(config, torch.randint(0, VOCAB // 2, (VOCAB,)))
    sd = reference.released_state(config, VOCAB, constants, dense_ffn_width=64)
    frozen = _LocalStack(config, constants, sd)
    config.dsa_indexer_loss_coeff, config.dsa_indexer_use_sparse_loss = 0.5, sparse
    trained = _LocalStack(config, constants, sd)
    input_ids = torch.randint(0, VOCAB, (2, 13))

    output = trained(input_ids)
    # Supervising the indexer does not change what it selects.
    torch.testing.assert_close(output, frozen(input_ids), rtol=0, atol=0)
    assert frozen.last_state.indexer_loss is None
    loss = trained.last_state.indexer_loss
    assert loss.dtype == torch.float32 and loss.ndim == 0 and float(loss) > 0

    loss.backward()
    for name, parameter in trained.named_parameters():
        if ".indexer." in name:
            # Reindex layers reach the index keys of their KV source through the shared state.
            assert parameter.grad is not None and bool(parameter.grad.abs().sum() > 0), name
        else:
            assert parameter.grad is None, name

    # The loss leaves the gradients of the language-model objective alone.
    trained.zero_grad(set_to_none=True)
    trained(input_ids).square().mean().backward()
    frozen(input_ids).square().mean().backward()
    for (name, parameter), reference_parameter in zip(
        trained.named_parameters(), frozen.parameters()
    ):
        if ".indexer." not in name:
            torch.testing.assert_close(parameter.grad, reference_parameter.grad, rtol=0, atol=0)

    with torch.no_grad():
        trained(input_ids)
    assert trained.last_state.indexer_loss is None


def test_reuse_layer_requires_a_published_source():
    config = _config()
    reuse = sparse_attention.V41SelfAttention(config, sparse_attention.csa2_layer_role(config, 5))
    with pytest.raises(ValueError, match="earlier KV source"):
        reuse(torch.randn(1, 6, config.hidden_size), sparse_attention.CSA2State())

    full_r2 = sparse_attention.V41SelfAttention(config, sparse_attention.csa2_layer_role(config, 3))
    reuse_r1 = sparse_attention.V41SelfAttention(
        config, sparse_attention.csa2_layer_role(config, 9)
    )
    state = sparse_attention.CSA2State()
    full_r2(torch.randn(1, 6, config.hidden_size), state)
    with pytest.raises(ValueError, match="ratio 1 cannot read"):
        reuse_r1(torch.randn(1, 6, config.hidden_size), state)


def test_layer_roles_follow_the_config():
    config = _config()
    roles = [sparse_attention.csa2_layer_role(config, 2 * block + 1) for block in range(6)]
    assert [role.compress_ratio for role in roles] == [0, 2, 2, 1, 1, 1]
    assert [role.is_kv_source for role in roles] == [False, True, False, True, False, False]
    assert [role.is_index_source for role in roles] == [False, True, False, True, False, True]
    assert [role.is_candidate_source for role in roles] == [False] * 3 + [True, False, False]
    assert [role.uses_candidates for role in roles] == [False] * 5 + [True]


# ---------------------------------------------------------------------------- sharded tables
def test_table_row_ranges_are_balanced_and_contiguous():
    for rows, world in ((10, 1), (10, 3), (97, 8), (5, 8)):
        ranges = [engram.table_row_range(rows, rank, world) for rank in range(world)]
        assert ranges[0][0] == 0 and ranges[-1][1] == rows
        assert all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))
        sizes = [end - start for start, end in ranges]
        assert max(sizes) - min(sizes) <= 1 and sizes == sorted(sizes, reverse=True)


class _FakeGroup:
    def __init__(self, rank, size):
        self.rank, self.size = rank, size


class _Mailbox:
    """In-process stand-in for ``all_to_all_single`` among threads that play the ranks."""

    def __init__(self, size):
        self.size = size
        self.posted = threading.Barrier(size)
        self.collected = threading.Barrier(size)
        self.outbox = {}

    def exchange(self, rank, output, source, output_splits, input_splits):
        self.outbox[rank] = source.split(input_splits)
        self.posted.wait()
        received = [self.outbox[sender][rank] for sender in range(self.size)]
        assert [chunk.size(0) for chunk in received] == output_splits
        output.copy_(torch.cat(received))
        self.collected.wait()


@pytest.mark.parametrize("world", [2, 5])
def test_sharded_lookup_returns_the_rows_of_the_whole_tables(monkeypatch, world):
    torch.manual_seed(11)
    monkeypatch.setattr(engram.dist, "get_rank", lambda group: group.rank)
    monkeypatch.setattr(engram.dist, "get_world_size", lambda group: group.size)
    table_sizes, dim = [11, 13, 17, 3], 6
    whole = [torch.randn(size, dim) for size in table_sizes]
    mailbox = _Mailbox(world)

    shards = []
    for rank in range(world):
        shard = engram.V41EngramEmbedding(
            table_sizes, dim, ep_group=_FakeGroup(rank, world), frozen=True
        )
        for table, weight in zip(shard.tables, whole):
            with torch.no_grad():
                table.weight.copy_(weight[table.row_start : table.row_end])
            assert not table.weight.requires_grad and table.weight.allreduce is False
        monkeypatch.setattr(
            shard, "_all_to_all", lambda *args, rank=rank: mailbox.exchange(rank, *args)
        )
        shards.append(shard)

    # Every rank asks for a different number of rows, one of them for none.
    requests = [
        torch.stack([torch.randint(0, size, (3 * rank,)) for size in table_sizes], dim=-1)
        for rank in range(world)
    ]
    results, errors = [None] * world, []

    def run(rank):
        try:
            results[rank] = shards[rank](requests[rank])
        except Exception as error:  # surfaced below; a failed rank would deadlock the others
            errors.append(error)
            mailbox.posted.abort()
            mailbox.collected.abort()

    threads = [threading.Thread(target=run, args=(rank,)) for rank in range(world)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not errors, errors
    for rank in range(world):
        expected = torch.stack(
            [whole[i][requests[rank][:, i]] for i in range(len(table_sizes))], dim=-2
        )
        assert torch.equal(results[rank], expected)


@pytest.mark.parametrize("world", [2, 3])
def test_sharded_tables_collect_the_row_gradients_of_every_rank(monkeypatch, world):
    """Training sharded tables gives each owner the gradient the whole table would get."""
    torch.manual_seed(13)
    monkeypatch.setattr(engram.dist, "get_rank", lambda group: group.rank)
    monkeypatch.setattr(engram.dist, "get_world_size", lambda group: group.size)
    table_sizes, dim = [11, 13, 5], 4
    whole = [torch.randn(size, dim, requires_grad=True) for size in table_sizes]
    mailbox = _Mailbox(world)

    shards = []
    for rank in range(world):
        shard = engram.V41EngramEmbedding(table_sizes, dim, ep_group=_FakeGroup(rank, world))
        for table, weight in zip(shard.tables, whole):
            with torch.no_grad():
                table.weight.copy_(weight[table.row_start : table.row_end])
            assert table.weight.requires_grad
        monkeypatch.setattr(
            shard, "_all_to_all", lambda *args, rank=rank: mailbox.exchange(rank, *args)
        )
        shards.append(shard)

    # Repeated rows within a rank and across ranks must all add up at the owner.
    requests = [
        torch.stack([torch.randint(0, size, (4 + 2 * rank,)) for size in table_sizes], dim=-1)
        for rank in range(world)
    ]
    coefficients = [torch.randn(request.size(0), len(table_sizes), dim) for request in requests]
    errors = []

    def run(rank):
        try:
            (shards[rank](requests[rank]) * coefficients[rank]).sum().backward()
        except Exception as error:  # surfaced below; a failed rank would deadlock the others
            errors.append(error)
            mailbox.posted.abort()
            mailbox.collected.abort()

    threads = [threading.Thread(target=run, args=(rank,)) for rank in range(world)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not errors, errors

    loss = sum(
        (
            torch.stack([whole[i][requests[rank][:, i]] for i in range(len(table_sizes))], dim=-2)
            * coefficients[rank]
        ).sum()
        for rank in range(world)
    )
    loss.backward()
    for index, weight in enumerate(whole):
        sharded = torch.cat([shard.tables[index].weight.grad for shard in shards])
        torch.testing.assert_close(sharded, weight.grad)
