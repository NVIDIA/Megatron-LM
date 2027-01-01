# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

import os

import pytest
import torch
from packaging.version import Version as PkgVersion

from megatron.core.models.bert.bert_layer_specs import (
    bert_layer_local_spec,
    get_bert_layer_with_transformer_engine_spec,
    get_bert_layer_with_transformer_engine_submodules,
)
from megatron.core.models.bert.bert_lm_head import BertLMHead
from megatron.core.models.bert.bert_model import BertModel
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.enums import AttnBackend, AttnMaskType
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer
from tests.unit_tests.test_utilities import Utils


@pytest.mark.internal
@pytest.mark.skipif(Utils.world_size % 4 != 0, reason="Requires a 2 x 2 parallel grid")
@torch.no_grad()
def test_bert_loss_with_custom_tensor_parallel_group():
    Utils.initialize_model_parallel(tensor_model_parallel_size=2, pipeline_model_parallel_size=2)
    try:
        groups = ProcessGroupCollection.use_mpu_process_groups()
        # Use the orthogonal two-rank group for tensor parallelism, with both ranks on one stage.
        groups.tp, groups.pp = groups.pp, groups.cp
        groups.embd = None
        model_parallel_cuda_manual_seed(123, tp_rank=groups.tp.rank())
        config = TransformerConfig(
            num_layers=1,
            hidden_size=16,
            num_attention_heads=2,
            tensor_model_parallel_size=2,
            sequence_parallel=True,
            use_cpu_initialization=True,
            attention_backend=AttnBackend.local,
        )
        model = BertModel(
            config=config,
            num_tokentypes=0,
            transformer_layer_spec=bert_layer_local_spec,
            vocab_size=4,
            max_sequence_length=2,
            pg_collection=groups,
        ).cuda()
        assert model.embedding.word_embeddings.tp_group is groups.tp
        assert model.encoder.layers[0].self_attention.tp_group is groups.tp
        assert model.pooler.tp_group is groups.tp

        # Give the output shards distinct logits, independent of the encoder's hidden states.
        dense_logits = torch.arange(4, dtype=torch.float32, device='cuda')
        model.output_layer.weight.zero_()
        model.output_layer.bias.copy_(dense_logits.chunk(2)[model.output_layer.tp_group.rank()])
        tokens = torch.tensor([[0, 3]], device='cuda')
        loss, _ = model(tokens, torch.ones_like(tokens), lm_labels=tokens)
        torch.testing.assert_close(loss, -dense_logits.log_softmax(dim=0)[tokens])
    finally:
        Utils.destroy_model_parallel()


class TestBertModel:

    def setup_method(self, method):
        tp = 1
        pp = 1
        Utils.initialize_model_parallel(tp, pp)
        model_parallel_cuda_manual_seed(123)
        transformer_config = TransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            perform_initialization=True,
            tensor_model_parallel_size=tp,
            pipeline_model_parallel_size=pp,
            pipeline_dtype=torch.bfloat16,
            attention_backend=AttnBackend.unfused,
        )
        self.bert_model = BertModel(
            config=transformer_config,
            num_tokentypes=0,
            transformer_layer_spec=get_bert_layer_with_transformer_engine_spec(),
            vocab_size=100,
            max_sequence_length=4,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.internal
    def test_constructor(self):
        assert isinstance(self.bert_model, BertModel)

        assert self.bert_model.max_sequence_length == 4

        num_weights = sum([p.numel() for p in self.bert_model.parameters()])
        assert num_weights == 6702

    @pytest.mark.internal
    def test_set_input_tensor(self):
        config: TransformerConfig = self.bert_model.config
        sequence_length = self.bert_model.max_sequence_length
        micro_batch_size = 2

        # [sequence length, batch size, hidden size]
        input_tensor = torch.ones((sequence_length, micro_batch_size, config.hidden_size))

        self.bert_model.set_input_tensor(input_tensor)

        assert self.bert_model.encoder.input_tensor.shape[0] == sequence_length
        assert self.bert_model.encoder.input_tensor.shape[1] == micro_batch_size
        assert self.bert_model.encoder.input_tensor.shape[2] == config.hidden_size

    @pytest.mark.internal
    def test_post_process_forward(self):
        config: TransformerConfig = self.bert_model.config
        sequence_length = self.bert_model.max_sequence_length
        micro_batch_size = 2

        self.bert_model.cuda()

        data = list(range(sequence_length))
        input_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        position_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        attention_mask = torch.ones((micro_batch_size, sequence_length), dtype=bool).cuda()

        logits = self.bert_model.forward(input_ids=input_ids, attention_mask=attention_mask)

        assert logits[0].shape[0] == micro_batch_size
        assert logits[0].shape[1] == sequence_length
        assert logits[0].shape[2] == self.bert_model.vocab_size

    @pytest.mark.internal
    def test_apply_lm_head_default_creates_bert_lm_head(self):
        assert isinstance(self.bert_model.lm_head, BertLMHead)

    @pytest.mark.internal
    def test_output_layer_bias_false_disables_bias(self):
        bert_model = BertModel(
            config=self.bert_model.config,
            num_tokentypes=0,
            transformer_layer_spec=get_bert_layer_with_transformer_engine_spec(),
            vocab_size=100,
            max_sequence_length=self.bert_model.max_sequence_length,
            apply_lm_head=False,
            output_layer_bias=False,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

        assert bert_model.output_layer.bias is None

    @pytest.mark.internal
    def test_apply_lm_head_false_bypasses_head(self):
        config: TransformerConfig = self.bert_model.config
        sequence_length = self.bert_model.max_sequence_length
        micro_batch_size = 2

        bert_model = BertModel(
            config=config,
            num_tokentypes=0,
            transformer_layer_spec=get_bert_layer_with_transformer_engine_spec(),
            vocab_size=100,
            max_sequence_length=sequence_length,
            apply_lm_head=False,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )
        assert bert_model.lm_head is None
        bert_model.cuda()

        encoder_output = {}
        bert_model.encoder.register_forward_hook(
            lambda module, args, output: encoder_output.setdefault('hidden_states', output)
        )

        data = list(range(sequence_length))
        input_ids = torch.tensor(data, dtype=torch.int64).repeat((micro_batch_size, 1)).cuda()
        attention_mask = torch.ones((micro_batch_size, sequence_length), dtype=bool).cuda()

        logits = bert_model.forward(input_ids=input_ids, attention_mask=attention_mask)

        assert logits[0].shape[0] == micro_batch_size
        assert logits[0].shape[1] == sequence_length
        assert logits[0].shape[2] == bert_model.vocab_size

        # With apply_lm_head=False, the output_layer must be applied directly to the
        # encoder's hidden states, without BertLMHead's dense+GeLU+LayerNorm transform.
        expected_logits, _ = bert_model.output_layer(encoder_output['hidden_states'])
        torch.testing.assert_close(logits[0], expected_logits.transpose(0, 1).contiguous())

    @pytest.mark.internal
    def test_qk_layernorm_submodules_are_none(self):
        # The TE BERT spec leaves q_layernorm/k_layernorm unset (None) instead of hardcoding
        # IdentityOp, so that TransformerConfig.qk_layernorm can select the default TENorm
        # through the shared SelfAttention fallback (`submodules.q_layernorm or TENorm`).
        spec = get_bert_layer_with_transformer_engine_spec()
        assert spec.submodules.self_attention.submodules.q_layernorm is None
        assert spec.submodules.self_attention.submodules.k_layernorm is None

    @pytest.mark.internal
    def test_qk_layernorm_from_config_fallback(self):
        # With config.qk_layernorm=True and the spec's q_layernorm/k_layernorm left unset,
        # SelfAttention should fall back to instantiating a real TE LayerNorm for Q and K.
        te_pytorch = pytest.importorskip("transformer_engine.pytorch")

        transformer_config = TransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            perform_initialization=True,
            qk_layernorm=True,
            pipeline_dtype=torch.bfloat16,
            attention_backend=AttnBackend.unfused,
        )
        bert_model = BertModel(
            config=transformer_config,
            num_tokentypes=0,
            transformer_layer_spec=get_bert_layer_with_transformer_engine_spec(),
            vocab_size=100,
            max_sequence_length=4,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )
        attention = bert_model.encoder.layers[0].self_attention
        assert isinstance(attention.q_layernorm, te_pytorch.LayerNorm)
        assert isinstance(attention.k_layernorm, te_pytorch.LayerNorm)

    @pytest.mark.internal
    def test_packed_forward_uses_cu_seqlens_positions_and_no_attention_mask(self, mocker):
        config = TransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            perform_initialization=True,
            attention_backend=AttnBackend.unfused,
        )
        bert_model = BertModel(
            config=config,
            num_tokentypes=0,
            transformer_layer_spec=get_bert_layer_with_transformer_engine_spec(),
            vocab_size=100,
            max_sequence_length=4,
            position_embedding_type='rope',
            post_process=False,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )
        sequence_length = 8
        input_ids = torch.arange(sequence_length, dtype=torch.int64).unsqueeze(0)
        cu_seqlens = torch.tensor([0, 2, 6], dtype=torch.int32)
        cu_seqlens_padded = torch.tensor([0, 4, 8], dtype=torch.int32)
        packed_seq_params = PackedSeqParams(
            qkv_format='thd',
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_kv=cu_seqlens,
            cu_seqlens_q_padded=cu_seqlens_padded,
            cu_seqlens_kv_padded=cu_seqlens_padded,
            max_seqlen_q=4,
            max_seqlen_kv=4,
        )
        encoder_input = torch.ones(sequence_length, 1, config.hidden_size)
        hidden_states = torch.zeros_like(encoder_input)
        rotary_pos_emb = torch.ones(4, 1, 1, config.hidden_size // config.num_attention_heads)

        extended_attention_mask = mocker.patch.object(bert_model, 'bert_extended_attention_mask')
        embedding_forward = mocker.patch.object(
            bert_model.embedding, 'forward', return_value=encoder_input
        )
        rotary_forward = mocker.patch.object(
            bert_model.rotary_pos_emb, 'forward', return_value=rotary_pos_emb
        )
        encoder_forward = mocker.patch.object(
            bert_model.encoder, 'forward', return_value=hidden_states
        )

        output = bert_model.forward(
            input_ids=input_ids, attention_mask=None, packed_seq_params=packed_seq_params
        )

        extended_attention_mask.assert_not_called()
        assert torch.equal(
            embedding_forward.call_args.kwargs['position_ids'],
            torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]], dtype=torch.int64),
        )
        rotary_forward.assert_called_once_with(
            4, packed_seq=True, cp_group=packed_seq_params.cp_group
        )
        assert encoder_forward.call_args.kwargs['attention_mask'] is None
        assert encoder_forward.call_args.kwargs['packed_seq_params'] is packed_seq_params
        assert encoder_forward.call_args.kwargs['rotary_pos_emb'] is rotary_pos_emb
        assert output is hidden_states

    @pytest.mark.internal
    def test_packed_forward_accepts_precomputed_cp_position_ids(self, mocker):
        config = TransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            perform_initialization=True,
            attention_backend=AttnBackend.unfused,
        )
        bert_model = BertModel(
            config=config,
            num_tokentypes=0,
            transformer_layer_spec=get_bert_layer_with_transformer_engine_spec(),
            vocab_size=100,
            max_sequence_length=4,
            post_process=False,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )
        cp_group = mocker.Mock()
        cp_group.size.return_value = 2
        bert_model.cp_group = cp_group
        input_ids = torch.arange(4, dtype=torch.int64).unsqueeze(0)
        position_ids = torch.tensor([[0, 1, 2, 3]], dtype=torch.int64)
        cu_seqlens = torch.tensor([0, 4, 8], dtype=torch.int32)
        packed_seq_params = PackedSeqParams(
            qkv_format='thd',
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_kv=cu_seqlens,
            cu_seqlens_q_padded=cu_seqlens,
            cu_seqlens_kv_padded=cu_seqlens,
            max_seqlen_q=4,
            max_seqlen_kv=4,
        )
        encoder_input = torch.ones(4, 1, config.hidden_size)
        hidden_states = torch.zeros_like(encoder_input)
        embedding_forward = mocker.patch.object(
            bert_model.embedding, 'forward', return_value=encoder_input
        )
        mocker.patch.object(bert_model.encoder, 'forward', return_value=hidden_states)

        output = bert_model.forward(
            input_ids=input_ids,
            attention_mask=None,
            packed_seq_params=packed_seq_params,
            position_ids=position_ids,
        )

        assert embedding_forward.call_args.kwargs['position_ids'] is position_ids
        assert output is hidden_states

        with pytest.raises(ValueError, match='dummy batch'):
            bert_model.forward(
                input_ids=input_ids.repeat(2, 1),
                attention_mask=None,
                packed_seq_params=packed_seq_params,
                position_ids=position_ids.repeat(2, 1),
            )

    @pytest.mark.internal
    def test_packed_binary_head_pools_each_sequence(self, mocker):
        sequence_length = 8
        input_ids = torch.arange(sequence_length, dtype=torch.int64).unsqueeze(0)
        cu_seqlens = torch.tensor([0, 2, 6], dtype=torch.int32)
        cu_seqlens_padded = torch.tensor([0, 4, 8], dtype=torch.int32)
        packed_seq_params = PackedSeqParams(
            qkv_format='thd',
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_kv=cu_seqlens,
            cu_seqlens_q_padded=cu_seqlens_padded,
            cu_seqlens_kv_padded=cu_seqlens_padded,
            max_seqlen_q=4,
            max_seqlen_kv=4,
        )
        hidden_states = torch.zeros(sequence_length, 1, self.bert_model.config.hidden_size)
        pooled_output = torch.ones(2, self.bert_model.config.hidden_size)
        binary_logits = torch.ones(2, 2)

        mocker.patch.object(self.bert_model.embedding, 'forward', return_value=hidden_states)
        mocker.patch.object(self.bert_model.encoder, 'forward', return_value=hidden_states)
        pooler_forward = mocker.patch.object(
            self.bert_model.pooler, 'forward', return_value=pooled_output.unsqueeze(1)
        )
        mocker.patch.object(self.bert_model.lm_head, 'forward', return_value=hidden_states)
        mocker.patch.object(
            self.bert_model.output_layer, 'forward', return_value=(hidden_states, None)
        )
        binary_head_forward = mocker.patch.object(
            self.bert_model.binary_head, 'forward', return_value=binary_logits
        )

        _, output_binary_logits = self.bert_model.forward(
            input_ids=input_ids, attention_mask=None, packed_seq_params=packed_seq_params
        )

        assert torch.equal(pooler_forward.call_args.args[1], torch.tensor([0, 4], dtype=torch.long))
        binary_head_forward.assert_called_once()
        assert torch.equal(binary_head_forward.call_args.args[0], pooled_output)
        assert binary_head_forward.call_args.args[0].shape == pooled_output.shape
        assert output_binary_logits is binary_logits

    @pytest.mark.internal
    def test_packed_return_embeddings_aggregates_each_sequence(self, mocker):
        config = TransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            perform_initialization=True,
            attention_backend=AttnBackend.unfused,
        )
        bert_model = BertModel(
            config=config,
            num_tokentypes=0,
            transformer_layer_spec=get_bert_layer_with_transformer_engine_spec(),
            vocab_size=100,
            max_sequence_length=4,
            return_embeddings=True,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )
        input_ids = torch.arange(8, dtype=torch.int64).unsqueeze(0)
        cu_seqlens = torch.tensor([0, 3, 6], dtype=torch.int32)
        cu_seqlens_padded = torch.tensor([0, 4, 8], dtype=torch.int32)
        packed_seq_params = PackedSeqParams(
            qkv_format='thd',
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_kv=cu_seqlens,
            cu_seqlens_q_padded=cu_seqlens_padded,
            cu_seqlens_kv_padded=cu_seqlens_padded,
            max_seqlen_q=4,
            max_seqlen_kv=4,
        )
        hidden_states = (
            torch.arange(8, dtype=torch.float32).view(8, 1, 1).expand(-1, 1, config.hidden_size)
        )

        mocker.patch.object(bert_model.embedding, 'forward', return_value=hidden_states)
        mocker.patch.object(bert_model.encoder, 'forward', return_value=hidden_states)
        mocker.patch.object(
            bert_model.pooler, 'forward', return_value=torch.zeros(2, 1, config.hidden_size)
        )

        output = bert_model.forward(
            input_ids=input_ids, attention_mask=None, packed_seq_params=packed_seq_params
        )

        expected = torch.tensor([[1.0], [5.0]]).expand(-1, config.hidden_size)
        assert torch.equal(output, expected)

    @pytest.mark.internal
    def test_packed_forward_handles_trailing_buffer_padding(self, mocker):
        config = TransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            perform_initialization=True,
            attention_backend=AttnBackend.unfused,
        )
        bert_model = BertModel(
            config=config,
            num_tokentypes=0,
            transformer_layer_spec=get_bert_layer_with_transformer_engine_spec(),
            vocab_size=100,
            max_sequence_length=4,
            return_embeddings=True,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )
        # The packed buffer holds fourteen tokens while the last padded sequence ends at seven.
        # The trailing padding region is longer than max_sequence_length, so its positions have
        # to be clamped to stay inside the learned position embedding table.
        input_ids = torch.arange(14, dtype=torch.int64).unsqueeze(0)
        cu_seqlens = torch.tensor([0, 3, 6], dtype=torch.int32)
        cu_seqlens_padded = torch.tensor([0, 4, 7], dtype=torch.int32)
        packed_seq_params = PackedSeqParams(
            qkv_format='thd',
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_kv=cu_seqlens,
            cu_seqlens_q_padded=cu_seqlens_padded,
            cu_seqlens_kv_padded=cu_seqlens_padded,
            max_seqlen_q=4,
            max_seqlen_kv=4,
        )
        hidden_states = (
            torch.arange(14, dtype=torch.float32).view(14, 1, 1).expand(-1, 1, config.hidden_size)
        )

        embedding_forward = mocker.patch.object(
            bert_model.embedding, 'forward', return_value=hidden_states
        )
        mocker.patch.object(bert_model.encoder, 'forward', return_value=hidden_states)
        pooler_forward = mocker.patch.object(
            bert_model.pooler, 'forward', return_value=torch.zeros(2, 1, config.hidden_size)
        )

        output = bert_model.forward(
            input_ids=input_ids, attention_mask=None, packed_seq_params=packed_seq_params
        )

        assert torch.equal(
            embedding_forward.call_args.kwargs['position_ids'],
            torch.tensor([[0, 1, 2, 3, 0, 1, 2, 0, 1, 2, 3, 3, 3, 3]], dtype=torch.int64),
        )
        assert torch.equal(pooler_forward.call_args.args[1], torch.tensor([0, 4], dtype=torch.long))
        expected = torch.tensor([[1.0], [5.0]]).expand(-1, config.hidden_size)
        assert torch.equal(output, expected)

    @pytest.mark.internal
    def test_packed_cp_post_processing_is_rejected(self, mocker):
        cp_group = mocker.Mock()
        cp_group.size.return_value = 2
        self.bert_model.cp_group = cp_group
        input_ids = torch.arange(4, dtype=torch.int64).unsqueeze(0)
        cu_seqlens = torch.tensor([0, 4, 8], dtype=torch.int32)

        with pytest.raises(ValueError, match='post-processing'):
            self.bert_model.forward(
                input_ids=input_ids,
                attention_mask=None,
                packed_seq_params=PackedSeqParams(
                    qkv_format='thd',
                    cu_seqlens_q=cu_seqlens,
                    cu_seqlens_kv=cu_seqlens,
                    cu_seqlens_q_padded=cu_seqlens,
                    cu_seqlens_kv_padded=cu_seqlens,
                    max_seqlen_q=4,
                    max_seqlen_kv=4,
                ),
                position_ids=torch.arange(4, dtype=torch.int64).unsqueeze(0),
            )

    @pytest.mark.internal
    def test_packed_return_embeddings_with_sequence_parallelism_is_rejected(self):
        self.bert_model.return_embeddings = True
        self.bert_model.config.sequence_parallel = True
        input_ids = torch.arange(4, dtype=torch.int64).unsqueeze(0)
        cu_seqlens = torch.tensor([0, 4], dtype=torch.int32)

        with pytest.raises(ValueError, match='sequence parallelism'):
            self.bert_model.forward(
                input_ids=input_ids,
                attention_mask=None,
                packed_seq_params=PackedSeqParams(
                    qkv_format='thd',
                    cu_seqlens_q=cu_seqlens,
                    cu_seqlens_kv=cu_seqlens,
                    max_seqlen_q=4,
                    max_seqlen_kv=4,
                ),
            )

    @pytest.mark.internal
    def test_forward_validates_dense_attention_mask_and_packed_format(self):
        sequence_length = self.bert_model.max_sequence_length
        input_ids = torch.arange(sequence_length, dtype=torch.int64).unsqueeze(0)
        attention_mask = torch.ones((1, sequence_length), dtype=bool)
        cu_seqlens = torch.tensor([0, sequence_length], dtype=torch.int32)

        with pytest.raises(ValueError, match='attention_mask must be provided'):
            self.bert_model.forward(input_ids=input_ids, attention_mask=None)

        with pytest.raises(ValueError, match='qkv_format'):
            self.bert_model.forward(
                input_ids=input_ids,
                attention_mask=None,
                packed_seq_params=PackedSeqParams(
                    qkv_format='sbhd',
                    cu_seqlens_q=cu_seqlens,
                    cu_seqlens_kv=cu_seqlens,
                    max_seqlen_q=sequence_length,
                    max_seqlen_kv=sequence_length,
                ),
            )

        with pytest.raises(ValueError, match='attention_mask must be None'):
            self.bert_model.forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                packed_seq_params=PackedSeqParams(
                    qkv_format='thd',
                    cu_seqlens_q=cu_seqlens,
                    cu_seqlens_kv=cu_seqlens,
                    max_seqlen_q=sequence_length,
                    max_seqlen_kv=sequence_length,
                ),
            )

    @pytest.mark.internal
    @pytest.mark.parametrize(
        ('token_ids', 'cu_seqlens', 'error_match'),
        [
            (
                torch.arange(4, dtype=torch.int64).repeat((2, 1)),
                torch.tensor([0, 4]),
                'dummy batch',
            ),
            (
                torch.arange(4, dtype=torch.int64).unsqueeze(0),
                None,
                'cu_seqlens_q must be provided',
            ),
            (torch.arange(4, dtype=torch.int64).unsqueeze(0), torch.tensor([1, 4]), 'start at 0'),
            (
                torch.arange(4, dtype=torch.int64).unsqueeze(0),
                torch.tensor([0, 5]),
                'must not exceed',
            ),
            (
                torch.arange(4, dtype=torch.int64).unsqueeze(0),
                torch.tensor([0, 3, 2, 4]),
                'monotonically',
            ),
        ],
    )
    def test_packed_position_ids_validate_cu_seqlens(self, token_ids, cu_seqlens, error_match):
        with pytest.raises(ValueError, match=error_match):
            self.bert_model.bert_position_ids(
                token_ids, PackedSeqParams(qkv_format='thd', cu_seqlens_q=cu_seqlens)
            )


class TestBertModelAttentionDimensions:

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(123)
        self.transformer_config = TransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            pipeline_dtype=torch.bfloat16,
            attention_backend=AttnBackend.auto,
        )
        # This should convert arbitray mask to padding mask
        self.bert_model = BertModel(
            config=self.transformer_config,
            num_tokentypes=0,
            transformer_layer_spec=get_bert_layer_with_transformer_engine_spec(),
            vocab_size=100,
            max_sequence_length=4,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

    @pytest.mark.internal
    def test_local_spec(self, mocker):
        self.bert_model.config.attention_backend = AttnBackend.local
        self.bert_model.transformer_layer_spec = bert_layer_local_spec
        attn_mask_dimensions = self.bert_model._sanity_check_attention_and_get_attn_mask_dimension()
        assert (
            attn_mask_dimensions == "b1ss"
        ), f"Expected b1ss for attn_mask_dimensions but got {attn_mask_dimensions}"

    @pytest.mark.internal
    def test_local_spec_exception(self, mocker):
        self.bert_model.config.attention_backend = AttnBackend.flash
        self.bert_model.transformer_layer_spec = bert_layer_local_spec
        with pytest.raises(Exception) as exc_info:
            self.bert_model._sanity_check_attention_and_get_attn_mask_dimension()
        assert (
            str(exc_info.value)
            == 'Expected AttnBackend to be local or auto while using mcore self attention, but found AttnBackend.flash. Set --attn-backend to local or dont use MCore SelfAttention submodule in layer specs'
        )

    @pytest.mark.internal
    def test_transformer_engine_version_1_10(self, mocker):
        submodules = get_bert_layer_with_transformer_engine_submodules()
        submodules.self_attention.params['attn_mask_type'] = AttnMaskType.arbitrary

        mocker.patch("megatron.core.utils.get_te_version", return_value=PkgVersion("1.10"))
        self.bert_model.transformer_layer_spec = ModuleSpec(
            module=TransformerLayer, submodules=submodules
        )
        attn_mask_dimensions = self.bert_model._sanity_check_attention_and_get_attn_mask_dimension()
        attn_mask_type = submodules.self_attention.params['attn_mask_type']
        assert (
            attn_mask_type == AttnMaskType.padding
        ), f"Exepcted attn mask type to be padding, but got {attn_mask_type}"
        assert (
            attn_mask_dimensions == "b11s"
        ), f"Expected b11s for attn_mask_dimensions but got {attn_mask_dimensions}"

    @pytest.mark.internal
    def test_transformer_engine_version_1_7_to_1_10_flash_attn(self, mocker):
        self.bert_model.config.attention_backend = AttnBackend.flash
        mocker.patch("megatron.core.utils.get_te_version", return_value=PkgVersion("1.8"))
        self.bert_model.transformer_layer_spec = get_bert_layer_with_transformer_engine_spec()
        attn_mask_dimensions = self.bert_model._sanity_check_attention_and_get_attn_mask_dimension()
        assert (
            attn_mask_dimensions == "b11s"
        ), f"Expected b11s for attn_mask_dimensions but got {attn_mask_dimensions}"

    @pytest.mark.internal
    @pytest.mark.flaky
    @pytest.mark.flaky_in_dev
    def test_transformer_engine_version_1_7_to_1_10_rng_error(self, mocker):
        submodules = get_bert_layer_with_transformer_engine_submodules()
        submodules.self_attention.params['attn_mask_type'] = AttnMaskType.padding
        mocker.patch("megatron.core.utils.get_te_version", return_value=PkgVersion("1.8"))
        with pytest.raises(Exception) as exc_info:
            self.bert_model = BertModel(
                config=self.transformer_config,
                num_tokentypes=0,
                transformer_layer_spec=ModuleSpec(module=TransformerLayer, submodules=submodules),
                vocab_size=100,
                max_sequence_length=4,
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            )
        assert str(exc_info.value) == (
            "Linear.__init__() got an unexpected keyword argument 'rng_tracker_name' when "
            "instantiating TERowParallelLinear when instantiating SelfAttention when "
            "instantiating TransformerLayer"
        )

    @pytest.mark.internal
    def test_transformer_engine_version_1_7_to_1_10_unfused_attention(self, mocker):
        self.bert_model.config.attention_backend = AttnBackend.unfused
        submodules = get_bert_layer_with_transformer_engine_submodules()
        submodules.self_attention.params['attn_mask_type'] = AttnMaskType.padding
        mocker.patch("megatron.core.utils.get_te_version", return_value=PkgVersion("1.8"))
        self.bert_model.transformer_layer_spec = ModuleSpec(
            module=TransformerLayer, submodules=submodules
        )
        attn_mask_dimensions = self.bert_model._sanity_check_attention_and_get_attn_mask_dimension()
        attn_mask_type = submodules.self_attention.params['attn_mask_type']
        assert (
            attn_mask_type == AttnMaskType.arbitrary
        ), f"Exepcted attn mask type to be arbitrary, but got {attn_mask_type}"
        assert (
            attn_mask_dimensions == "b1ss"
        ), f"Expected b1ss for attn_mask_dimensions but got {attn_mask_dimensions}"

    @pytest.mark.internal
    def test_transformer_engine_version_less_than_1_7(self, mocker):
        os.environ.pop('NVTE_FUSED_ATTN', None)
        os.environ.pop('NVTE_FLASH_ATTN', None)
        os.environ.pop('NVTE_UNFUSED_ATTN', None)
        self.bert_model.config.attention_backend = AttnBackend.flash
        with pytest.raises(Exception) as exc_info:
            mocker.patch("megatron.core.utils.get_te_version", return_value=PkgVersion("1.5"))
            self.bert_model = BertModel(
                config=self.transformer_config,
                num_tokentypes=0,
                transformer_layer_spec=get_bert_layer_with_transformer_engine_spec(),
                vocab_size=100,
                max_sequence_length=4,
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            )

        assert str(exc_info.value) == (
            "Flash and fused attention is not supported with transformer engine version "
            "< 1.7. Set --attention-backend to unfused or leave it to be default (auto) or upgrade transformer engine >= 1.7"
        )
