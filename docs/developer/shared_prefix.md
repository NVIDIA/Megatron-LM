# Shared-Prefix Packed Batches

Several sequences of a packed batch can start with the same prompt. A shared-prefix batch
stores that prompt once, and the other sequences read it. The batch is an ordinary THD pack:
a `PackedSeqParams` with `qkv_format="thd"` and three more fields. Every consumer in
`megatron/core` reads the fields through `get_shared_prefix_plan` in
`megatron/core/shared_prefix.py`. A consumer in `megatron/core` that does not handle them
refuses the batch through `require_flat` in `megatron/core/packed_seq_params.py`. The model
ports under `megatron/bridge` have no shared-prefix check of their own (see [Limits](#limits)).

## The three fields

A segment is one sequence of the pack: one interval of `cu_seqlens_q`. An independent segment
is stored whole. A dependent segment continues the prompt of an independent segment of the
same pack. The head is the leading part of the independent segment that the dependent segment
reuses. The halo is the prompt tokens that follow the head. A dependent segment stores the
halo and then its own tokens. The flat pack is the pack of the same sequences without the
fields.

| Field | Type | Value |
| --- | --- | --- |
| `seq_prefix` | integer tensor, one entry per segment | `-1` for an independent segment. For a dependent segment, the index of the independent segment that holds its prompt. |
| `seq_prefix_len` | integer tensor, one entry per segment | `0` for an independent segment. For a dependent segment, the length of its head. |
| `seq_prefix_halo` | integer, at least 1 | The length of the halo. It is at least the MTP depth plus one. |

Example: a prompt of 10 tokens, two completions `A` and `B`, and a halo of 1.

| Segment | Stored tokens | `seq_prefix` | `seq_prefix_len` | First position |
| --- | --- | --- | --- | --- |
| 0 | prompt tokens 0 to 9, then `A` | `-1` | `0` | 0 |
| 1 | prompt token 9, then `B` | `0` | `9` | 9 |

Segment 1 reads prompt tokens 0 to 8 from the rows of segment 0. With MTP depth `d` the halo
is `d + 1`. Every head row then takes its MTP inputs and labels from prompt tokens only.

## What a producer sets

The producer is the code that builds the pack.

- Set the fields only on a pack that holds a dependent segment. A pack that sets them without
  one still takes the gathered attention call, and every consumer of `megatron/core` that
  refuses shared prefixes refuses it.
- With CUDA graphs in the training forward, refuse shared prefixes when the run is set up.
  The model refuses a capture only when the captured batch is a shared-prefix pack. A graph
  of the whole iteration (`FullCudaGraphWrapper`) that was captured on flat packs replays the
  flat computation for every later pack, and no check runs.
- Build the model without hidden dropout, attention dropout and batch-invariant mode. The
  first shared-prefix pack is refused otherwise.
- The head covers only tokens that both sequences share. The halo repeats the tokens that
  follow the head. The model checks lengths, not tokens: the producer compares the prompts
  token by token.
- A dependent segment names an independent segment of the same pack. It cannot name another
  dependent segment.
- `cu_seqlens_q` holds the stored lengths. `cu_seqlens_q_padded`, when set, holds the slots.
- The last slot ends at the last row of the pack, counted over all context-parallel ranks.
  Without `cu_seqlens_q_padded` the last stored segment ends there. Trailing padding stays
  inside the last slot or goes into a last independent segment.
- Keys and values are stored in the rows of the queries. RoPE rotates the keys with the
  boundaries of the queries. `cu_seqlens_kv` and `cu_seqlens_kv_padded` are not read.
- The larger of `max_seqlen_q` and `max_seqlen_kv` is at least `seq_prefix_len` plus the slot
  length, for every segment. The rotary table is sized from it.
- `total_tokens`, when set, counts the tokens of all context-parallel ranks.
- With learned absolute positions, the `position_ids` of a dependent segment start at its
  `seq_prefix_len`. Rotary positions come from the plan.
- A head row is stored once, so a loss term on it counts once, not once per sequence that
  reads it. Mask the head rows out of the loss or weight them. A training forward with MTP
  requires `loss_mask` for this reason. The mask is 0 on every target of a head row.
- With `global_aux_loss`, give every rank of a step a shared-prefix pack, or give every rank
  a padding mask. This loss reduces over the data-parallel ranks. A flat pack without a
  padding mask takes its rows times the ranks as the token count. A shared-prefix pack
  takes the tokens of the ranks.

## The plan

`get_shared_prefix_plan(packed_seq_params)` derives the plan on the host and checks the
fields. An inconsistent pack raises `ValueError`. The plan is cached on the pack in
`seq_prefix_cache`. It is derived and checked again when `cu_seqlens_q`,
`cu_seqlens_q_padded`, `seq_prefix` or `seq_prefix_len` was written in place or set to
another tensor, and when `seq_prefix_halo` or `total_tokens` changed. A copy of the pack
derives its own plan: `dataclasses.replace`, `copy.copy`, `copy.deepcopy` and a pickle do not
carry the cached plan.

An in-place write is seen through the version counter of the tensor. A write that leaves this
counter unchanged is not seen: a write through `tensor.data`, through a NumPy or DLPack view,
or through another tensor that shares the storage without being a view. Build a new pack
after such a write. A tensor created in inference mode has no version counter, so the plan of
its pack is derived on every call. A plan derived in inference mode holds inference tensors,
which a backward cannot save. It is derived again outside inference mode.

| Plan field | Content |
| --- | --- |
| `q_index` | The stored rows of every segment, in the unsharded, padded token order. |
| `kv_index` | For each segment, the rows of its head and then its own rows. |
| `cu_seqlens_q`, `cu_seqlens_kv`, `max_seqlen_q`, `max_seqlen_kv` | The segment boundaries of the gathered attention call. |
| `start_positions` | The first position of each segment: its `seq_prefix_len`. |
| `num_rows`, `num_positions` | The rows the padded layout spans, and the positions the segments reach. |
| `forks` | Per head: its first row, its length, and the rows of the dependent segments that continue it. |

## What each consumer does

| Consumer | What it does with the plan |
| --- | --- |
| Attention | It makes one call to the existing Transformer Engine THD kernel. The queries are `q_index`. The keys and values are `kv_index`, so a segment sees its head and then its own rows. The mask type is `AttnMaskType.padding_causal_bottom_right`. The output is copied back to the rows of the pack. The call needs Transformer Engine 2.15 or later. |
| RoPE | The positions of a segment start at its `seq_prefix_len`. `apply_rotary_pos_emb` takes them as `start_positions`, unfused or fused. The fused path needs Transformer Engine 2.10 or later. |
| Context parallelism | Segments are sharded as sequences are, in the zigzag layout. Attention runs head-parallel. An all-to-all gives each rank every token for its share of the heads. The gathered call runs. A second all-to-all returns the output. |
| Mamba | The stock convolution and scan kernels run, and every segment starts from an empty state. `causal_conv1d_shared_prefix` then recomputes the first `d_conv - 1` outputs of a dependent segment behind the last inputs of its head. `_shared_prefix_scan` adds the state at the end of the head to every row of the dependent segment, decayed over the tokens up to that row. |
| Gated delta product | It applies the same convolution correction. `_shared_prefix_states` scans each head as a sequence of its own. The end state is the initial state of the dependent segments. |
| MTP | It runs on the pack as on any pack: inputs and labels roll inside each segment. `check_shared_prefix_mtp` checks the halo and the model settings in `GPTModel`, `HybridModel` and `MultiTokenPredictionLayer`. |
| MoE router | Routing is per row and does not change. Every statistic that sums over tokens weights a row by the number of segments that read it. These are the load-balancing losses, the z-loss, the token counts of the expert bias, and their logged values. A pad row weighs 0. A flat pack counts its pad rows unless the caller passes a padding mask. |

In the backward of attention, a head row gets one key gradient and one value gradient from
every segment that reads it. Attention sums them in fp32 and casts the sum once to the dtype of
the keys and values. A sum that runs in bf16 drops its small terms: 512 terms of 1 give 256.

## What is refused

In `megatron/core`, a consumer or a setting without support raises `NotImplementedError`. A
pack or an input that does not fit raises `ValueError`.

| Where | Refused |
| --- | --- |
| Attention | An attention mask or bias. A mask type that is not causal. Cross attention. A core attention module that does not set `supports_shared_prefix`, such as `DotProductAttention`. Attention dropout. Sliding-window attention. FP8 attention. `qk_clip` and `log_max_attention_logit`. Logit softcapping. Multimodal RoPE. Core-attention variants with extra inputs. An attention class with a forward of its own that calls `_run_core_attention` or `_checkpointed_attention_forward`. A tensor whose row count differs from the rows of the layout, before RoPE runs. |
| RoPE | A rotary table shorter than the positions that are read: `num_positions` with fused RoPE, the largest `seq_prefix_len` plus stored length without it. A frequency table with one row per packed token. |
| Context parallelism | `attention_cp_layout="contiguous"`, at every context-parallel size. Above size 1: `linear_cp_layout="contiguous"`; a size that does not divide the attention heads per tensor-parallel rank; key-value heads per rank that neither divide the size nor are divisible by it; a `softmax_type` other than `vanilla`. |
| Mamba | The cuDNN backend, and any other scan module that does not set `supports_shared_prefix`. An inference context. A CUDA graph capture or warm-up pass. |
| Gated delta product | Chunkwise context parallelism. The cuDNN backend, which is the default: a shared-prefix pack needs `gdp_backend="fla"`. A forward that carries a convolution state. An inference context. A CUDA graph capture or warm-up pass. |
| Whole model | A halo below the MTP depth plus one. Hidden dropout in the model config or in a layer of the stack. MTP hidden-state mixing (`mtp_hsm`). `batch_invariant_mode`. A CUDA graph capture or warm-up pass that holds a shared-prefix pack. An inference context. An MTP loss with gradients and without `loss_mask`. |
| MoE router | Sinkhorn and quantile-balancing routing. `moe_expert_capacity_factor`. `moe_expert_rank_capacity_factor`. `moe_input_jitter_eps`. `moe_router_force_load_balancing`. `moe_router_force_biased`. `mlp_chunks_for_training` above 1. `tokens_per_sample` on the pack. The contiguous context-parallel layout above context-parallel size 1. A CUDA graph capture or warm-up pass. |
| megatron/rl | At launch: `--rl-training-cuda-graphs`, `--cuda-graph-impl full_iteration`, local CUDA graphs of the MoE router, hidden dropout, attention dropout, batch-invariant mode, the cuDNN Mamba backend, the cuDNN backend of a model with gated delta product layers and `global_aux_loss`. |
| Consumers that do not handle the fields | `GatedDeltaNet`, `GatedDeltaNet2` and `KimiDeltaAttention`. Multi-latent attention and `AbsorbedMLASelfAttention`. `DSAttention` and the packed DSv4 and CSA attention. A custom hybrid layer that does not set `supports_shared_prefix`. A transformer layer under Transformer Engine CUDA graphs, at every replay. An MoE layer with partial CUDA graphs (`moe_router`, `moe_preprocess`). The LLaVA truncation of a pack. |
| Dropout that a module holds | Attention dropout that a layer spec passes to the core attention module while the config has none. Hidden dropout set on a layer of the MTP block. Hidden dropout set on a layer of the model, at the entry of the schedule plan (`GPTModel.build_schedule_plan`). No test runs a shared-prefix pack through a schedule plan. |
| MTP on precomputed embeddings | A `decoder_input` that `HybridModel` gets while its MTP runs, or that `MultiTokenPredictionBlock` gets. An MTP layer fills a zero row of these embeddings with the mean of the rows a rank stores, and a head row is stored once. |

## The megatron/rl packer

`--rl-sequence-packing-share-prefixes` makes the sequence packer of `megatron/rl` a producer.
It needs `--rl-use-sequence-packing`.

- A prompt is the tokens before the first generated token.
- `find_shared_prefixes` groups the sequences by the tokens of their prompts.
- In each bin, the first sequence with a prompt is stored whole. The other sequences with
  that prompt keep their halo and their own tokens.
- The halo is the MTP depth of the model plus one.
- A bin gets the fields only when it holds a dependent segment.
- A CUDA graph captured on a bin without the fields would replay the flat computation on a
  later bin. `RLConfig.validate_run` therefore stops the run at launch with
  `--rl-training-cuda-graphs` or `--cuda-graph-impl full_iteration`.
- The first bin with the fields comes after the first rollouts. `check_share_prefixes_model`
  therefore refuses at launch the model settings that such a bin does not support.
- The loss mask is 0 on prompt tokens. With the option the training forward of `train_rl.py`
  gives it to `get_logprobs`, which passes it to the model for the MTP loss. The MTP loss
  then counts generated tokens only. Without the option the MTP loss counts every token of
  a bin. For a model with MTP the two settings therefore train different MTP objectives.
- Under context parallelism the packer pads every sequence to a slot. In a bin with the
  fields the pad rows weigh 0 in the router statistics. In a bin without them the router
  counts the pad rows, as it does without the option: `megatron/rl` passes no padding mask.
- `global_aux_loss` reduces over the data-parallel ranks. A bin without the fields takes its
  rows times the ranks as the token count of the step. A bin with the fields takes the
  tokens of the ranks. `check_share_prefixes_model` therefore refuses this loss at launch.

## Limits

- Sharing has one level, inside one pack.
- The model does not compare the tokens of a dependent segment with those of its head.
- A shared-prefix batch does not run with an inference context, CUDA graphs, dropout or
  batch-invariant mode.
- The model cannot refuse a CUDA graph that was captured on flat packs. The replay of a
  full-iteration graph runs no check and computes a later shared-prefix pack as a flat pack.
  The producer refuses this combination.
- `check_shared_prefix_mtp` runs in `GPTModel`, `HybridModel` and `MultiTokenPredictionLayer`.
  A layer that is called outside them runs only its own checks. These do not include the
  halo and batch-invariant mode.
- The model ports under `megatron/bridge` have no shared-prefix check of their own. A check
  of `megatron/core` runs for them only in a core module that receives the pack. The attention
  of Inkling 2 and the KDA layers of Kimi K3 do not derive from the core attention and read
  only the segment boundaries of a pack, and both ports call their MoE layer without the pack.
  Inkling 2, and a Kimi K3 stack whose attention layers are all KDA, can therefore compute a
  shared-prefix batch as a flat pack, with no error. A Beam layer with SSMax refuses a batch
  with a dependent segment through its own check on packed sequences. It does not refuse a
  pack that sets the fields without a dependent segment, and above context-parallel size 1 it
  scales the queries of such a pack with wrong positions.
- A shared-prefix pack and its flat pack sum in a different order. Their results agree to
  rounding, not bit for bit.
- An MoE router behind a Mamba layer gets inputs that agree with the flat pack to rounding
  only. A token with two nearly tied router scores can then go to another expert.
- No test runs a model with pipeline parallelism above 1, dynamic context parallelism
  (`local_cp_size`), fine-grained activation offloading or the HybridEP dispatcher.
