# Shared-Prefix Packed Batches

Several sequences of a packed batch can start with the same prompt. A shared-prefix batch
stores that prompt once, and the other sequences read it. The batch is an ordinary THD pack:
a `PackedSeqParams` with `qkv_format="thd"` and three more fields. Every consumer in
`megatron/core` reads the values of `seq_prefix` and `seq_prefix_len` through
`get_shared_prefix_plan` of `megatron.core.shared_prefix`. `check_shared_prefix_mtp` reads
`seq_prefix_halo` from the pack and compares it with the MTP depth. One list names the module
classes of `megatron/core` that do not handle the fields: `_classes_without_support` in
`megatron/core/shared_prefix/plan.py`. `check_shared_prefix_support` refuses a model that
holds a module of such a class, and such a module refuses the batch in its own training
forward when it is called outside a checked model. `require_flat` in
`megatron/core/packed_seq_params.py` refuses the batch at a place that takes no
shared-prefix pack at all, such as a forward with an inference context. Five model ports
under `megatron/bridge` refuse the batch too.
The other ports have no shared-prefix check of their own (see [Limits](#limits)).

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
- Call `check_shared_prefix_support(model)` of `megatron.core.shared_prefix` when the run
  is set up, on the model that will receive the packs. The check covers that model and every
  module it holds. It raises `NotImplementedError` for a module of a class that does not
  handle the fields, such as `GatedDeltaNet`, and for the settings that the modules of the
  model state in `shared_prefix_unsupported`, such as dropout and batch-invariant mode. A
  model that was not checked runs the same check on its first shared-prefix pack. A model
  such as `LLaVAModel` hands the packs on to a language model it holds. Call the check on
  that language model. The vision encoder of `LLaVAModel` does not get these packs. The
  forward of `LLaVAModel` runs the check on the language model only.
- The head covers only tokens that both sequences share. The halo repeats the tokens that
  follow the head. The model checks lengths, not tokens: the producer compares the prompts
  token by token.
- A dependent segment names an independent segment of the same pack. It cannot name another
  dependent segment.
- `cu_seqlens_q` holds the stored lengths. `cu_seqlens_q_padded`, when set, holds the slots.
  Both start at 0.
- The last slot ends at the last row of the pack, counted over all context-parallel ranks.
  Without `cu_seqlens_q_padded` the last stored segment ends there. Trailing padding stays
  inside the last slot or goes into a last independent segment.
- Above context-parallel size 1, every slot is a multiple of twice that size. The zigzag
  layout cuts a slot into that many equal chunks and gives each rank two of them.
- Keys and values are stored in the rows of the queries. RoPE rotates the keys with the
  boundaries of the queries. `cu_seqlens_kv` and `cu_seqlens_kv_padded` are not read.
- The larger of `max_seqlen_q` and `max_seqlen_kv` is at least `seq_prefix_len` plus the slot
  length, for every segment. The rotary table is sized from it.
- `total_tokens`, when set, counts the tokens of all context-parallel ranks.
- With learned absolute positions, the `position_ids` of a dependent segment start at its
  `seq_prefix_len`. Rotary positions come from the plan.
- A head row is stored once, so a loss term on it counts once, not once per sequence that
  reads it. In a loss of your own, mask the head rows out or weight every row with
  `read_counts` of the plan. The MTP loss of the model weights its rows itself.
- A `loss_mask` has the same value on a token of the head or of the halo in every sequence
  that shares it. For a head row the pack holds only the value of the independent segment.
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
its pack is derived on every call, and each derivation reads the layout tensors back from
the device. A plan derived in inference mode holds inference tensors, which a backward cannot
save. It is derived again outside inference mode.

| Plan field | Content |
| --- | --- |
| `q_index` | The stored rows of every segment, in the unsharded, padded token order. |
| `kv_index` | For each segment, the rows of its head and then its own rows. |
| `read_counts` | For each row of the padded layout, the number of segments that read it. A head row counts the dependent segments that read it too. A pad row has 0. |
| `cu_seqlens_q`, `cu_seqlens_kv`, `max_seqlen_q`, `max_seqlen_kv` | The segment boundaries of the gathered attention call. |
| `start_positions` | The first position of each segment: its `seq_prefix_len`. |
| `num_rows`, `num_positions` | The rows the padded layout spans, and the positions the segments reach. |
| `slot_multiple` | The greatest common divisor of the slot lengths. |
| `forks` | What Mamba and the gated delta product read. A fork is a head with the dependent segments that continue it. `by_head` holds one fork per head: its first row and its length, the rows of its dependent segments as one line per segment (`rows`, with `real` False after the end of a shorter segment), and the stored entries of those lines (`stored`) with the rows there (`own`). `head_rows` and `head_cu_seqlens` hold the rows of every head, fork after fork, and their boundaries. `dependent_rows`, `dependent_segments` and `dependent_forks` hold, for every dependent segment in the order of the forks, its stored rows, its segment index and the index of its fork. |

Rank-major order is the row order of a tensor after the all-to-all from context-parallel to
head-parallel: the rows of context-parallel rank 0, then those of rank 1, and so on.
`get_rank_major_rows(plan, packed_seq_params, cp_size)` returns `q_index`, `kv_index` and
`read_counts` for a tensor in that order. They are derived once per plan and context-parallel
size. The rows of rank `r` are the `r`-th of `cp_size` equal parts of that `read_counts`.

The gathered attention call and the row weights of the MTP loss take their rows from the
plan. The first consumer of a pack derives the plan. Above context-parallel size 1, the
first call of `get_rank_major_rows` for a plan and a size derives the rank-major rows. After
that, while the plan stays cached, no code of `megatron/core` derives an index or reads a
value back from the device for them. Unfused RoPE derives the position of each row on every
call, as it does for every THD pack, and adds the start position of its segment. Under
context parallelism the MTP roll reads two values back from the device per roll, as it does
for every THD pack.

## What each consumer does

| Consumer | What it does with the plan |
| --- | --- |
| Attention | It makes one call to the existing Transformer Engine THD kernel. The queries are `q_index`. The keys and values are `kv_index`, so a segment sees its head and then its own rows. The mask type is `AttnMaskType.padding_causal_bottom_right`. The output is copied back to the rows of the pack. The call needs Transformer Engine 2.15 or later. |
| RoPE | The positions of a segment start at its `seq_prefix_len`. `apply_rotary_pos_emb` takes them as `start_positions`, unfused or fused. The fused path needs Transformer Engine 2.10 or later. |
| Context parallelism | Segments are sharded as sequences are, in the zigzag layout. Attention runs head-parallel, with four all-to-alls in the forward of a layer. Three of them, one each for the queries, the keys and the values, give each rank every token for its share of the heads, in rank-major order. The gathered call reads its rows through `get_rank_major_rows`. The fourth all-to-all returns the output. The backward runs one all-to-all for each of the four. |
| Mamba | The stock convolution and scan kernels run, and every segment starts from an empty state. `causal_conv1d_shared_prefix` then recomputes the first `d_conv - 1` outputs of a dependent segment behind the last inputs of its head. `_shared_prefix_scan` adds the state at the end of the head to every row of the dependent segment, decayed over the tokens up to that row. Both corrections take their rows from `forks` and read no value back from the device. A pack without a dependent segment has no fork and takes the fused kernel. |
| Gated delta product | It applies the same convolution correction. `_shared_prefix_states` scans the heads as a pack of their own: the rows are `head_rows` and the boundaries are `head_cu_seqlens`. The end state of a head is the initial state of its dependent segments, placed with `dependent_segments` and `dependent_forks`. The scan of the heads is a second call of the `flash-linear-attention` kernel in every layer. That kernel reads values back from the device in every call, as it does for a flat pack. |
| MTP | Inputs and labels roll inside each segment at context-parallel size 1 and inside each slot above it, as in any pack. The pad rows are the rows with `read_counts` 0. The loss sets its mask to 0 on them before the first roll of the mask. This holds for the default mask and for a `loss_mask` of the caller. The tensor of the caller is not written. Every roll of the mask carries the zero on, so no row takes a pad row as a target, at any context-parallel size. Above size 1, without a `loss_mask` that is 0 on its pad rows, the last rows of a sequence of a flat pack take the pad rows of its slot as targets. The loss weights a row by `read_counts` at every depth and in both token counts, so a head row counts once per segment that reads it, as in the flat pack. A pad row weighs 0. The acceptance counts are weighted in the same way. `check_shared_prefix_mtp` checks the halo in `GPTModel`, `HybridModel` and `MultiTokenPredictionLayer`. |
| MoE router | Routing is per row and does not change. Every statistic that sums over tokens weights a row by `read_counts`, the number of segments that read it. These are the load-balancing losses, the z-loss, the token counts of the expert bias, the margin histogram of quantile balancing with the `global_batch` estimator, and their logged values. A pad row weighs 0. In logit space (`moe_router_qb_bias_space`) the pooled logit range of a shared-prefix pack skips pad rows too. A flat pack counts its pad rows unless the caller passes a padding mask, which quantile balancing does not take on a flat pack. With `moe_router_fusion` the fused kernel routes a shared-prefix pack and the histogram is added outside it. |

In the backward of attention, a head row gets one key gradient and one value gradient from
every segment that reads it. Attention sums them in fp32 and casts the sum once to the dtype of
the keys and values. A sum that runs in bf16 drops its small terms: 512 terms of 1 give 256.
For the state at the end of a head, `_shared_prefix_scan` and `_shared_prefix_states` read a
head row once for every fork whose head holds it. An independent segment has several forks
when its dependent segments continue it at several head lengths. Both functions sum the
gradients of these reads in fp32 too.

## What is refused

In `megatron/core`, a consumer or a setting without support raises `NotImplementedError`. A
pack or an input that does not fit raises `ValueError`.

`check_shared_prefix_support` raises for the entries that a module states in
`shared_prefix_unsupported`: the model settings of the row "Whole model", the core attention
module and the attention settings of the row "Attention", the contiguous layout settings, and
the dropout that a module holds. Where another module states entries, its row of the table
says so. The dropout of a LoRA adapter is the exception: no module states it, and the check
reads it from the adapter. A model that no producer checked runs the check on its first
shared-prefix pack.
No module states that its class does not handle the fields. The check raises for every
module of a class of the list `_classes_without_support`, or of a subclass, and names the
class of the module. The list holds `GatedDeltaNet`, `GatedDeltaNet2`, `KimiDeltaAttention`,
`MultiLatentAttention`, `AbsorbedMLASelfAttention`, `DSAIndexer`, `CompressedSparseAttention`
and `DSv4HybridAttention`.
The check raises wherever the checked model holds such a module, also inside a custom hybrid
layer that sets `supports_shared_prefix`. Such a module also refuses the pack in its own
training forward, for a call outside a checked model: it calls
`ensure_shared_prefix_support` on itself, which raises while its class is in the list, or
`validate_packed_inputs`, which calls `require_flat`. A new module class of `megatron/core`
that reads the boundaries of a pack without the fields goes into the list and calls
`ensure_shared_prefix_support` on itself in its forward.
Only the forward sees the other entries, and it raises for them on every pack: a pack or an
input that does not fit; an attention mask, an attention bias or a mask type; a
cross-attention layer that gets the pack; a core-attention variant with extra inputs; an
attention class with a forward of its own that calls `_run_core_attention` or
`_checkpointed_attention_forward`; the head counts and the softmax type at the
context-parallel size of the batch; above context-parallel size 1, a pack with
`cp_partition_mode="contiguous"`, a pack without `cp_partition_mode` in a `HybridStack` with
a contiguous `boundary_layout`, and a module whose layout differs from the layout of its
input; chunkwise context parallelism and a convolution state in the gated delta product
mixer; `tokens_per_sample` on a pack that reaches an MoE router; a CUDA graph capture or
warm-up pass; an inference context; a `decoder_input` with MTP; and the entries of the row
"Consumers that do not handle the fields" that are not classes of the list, except
`finalize_packed_seq_params`, which raises where a producer calls it, when it prepares
the batch.

| Where | Refused |
| --- | --- |
| Attention | An attention mask or bias. A mask type that is not causal. Cross attention. A core attention module that does not set `supports_shared_prefix`, such as `DotProductAttention`. A subclass of `TEDotProductAttention` with a forward of its own. Attention dropout. Sliding-window attention. FP8 attention. `qk_clip` and `log_max_attention_logit`. Logit softcapping. Multimodal RoPE. Core-attention variants with extra inputs. An attention class with a forward of its own that calls `_run_core_attention` or `_checkpointed_attention_forward`. A tensor whose row count differs from the rows of the layout, before RoPE runs. |
| RoPE | A rotary table shorter than the positions that are read: `num_positions` with fused RoPE, the largest `seq_prefix_len` plus stored length without it. A frequency table whose row count is not the larger of `max_seqlen_q` and `max_seqlen_kv`; a longer table holds one row per packed token. |
| Context parallelism | `attention_cp_layout="contiguous"`, at every context-parallel size. Above size 1: `linear_attention_cp_layout="contiguous"`, `global_cp_layout="contiguous"` or a pack with `cp_partition_mode="contiguous"`; a pack without `cp_partition_mode` in a `HybridStack` with a contiguous `boundary_layout`; a module whose layout differs from the layout of its input (`prepare_module_cp_input`); a slot that is not a multiple of twice the size; a size that does not divide the attention heads per tensor-parallel rank; key-value heads per rank that neither divide the size nor are divisible by it; a `softmax_type` other than `vanilla`. |
| Mamba | The cuDNN backend, and any other scan module whose `supports_shared_prefix` is False. The mixer states it in `shared_prefix_unsupported`, so `check_shared_prefix_support` raises for it. For a scan module of a class that does not declare `supports_shared_prefix`, that check raises `AttributeError`. An inference context. A CUDA graph capture or warm-up pass. Before the layout conversion of the mixer: a tensor whose row count differs from the rows of the layout, and above context-parallel size 1 a slot that is not a multiple of twice the size. |
| Gated delta product | The cuDNN backend, which is the default: a shared-prefix pack needs `gdp_backend="fla"`. The mixer states it in `shared_prefix_unsupported`, so `check_shared_prefix_support` raises for it. `batch_invariant_mode`: the mixer states it too, and its forward refuses the pack in front of the batch-invariant mixer, which reads a pack by its boundaries only. Chunkwise context parallelism, in the forward of the mixer. This mode requires `linear_attention_cp_layout="contiguous"`, so a model in this mode is also refused by that entry of the row "Context parallelism". A forward that carries a convolution state. An inference context. A CUDA graph capture or warm-up pass. Before the layout conversion of the mixer: a tensor whose row count differs from the rows of the layout, and above context-parallel size 1 a slot that is not a multiple of twice the size. |
| Whole model | A halo below the MTP depth plus one. Hidden dropout in the model config or in a layer of the stack. MTP hidden-state mixing (`mtp_hsm`). `batch_invariant_mode`. A CUDA graph capture or warm-up pass that holds a shared-prefix pack. An inference context. |
| MoE router | Sinkhorn routing. Quantile balancing with the `micro_batch` estimator. `moe_expert_capacity_factor`. `moe_expert_rank_capacity_factor`. `moe_input_jitter_eps`. `moe_router_force_load_balancing`. `moe_router_force_biased`. `mlp_chunks_for_training` above 1. The router states these settings in `shared_prefix_unsupported`. Its forward reads `moe_expert_capacity_factor` again on every pack, because `set_decode_expert_padding` writes it between forwards. Only its forward sees the rest: `tokens_per_sample` on the pack; the contiguous context-parallel layout above context-parallel size 1; a CUDA graph capture or warm-up pass; a tensor whose row count differs from the rows of the layout. |
| megatron/rl | At launch: `--rl-training-cuda-graphs`, `--cuda-graph-impl full_iteration`, local CUDA graphs of the MoE router, `global_aux_loss`, and everything that `check_shared_prefix_support` refuses on the model. |
| Consumers that do not handle the fields | `GatedDeltaNet`, `GatedDeltaNet2` and `KimiDeltaAttention`. `MultiLatentAttention` and `AbsorbedMLASelfAttention`. The `DSAIndexer` of `DSAttention`. `DSv4HybridAttention` and `CompressedSparseAttention`. A custom hybrid layer that does not set `supports_shared_prefix`. A transformer layer under Transformer Engine CUDA graphs, at every replay. An MoE layer with partial CUDA graphs (`moe_router`, `moe_preprocess`). The LLaVA truncation of a pack. `finalize_packed_seq_params`, where it builds `cp_layout_views`: above context-parallel size 1, for a pack that has none. A `cp_batch` whose pack has no shared prefixes, next to a `packed_seq_params` that has them. The same for the `packed_seq_params_by_layout` of a `HybridStack`, when the stack takes its pack from it. |
| Dropout that a module holds | Attention dropout that a layer spec passes to the core attention module while the config has none. Hidden dropout that a layer spec passes to a transformer layer of the model or of the MTP block. The dropout of a LoRA adapter (`LoRAConfig.dropout`). An adapter of `megatron/core/transformer/peft` is not a `MegatronModule`, so `check_shared_prefix_support` reads the dropout of every `AdapterWrapper` that the model holds. |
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
  therefore runs at launch. It calls `check_shared_prefix_support` on every model chunk. It
  also refuses local CUDA graphs of the MoE router and `global_aux_loss`. It raises one
  `ValueError` that names the option and gives every reason.
- `megatron/rl` passes no loss mask to the model, with and without the option, so the MTP
  loss counts prompt tokens and generated tokens alike. In a bin with the fields a prompt row
  counts once per sequence that reads it. Every term whose row and target are real tokens
  then equals the term of the bin that stores every sequence whole.
- A bin ends in a segment of pad tokens. The router and the MTP loss count its rows, in a
  bin with the fields and in a bin without them.
- Under context parallelism the packer pads every sequence to a slot. In a bin with the
  fields the pad rows of the slots weigh 0 in the router statistics and in the MTP loss, and
  no row takes one as an MTP target. In a bin without the fields the router and the MTP loss
  count the pad rows of the slots, as they do without the option: `megatron/rl` passes no
  padding mask.
- `global_aux_loss` reduces over the data-parallel ranks. A bin without the fields takes its
  rows times the ranks as the token count of the step. A bin with the fields takes the
  tokens of the ranks. `check_share_prefixes_model` therefore refuses this loss at launch.
- With the option, `actual_toks/s`, `packing_eff` and `avg_seq_len` of the training log count
  stored tokens. A dependent segment counts without its head.

## Limits

- Sharing has one level, inside one pack.
- The model does not compare the tokens of a dependent segment with those of its head.
- A shared-prefix batch does not run with an inference context, CUDA graphs, dropout or
  batch-invariant mode.
- The model cannot refuse a CUDA graph that was captured on flat packs. The replay of a
  full-iteration graph runs no check and computes a later shared-prefix pack as a flat pack.
  The producer refuses this combination.
- `check_shared_prefix_mtp` runs in `GPTModel`, `HybridModel` and `MultiTokenPredictionLayer`.
  The same three state batch-invariant mode in `shared_prefix_unsupported`. A layer that is
  called outside them runs only its own checks. These do not include the halo. They include
  batch-invariant mode only where a gated delta product mixer states it.
- On a shared-prefix pack, the forward of `GPTModel`, `HybridModel`, a stack, an attention
  layer, a Mamba mixer, a gated delta product mixer, an MoE router or an MTP block runs
  `check_shared_prefix_support` on that module, until the check passes. An MTP layer runs
  the check in `_shift_and_embed`. An MTP block calls that method of its layers when it gets
  no `decoder_input`. Once the check of a module has passed, that module
  skips it, also when a setting changes later. The forward does not check the
  hidden dropout of a layer that is put into a stack after the stack passed. A direct call
  of `check_shared_prefix_support` reads the settings every time. After such a change, call
  it again on the model that receives the packs. If that call raises, the forward of that
  model runs the check again.
- While `InferenceMode` is active, the forward of `InferenceTopKRouter` does not read the
  pack. It routes each row and sums no statistic over tokens. It runs neither the set-up
  check nor the checks of the row "MoE router".
- Flextron (`megatron/elastification`) refuses a shared-prefix batch through `require_flat`
  in two places. The forward that it installs on a model hands no pack to the model, so it
  refuses a `packed_seq_params` with shared prefixes at its entry. It does not read a
  `cp_batch`. The wrapper that expert elasticity puts around the `routing` method of a
  `TopKRouter` refuses one while it holds elasticity parameters: its soft mask routes
  without the pack, and no test runs its hard mask on such a batch. The set-up check
  reports neither refusal. The other Flextron hooks have no shared-prefix check of their
  own. No test runs a shared-prefix batch through Flextron.
- `check_shared_prefix_support` does not look at CUDA graphs. Whether a graph runs in the
  training forward is a setting of the producer.
- `check_shared_prefix_support` judges `linear_attention_cp_layout="contiguous"` and
  `global_cp_layout="contiguous"` at the context-parallel size of the config. It refuses
  such a model also when every pack carries size 1. A pack that carries a larger size is
  refused in the forward.
- Five model ports under `megatron/bridge` refuse every shared-prefix batch. Inkling 2
  refuses it in its attention and in the short convolution of its MoE layer. Kimi K3 refuses
  it in its KDA layers through `require_flat` and in its MLA layers through
  `TEDotProductAttention`. Beam refuses it in every attention layer: its core attention
  module has a forward of its own, which scales the queries of SSMax layers by position.
  DeepSeek-V4.1 refuses it at the entry of its stack.
  Qwen4-Exp refuses it at the entry of its model and of its sparse attention. The other model
  ports have no shared-prefix check of their own. Only the checks of the `megatron/core`
  modules that receive the pack run for them. No test runs a shared-prefix batch through a
  model port.
- A Mamba layer runs a shared-prefix pack that holds a dependent segment on the unfused
  convolution and scan, not on the fused `mamba_split_conv1d_scan_combined` that a flat pack
  takes. It calls `causal_conv1d_fn`, recomputes the first convolution outputs of the
  dependent segments, calls `mamba_chunk_scan_combined` on the result, and then adds the
  state at the end of each head to the output rows of its dependent segments. Both
  corrections run once per head. This path keeps more activations for the backward and
  launches more kernels per layer. Its cost is not measured. A fused path needs a change in
  `mamba-ssm`.
- A shared-prefix pack and its flat pack sum in a different order. Their results agree to
  rounding, not bit for bit.
- An MoE router behind a Mamba layer gets inputs that agree with the flat pack to rounding
  only. No test has a router behind a Mamba layer.
- In a run with bf16 parameters at context-parallel size 2, the expert counts of an MoE router
  behind an attention layer differed from those of the flat pack. No test has a router behind
  an attention layer above context-parallel size 1.
- No test runs a model with pipeline parallelism above 1, a `local_cp_size` that differs from
  the context-parallel size of the model, fine-grained activation offloading or the flex token
  dispatcher. The flex dispatcher with the NCCL-EP backend is the default of an MoE model
  whose expert tensor-parallel size times its expert-parallel size is above 1. The
  shared-prefix tests that build a model with an MoE layer set
  `moe_token_dispatcher_type="alltoall"`. No test runs a shared-prefix pack through a schedule
  plan (`GPTModel.build_schedule_plan`, `HybridModel.build_schedule_plan`) or a pack that is
  all padding.
