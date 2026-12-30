# Balanced DSv4 context-parallel indexer

The ratio-4 CSA indexer distributes each padded sequence over twice the CP
size. Rank r scores its head chunk and the mirrored tail chunk, then returns
the selected compressed-key IDs to contiguous query ownership. Every padded
sequence must be divisible by 2 * CP. Eager ineligible packs retain the ordinary
CP path; graph-dynamic packs must satisfy the fixed-capacity route contract.

## Batch metadata

Training entrypoints call prepare_packed_seq_params once after constructing
the microbatch's PackedSeqParams. This shared training helper finalizes generic
CP partition routes and conditionally prepares the balanced indexer layout.
The feature-specific dependency belongs in this helper, rather than in the
GPT or Hybrid entrypoint.

Middle pipeline stages pass their physical capacity explicitly when they
receive raw sequence boundaries. Dynamic packed graphs otherwise derive their
capacity from max_seqlen_per_dp_cp_rank * context_parallel_size. Host reads and
route construction happen before capture.

The graph input ABI remains two tensor owners: aligned int32 layout metadata
and an int64 route. Replay refreshes their values for the current pack without
changing tensor shapes or communication split sizes.

## Projection and scoring precision

Selection Q normally uses the existing TE projection, including the effective
per-layer training/evaluation override. MXFP8, current scaling, and block
scaling therefore retain their configured precision.

Delayed scaling needs a distinct selection path because extra head/tail
forwards would update the same Linear's amax history. Selection uses a
stateless nonquantized projection with the shared, ready parameter; FP8-only
weights are dequantized through the existing utility. The ordinary local Q
projection still executes once in no-grad checkpoint forwards to record the
metadata needed by recompute. The selection helper never rewrites TE's cached
FP8 state or contributes parameter gradients.

Both balanced calls use the existing compact scorer and configured
dsa_indexer_precision. Compact K padding is built once because the two halves
have identical segment lengths; their RoPE positions and causal offsets differ.
The stateless projection waits for parameter publication before reading shared
weights or bias, and normalizes TE's empty disabled-bias tensor to `None`.

Head and tail retain separate warmed-up workspace slots on their CSA module.
Candidate/output scratch follows the existing capture-pool allocation model.
Existing fused row-limit guards remain in force.

## Returning sparse-loss predictions

The balanced helper returns (topk_indices, logical_layout, compact_predict).
Sparse-loss training consumes the compact prediction just as ordinary CP does,
instead of recomputing a BF16 prediction for keys selected by an MXFP8 scorer.

When present, FP32 softmax values are bit-reinterpreted as int32 and appended
to the index columns of each row. The existing combine route permutes both
parts together and restores contiguous tensors on the source rank. This adds
payload bytes but no collectives: the dynamic route still uses two dispatch
and two combine all-to-alls. Calls without a compact prediction keep the
index-only payload.

## Validation

Coverage includes eligible multi-sequence CP2/CP4 versus CP1 output, indexer
loss and full gradients; actual selection precision and delayed amax across
recompute; and isolated dynamic-pack graph replay for BF16 and MXFP8.
Batch-entrypoint tests exercise the shared metadata helper with normalized
configuration and verify explicit CP-group propagation, attention-eager graph
scopes, legacy Hybrid THD construction, and unpacked SBHD behavior.

The E2E comparison uses the standard Hybrid entrypoint with mixed-length THD
packs, MXFP8, and TE attention partial graphs. Its two arms differ only in
dsa_cp_balance_indexer. Full recompute is covered at module level because dev
does not support full recompute inside TE partial graphs.

## Document-local zigzag attention

For static THD packs with window-only or ratio-128 layers, use
`attention_cp_layout="zigzag"` (the default). An unset `linear_cp_layout`
inherits the attention layout. The legacy `cp_partition_mode="contiguous"`
still selects contiguous ownership. Keep `dsa_cp_balance_indexer` off.
Use the packing scheduler in `pretrain_gpt.py`. Custom data providers must
partition each document independently and supply matching THD metadata.
Zigzag CP requires eager execution without delayed weight gradients.

The ratio-4 indexer above returns its results to contiguous owners.
With zigzag CP all layers keep the
same mirrored ownership throughout the forward and backward passes.

Pad each document to a multiple of `2 * context_parallel_size`. At CP4,
rank 0 owns chunks 0 and 7 of each document and rank 1 owns chunks 1 and 6.
The attention layer derives RoPE positions, left-window halo rows and
compressed-KV ownership from the padded boundaries. Each causal length
still uses its actual token count. With CP16 a row may contain several documents
of different sizes, including a final document with right padding.

The two-segment and per-document layouts both expose `exchange()`, `halo_rows`
and `attention_index_kwargs()`. Each layout describes the same row order to
the KV projection and the sparse index kernel. A projection that requires
aligned rows temporarily pads its combined halo and local input. The projection
drops the extra output rows before normalization and RoPE.

For example, CP4 with padded boundaries `[0, 64, 128]` and compression
ratio 128 has no complete block in either document. Each rank still reserves
one collective slot. Its compressed row map is empty and all queries use only
the sliding window.

[The distributed test](../../tests/unit_tests/transformer/experimental_attention_variant/test_dsv4_zigzag_cp.py)
compares outputs and gradients against CP1 on CP2, CP4, CP8 or CP16 groups.
