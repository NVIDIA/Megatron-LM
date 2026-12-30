# ERNIE 5.5 Flash 256K comparison

Start with [the environment and conversion steps](README.md). Use matching
distributed weights and HF architecture metadata for both runs.

## Prepare the two backends

The [before recipe](256k-cp16/before.yaml) uses standalone MoK, including the
physical weight descriptors in [MoK #11](https://github.com/QiZhangNV/mixture-of-kittens/pull/11).
The [after recipe](256k-cp16/after.yaml) explicitly requests cuTeMoK with BF16
replicas and needs a cuDNN frontend build providing `cudnn.moe_ep.cutemok`.
Use the same software environment for both runs. Run the installation in the
intended training environment and build the CUDA head once per GPU architecture.

```bash
export UV_PROJECT_ENVIRONMENT="$VIRTUAL_ENV"
MOK_ARCH=SM103 bash "$EXAMPLES/install_mok_workspace.sh" "$WORKSPACE/wheels"
export ERNIE55_CUDA_HEAD_LIBRARY="$WORKSPACE/libernie55_multimax_sm103.so"
python "$PWD/megatron/bridge/models/ernie/modeling_ernie55/cuda_head.py" \
  --arch sm_103 --output "$ERNIE55_CUDA_HEAD_LIBRARY"
```

## Prepare and check an input

Use the official FP8 base for the architecture command. Choose fresh destinations.
The prepared architecture changes the position limit and retains the release's
RoPE scaling. The input generator accepts `single`, `uniform` or `skew` for
one document, eight equal documents or twelve unequal documents.

```bash
export ERNIE55_HF_PATH="$WORKSPACE/ernie55-256k"
export INPUT="$WORKSPACE/single.jsonl" LOGS="$WORKSPACE/logs"
python "$EXAMPLES/benchmark_256k.py" architecture "$HF" "$ERNIE55_HF_PATH"
python "$EXAMPLES/benchmark_256k.py" prepare single "$INPUT"
for arm in before after; do
  python "$EXAMPLES/256k-cp16/run_256k.py" "$EXAMPLES/256k-cp16/$arm.yaml" \
    --dry-run "logger.save_config_filepath=$LOGS/$arm.yaml"
done
```

Supply `model.thd_max_packed_sequences=8` or `=12` for the matching multi-document
input in both arms. Keep the same input, checkpoint, rank layout and hardware.
The comparison uses TP1, PP1, CP16, EP64, DP4, microbatch size 1 and global batch
size 32. Each update accumulates eight microbatches. Both runs use eager execution
and full recomputation in groups of two layers.

## Run and compare

Run on each of 16 nodes with `NODE_RANK`, `MASTER_ADDR`, `MASTER_PORT`, `CKPT`
and the paths above set. Launch one arm at a time. Save each node's stdout.

```bash
export ARM=before
torchrun --nnodes=16 --nproc-per-node=4 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  "$EXAMPLES/256k-cp16/run_256k.py" "$EXAMPLES/256k-cp16/$ARM.yaml" \
  > "$LOGS/$ARM-$NODE_RANK.log" 2>&1
```

Once all nodes finish, summarize the complete log set on one host.

```bash
python "$EXAMPLES/benchmark_256k.py" summarize "$LOGS"/"$ARM"-*.log
```

Repeat for
`ARM=after`. The after arm combines top-k replay, overlapping latent-KV gathering,
cuTeMoK with MoonEP and dense gradient reductions to the optimizer owners.
For a diagnostic run, turn off both dense gradient options together with
`ddp.shard_dense_gradients_to_optimizer_owners=false ddp.dense_owner_reduce_coalesce_window=0`.

## Accuracy and historical measurements

Use `ERNIE55_COMPARE_HEADS` for per-rank sampled logits and hidden gradients.
The `shared_state_256k.py` and `shared_state_weights_256k.py` probes validate
the initial weights and inputs. The `optimizer_parity_256k.py` recorder and
`compare_optimizer_256k.py` compare two updates and their optimizer states.
Capture at least two updates because the first can have zero learning rate.
The scripts expose detailed arguments through `--help`.

The [ablation records](benchmarks/ernie55-256k-bf16-ablation.csv) and
[post-update controls](benchmarks/post-update-repeats.md) are historical.
They predate the unified training adapter. The [original report](https://github.com/jingqiny-99/Megatron-Bridge/blob/80890a212a6e7ed76d42721323967a1c22e3cfcd/examples/models/ernie55/README-256k.md)
documents the separate-repository software pins, numerical limitations and
1M-token experiments. Use fresh runs for performance and numerical claims
about this version.
