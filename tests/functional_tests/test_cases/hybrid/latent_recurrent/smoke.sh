#!/usr/bin/env bash
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Run from the candidate root with the unmodified main checkout as the argument.
set -euo pipefail
baseline=$(realpath "${1:?provide a separate main checkout}")
candidate=$PWD
[[ -f "$baseline/pretrain_hybrid.py" && "$candidate" != "$baseline" ]]
work=$(mktemp -d)
echo "Smoke test artifacts: $work"
export CUDA_DEVICE_MAX_CONNECTIONS=1
args=(
    --hybrid-layer-pattern 'M*-M*-' --hidden-size 256 --num-attention-heads 4
    --seq-length 128 --max-position-embeddings 128 --micro-batch-size 1
    --global-batch-size 4 --train-iters 3 --lr 0.00015 --lr-decay-style constant
    --deterministic-mode --seed 123 --attention-dropout 0 --hidden-dropout 0 --bf16 --attention-backend unfused
    --use-distributed-optimizer --overlap-grad-reduce --no-gradient-accumulation-fusion
    --mock-data --tokenizer-type NullTokenizer --vocab-size 512 --split 949,50,1
    --num-workers 0 --eval-iters 0 --log-interval 1 --log-params-norm
    --check-weight-hash-across-dp-replicas-interval 1 --ckpt-format torch_dist
)
run_training() (
    name=$1
    cd "$2"
    shift 2
    export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
    python -m torch.distributed.run --standalone --nproc-per-node=2 "$1" \
        "${args[@]}" --data-cache-path "$work/$name-cache" "${@:2}" 2>&1 | tee "$work/$name.log"
)
run_training main "$baseline" pretrain_hybrid.py --save "$work/base" --save-interval 2
run_training flat "$candidate" pretrain_hybrid.py
# Resume only the last step, even when the trainer also saved at the end.
mkdir "$work/resume"
ln -s "$work/base/iter_0000002" "$work/resume/iter_0000002"
echo 2 > "$work/resume/latest_checkpointed_iteration.txt"
run_training resumed "$candidate" pretrain_hybrid.py --load "$work/resume" --exit-on-missing-checkpoint
run_training looped "$candidate" pretrain_latent_recurrent_hybrid.py \
    --n-input-layers 2 --n-recurrent-layers 2 --n-output-layers 2 --n-recurrent-loops 3

python - "$work" <<'PY'
import math
import re
import sys
from pathlib import Path


def metrics(name, expected):
    rows = {}
    for line in (Path(sys.argv[1]) / f"{name}.log").read_text().splitlines():
        step = re.search(r"iteration\s+(\d+)\s*/", line)
        if not step or "lm loss:" not in line:
            continue
        fields = dict(re.findall(r"([^|:]+):\s*([^|]+)\|?", line))
        fields = {key.strip(): value.strip() for key, value in fields.items()}
        values = tuple(float(fields[key]) for key in ("lm loss", "grad norm", "params norm"))
        assert all(math.isfinite(x) and x > 0 for x in values), line
        assert int(fields["number of skipped iterations"]) == 0, line
        rows[int(step[1])] = values
    assert set(rows) == set(expected), (name, rows)
    return rows


reference = metrics("main", [1, 2, 3])
assert metrics("flat", [1, 2, 3]) == reference, "Flat training diverged from main"
assert metrics("resumed", [3])[3] == reference[3], "Checkpoint continuation diverged"
print("Flat and resumed metrics match main", reference)
print("Three-loop training passed", metrics("looped", [1, 2, 3]))
PY
