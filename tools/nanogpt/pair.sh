#!/usr/bin/env bash
set -euo pipefail
cd "${PAIR_DIR:?}"
if [[ ${1:-} == --native ]]; then
    launch=(bash)
else
    launch=(srun --network=disable_rdzv_get --environment="$CONTAINER" --ntasks-per-node=1
            --gpus-per-task=4 --kill-on-bad-exit=1)
    export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
    export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
    export PYTHONPATH="$PAIR_DIR/packages${PYTHONPATH:+:$PYTHONPATH}"
fi
prepare='
python3 --version
python3 -m compileall -q "$PAIR_DIR/baseline" "$PAIR_DIR/nor"
cd "$DATA_PATH"
if ! python3 -c "import huggingface_hub, tiktoken"; then
    python3 -m pip install --target "$PAIR_DIR/packages" huggingface_hub tiktoken
fi
python3 -c "import tiktoken; tiktoken.get_encoding(\"gpt2\")"
python3 "$PAIR_DIR/baseline/data/cached_fineweb10B.py" 9
'
# The downloader writes next to its own file. Keep the data shared between both runs.
mkdir -p "$DATA_PATH/data/fineweb10B"
ln -s "$DATA_PATH/data/fineweb10B" baseline/data/fineweb10B
if [[ ${1:-} == --native ]]; then
    bash -ec "$prepare"
else
    "${launch[@]}" -N1 -n1 bash -ec "$prepare"
fi
for variant in baseline nor; do
    export VARIANT=$variant
    echo "Running $variant seed=$TRAIN_SEED"
    if [[ ${1:-} == --native ]]; then
        (cd "$variant" && torchrun --standalone --nproc_per_node=8 train_gpt.py) 2>&1 | tee "$variant.log"
    else
        "${launch[@]}" -N2 -n2 bash -euc '
            cd "$PAIR_DIR/$VARIANT"
            export TRITON_CACHE_DIR="/tmp/nano-$SLURM_JOB_ID/triton"
            export TORCHINDUCTOR_CACHE_DIR="/tmp/nano-$SLURM_JOB_ID/inductor"
            exec torchrun --nnodes=2 --node_rank="$SLURM_NODEID" --nproc_per_node=4 \
                --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" train_gpt.py
        ' 2>&1 | tee "$variant.log"
    fi
done
python3 - <<'PY' | tee summary.txt
import math, re
from pathlib import Path
loss = {}
for name in ("baseline", "nor"):
    text = Path(name + ".log").read_text(errors="replace")
    step, total, value, ms = re.findall(r"step:(\d+)/(\d+) val_loss:(\S+) train_time:(\d+)ms", text)[-1]
    if step != total or not math.isfinite(float(value)):
        raise SystemExit(f"{name} did not return a finite final validation loss")
    loss[name] = float(value)
    print(f"{name:8} step={step} val_loss={value} train_time={ms}ms")
delta = loss["nor"] - loss["baseline"]
print(f"NOR minus baseline: {delta:+.4f} nats, {math.expm1(delta):+.2%} perplexity")
PY
