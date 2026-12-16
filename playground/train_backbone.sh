#!/usr/bin/env bash
# Train a TRACE backbone for one corpus with the paper's settings, on CPU.
#   train_backbone.sh <size> <seed> [stop_after_step]
# The corpus must exist under ../corpora/<size>/latent/seed=<seed>. With stop_after_step the run is
# stopped once that checkpoint exists (the paper's xs models are all selected at step 500).
set -euo pipefail
size="$1"; seed="$2"; stop="${3:-}"
root="$(cd "$(dirname "$0")/.." && pwd)"
PY="$root/.venv/bin/python"
cd "$root/trace-bench-review/benchmarks/trace-bench"
corpus="corpora/instances/$size/latent/seed=$seed"
if [ ! -f "$corpus/manifest.json" ]; then
  mkdir -p "$(dirname "$corpus")"; cp -R "$root/corpora/$size/latent/seed=$seed" "$corpus"
fi
out="out/local-$size-s$seed"; mkdir -p "$out"
"$PY" -m seq2causebench.prepare --corpus "$corpus" --ordering end --grain session --max-len 64 --entropy-order 2 \
  --output-folder "$out/prepare" >"$out/prepare.log" 2>&1
"$PY" -m seq2causebench.pretrain --corpus "$corpus" --ordering end --grain session --max-len 64 \
  --prepare-record "$out/prepare" --n-layers 6 --d-model 256 --n-heads 8 --ff-mult 2 --dropout 0.0 --rope-theta 10000 \
  --lr 3e-4 --adam-beta1 0.9 --adam-beta2 0.95 --warmup-steps 500 --lr-schedule cosine --weight-decay 0.1 \
  --batch-size 256 --steps 12000 --grad-clip 1.0 --amp none --val-every 250 --val-batches 50 --checkpoint-every 250 \
  --model-choice argmin-val --entropy-order 2 --seed "$seed" --device cpu --replica local --aws-profile-name none \
  --output-folder "$out/pretrain" >"$out/pretrain.log" 2>&1 &
pid=$!
if [ -n "$stop" ]; then
  ck="$out/pretrain/checkpoint-$(printf '%07d' "$stop")/model.safetensors"
  while kill -0 "$pid" 2>/dev/null && [ ! -f "$ck" ]; do sleep 5; done
  sleep 3; kill "$pid" 2>/dev/null || true
fi
wait "$pid" 2>/dev/null || true
grep '"event": "val"' "$out/pretrain.log" | sed -E 's/.*"step": ([0-9]+).*"val_loss": ([0-9.]+).*/step \1 val_loss \2/'
