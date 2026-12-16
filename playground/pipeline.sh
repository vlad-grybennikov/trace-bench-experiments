#!/usr/bin/env bash
# Everything for one corpus, in order: generate it (if missing), train the TRACE backbone up to one
# checkpoint past the step the paper selected, run THP and LMT at both grains, then TRACE.
#   pipeline.sh <size> <seed>
set -uo pipefail
size="$1"; seed="$2"
here="$(cd "$(dirname "$0")" && pwd)"; root="$(dirname "$here")"; PY="$root/.venv/bin/python"
H="$root/trace-bench-review/benchmarks/trace-bench"
if [ ! -f "$root/corpora/$size/latent/seed=$seed/COMPLETE" ]; then
  (cd "$root/trace-bench-review/benchmark" && "$PY" -m tracebench.generate --config "configs/instances/$size.yaml" \
     --seed "$seed" --out "$root/corpora" --workers 4 >"$root/corpora/generate-$size-seed$seed.log" 2>&1) || { echo "generate failed"; exit 1; }
fi
step="$("$PY" -c "import json,glob;print(json.load(open(glob.glob('$H/freezes/*-$size-latent-s$seed.json')[0]))['diagnostics']['model_choice']['step'])")"
echo "$size s$seed: paper selected step $step"
if [ ! -f "$H/out/local-$size-s$seed/pretrain/checkpoint-$(printf '%07d' "$step")/model.safetensors" ]; then
  bash "$here/train_backbone.sh" "$size" "$seed" "$((step + 250))" | tail -3
fi
# the paper reports THP and LMT at xs and s only
[ "$size" = xs ] || [ "$size" = s ] && for m in thp lmt; do for g in request session; do bash "$here/run_external.sh" "$m" "$size" "$seed" "$g" || echo "$m $g failed"; done; done
(cd "$here" && "$PY" trace_all.py "$size" "$seed") || echo "trace failed"
