#!/usr/bin/env bash
# CausalRCA on one local corpus through the paper's root-cause harness, both latency series, next to
# the paper's record. Uses envs/causalrca (the pinned x86_64 environment, under Rosetta) and
# envs/causalrca-src (AXinx/CausalRCA_code at 21f4eb0). Needs a finished run_rca.sh export.
#   run_causalrca.sh <size> <seed>
set -euo pipefail
size="$1"; seed="$2"
root="$(cd "$(dirname "$0")/.." && pwd)"; PY="$root/envs/rca/venv-pinned/bin/python"
cd "$root/trace-bench-review/benchmarks/trace-bench-rca"
corpus="corpora/instances/$size/latent/seed=$seed"
base="$(dirname "$(ls -d out-local/$size-s$seed/2*/export | tail -1)")"
out="$base/causalrca-$(date +%H%M%S)"; mkdir -p "$out"; log="$out/log.txt"
run() { "$PY" -m "$@" >>"$log" 2>&1 || { tail -6 "$log" >&2; exit 1; }; }
for series in latency-50 latency-95; do
  run tracebenchrca.rankcausalrca --export-record "$base/export" --rung "$size" --series "$series" \
    --causalrca-src "$root/envs/causalrca-src" --causalrca-python "$root/envs/causalrca/bin/python" --device cpu --workers 8 \
    --work-dir "$PWD/$out/work-$series" --prior-rung-record smallest-rung \
    --staging-ledger ../trace-bench/plans/staging-ledger.json --output-folder "$out/$series/rank"
  run tracebenchrca.scorecausalrca --corpus-dir "$corpus" --rank-record "$out/$series/rank" --bootstrap-b 2000 \
    --bootstrap-seed 0 --output-folder "$out/$series"
  "$PY" - "$out/$series/score-rca.json" "results/$size/latent/seed=$seed/rca-causalrca/$series" "$size s$seed CausalRCA $series" <<'P'
import json, sys
a = json.load(open(sys.argv[1]))["metrics"]; b = None
for p in ("score-rca.json", "run/results.json"):
    try: b = json.load(open(f"{sys.argv[2]}/{p}"))["metrics"]; break
    except FileNotFoundError: pass
f = lambda m: f"AC@1 {m['ac@1']:.2f} AC@3 {m['ac@3']:.2f} Avg@5 {m['avg@5']:.3f} ({m['n_cases']} cases)"
print(f"{sys.argv[3]:30s} local {f(a)} | paper {f(b) if b else 'no per-seed record'}")
P
done
