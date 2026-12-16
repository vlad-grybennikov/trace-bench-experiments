#!/usr/bin/env bash
# Root-cause methods on one local corpus through the paper's root-cause harness, next to the
# paper's record: the alert counter (control/rule), BARO with the injection time, BARO with its
# own detector, PC-PageRank, CIRCA (two graphs), TraceRCA, and RCD when its environment exists
# (envs/rcd). CausalRCA and TRACE's own root-cause rule are not wired up here.
#   run_rca.sh <size> <seed>
set -euo pipefail
size="$1"; seed="$2"
root="$(cd "$(dirname "$0")/.." && pwd)"; PY="$root/envs/rca/venv-pinned/bin/python"   # the paper's numpy, pandas and scikit-learn versions (newer ones move one CIRCA rank)
cd "$root/trace-bench-review/benchmarks/trace-bench-rca"
corpus="corpora/instances/$size/latent/seed=$seed"
if [ ! -f "$corpus/manifest.json" ]; then mkdir -p "$(dirname "$corpus")"; cp -R "$root/corpora/$size/latent/seed=$seed" "$corpus"; fi
out="out-local/$size-s$seed/$(date +%Y%m%dT%H%M%S)"; mkdir -p "$out"; log="$out/log.txt"   # a fresh folder per run
run() { "$PY" -m "$@" >>"$log" 2>&1 || { tail -6 "$log" >&2; exit 1; }; }
exp="results/$size/latent/seed=$seed/export/run/results.json"; [ -f "$exp" ] || exp=none   # the paper's export record: per-case hashes must match
run tracebenchrca.export --corpus-dir "$corpus" --rung "$size" --out "$out/cases" --workers 4 --extras --expect-cases "$exp" --output-folder "$out/export"
compare() {
  "$PY" - "$out/$1/score-rca.json" "results/$size/latent/seed=$seed/$1/score-rca.json" "$2" "$size s$seed" <<'P'
import json, sys
a = json.load(open(sys.argv[1]))["metrics"]
try: b = json.load(open(sys.argv[2]))["metrics"]
except FileNotFoundError: b = None
f = lambda m: f"AC@1 {m['ac@1']:.2f} AC@3 {m['ac@3']:.2f} Avg@5 {m['avg@5']:.3f} ({m['n_cases']} cases)"
print(f"{sys.argv[4]} {sys.argv[3]:28s} local {f(a)} | paper {f(b) if b else 'no record'}")
P
}
run tracebenchrca.export --corpus-dir "$corpus" --rung "$size" --out "$out/cases-extras" --workers 4 --extras topology spans --expect-cases none --output-folder "$out/export-extras"
for row in "control/rule:control-rule:export:alert counter" "rca/baro:rca-baro:export:BARO, injection time given" \
           "rca/baro-bocpd:rca-baro-bocpd:export:BARO, own detector" "rca/pc-pagerank:rca-pc-pagerank:export:PC-PageRank" \
           "rca/circa:rca-circa:export:CIRCA, PC graph" "rca/circa-topology:rca-circa-topology:export-extras:CIRCA, call graph" \
           "rca/tracerca:rca-tracerca:export-extras:TraceRCA"; do
  IFS=: read -r arm dir exp_dir label <<<"$row"
  run tracebenchrca.rank --arm "$arm" --export-record "$out/$exp_dir" --rung "$size" --prior-rung-record smallest-rung \
    --staging-ledger ../trace-bench/plans/staging-ledger.json --output-folder "$out/$dir/rank"
  run tracebenchrca.score --corpus-dir "$corpus" --rank-record "$out/$dir/rank" --bootstrap-b 2000 --bootstrap-seed 0 --output-folder "$out/$dir"
  compare "$dir" "$label"
done
if [ -x "$root/envs/rcd/bin/python" ]; then
  run tracebenchrca.rankrcd --export-record "$out/export" --rung "$size" --rcd-python "$root/envs/rcd/bin/python" --workers 4 \
    --work-dir "$PWD/$out/rcd-work" --prior-rung-record smallest-rung --staging-ledger ../trace-bench/plans/staging-ledger.json \
    --output-folder "$out/rca-rcd/rank"
  run tracebenchrca.scorercd --corpus-dir "$corpus" --rank-record "$out/rca-rcd/rank" --bootstrap-b 2000 --bootstrap-seed 0 --output-folder "$out/rca-rcd"
  compare rca-rcd "RCD"
fi
