#!/usr/bin/env bash
# TRACE's own root-cause rule on one local corpus, with the locally trained backbone, next to the
# paper's record: arms rca/trace and rca/trace-core, readings hop1 (upstream closure), hop0, source.
# The harness binds the backbone to the paper's model hash; the local backbone has other weights, so
# the run uses a copy of the freeze record with the local model's hash in it (same cells and settings).
#   run_rca_trace.sh <size> <seed>      (needs a finished run_rca.sh export and a trained backbone)
set -euo pipefail
size="$1"; seed="$2"
root="$(cd "$(dirname "$0")/.." && pwd)"; PY="$root/envs/rca/venv-pinned/bin/python"   # the paper's numpy, pandas and scikit-learn versions (newer ones move one CIRCA rank); TPY="$root/.venv/bin/python"
T="$root/trace-bench-review/benchmarks/trace-bench"
cd "$root/trace-bench-review/benchmarks/trace-bench-rca"
corpus="corpora/instances/$size/latent/seed=$seed"
base="$(ls -d out-local/$size-s$seed/2*/export | tail -1)"; base="$(dirname "$base")"
freeze="$(ls "$T"/freezes/*-"$size"-latent-s"$seed".json)"
out="$base/trace-$(date +%H%M%S)"; mkdir -p "$out"; log="$out/log.txt"
model="$("$TPY" - "$freeze" "$T/out/local-$size-s$seed/pretrain" "$out/freeze-local.json" <<'P'
import json, sys
from seq2causebench.engine import load_backbone
f = json.load(open(sys.argv[1])); step = f["diagnostics"]["model_choice"]["step"]
model = f"{sys.argv[2]}/checkpoint-{step:07d}"
f["model_sha256_paper"] = f["model_sha256"]; f["model_sha256"] = load_backbone(model, "cpu")[2]
json.dump(f, open(sys.argv[3], "w"), indent=1); print(model)
P
)"
run() { "$PY" -m "$@" >>"$log" 2>&1 || { tail -6 "$log" >&2; exit 1; }; }
for arm in rca/trace rca/trace-core; do
  slug="${arm//\//-}"
  for reading in hop1 hop0 source; do
    run tracebenchrca.ranktrace --arm "$arm" --probe-arms "$arm" --reading "$reading" --phase post --subtract none \
      --pre-record none --axis ranking --select window --cap 500 --export-record "$base/export" --corpus-dir "$corpus" \
      --model-dir "$model" --freeze "$out/freeze-local.json" --rung "$size" --seed "$seed" --trace-python "$TPY" \
      --harness-root "$root/envs/harness-root" --device cpu --work-dir "$PWD/$out/work-$slug" \
      --prior-rung-record smallest-rung --staging-ledger ../trace-bench/plans/staging-ledger.json \
      --output-folder "$out/$slug/$reading/rank"
    run tracebenchrca.score --corpus-dir "$corpus" --rank-record "$out/$slug/$reading/rank" --bootstrap-b 2000 \
      --bootstrap-seed 0 --output-folder "$out/$slug/$reading"
    sub="$reading"; [ "$reading" = hop1 ] && sub=.
    "$PY" - "$out/$slug/$reading/score-rca.json" "results/$size/latent/seed=$seed/$slug/$sub/score-rca.json" "$size s$seed $arm $reading" <<'P'
import json, sys
a = json.load(open(sys.argv[1]))["metrics"]
b = None
for p in (sys.argv[2], sys.argv[2].replace("score-rca.json", "run/results.json")):   # seeds 1-4 keep the run record only
    try: b = json.load(open(p))["metrics"]; break
    except FileNotFoundError: pass
f = lambda m: f"AC@1 {m['ac@1']:.2f} AC@3 {m['ac@3']:.2f} Avg@5 {m['avg@5']:.3f} ({m['n_cases']} cases)"
print(f"{sys.argv[3]:34s} local {f(a)} | paper {f(b) if b else 'no record'}")
P
  done
done
