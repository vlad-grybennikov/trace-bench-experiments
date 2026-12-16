#!/usr/bin/env bash
# Run one prior-informed method (thp | lmt | causalnet) on a local xs/s corpus through the paper's
# harness, with the paper's frozen threshold and setting, and compare with the paper's record.
#   run_external.sh <method> <size> <seed> <grain>
set -euo pipefail
m="$1"; size="$2"; seed="$3"; grain="$4"
root="$(cd "$(dirname "$0")/.." && pwd)"; PY="$root/.venv/bin/python"; E="$root/envs"
cd "$root/trace-bench-review/benchmarks/trace-bench"
corpus="corpora/instances/$size/latent/seed=$seed"
if [ ! -f "$corpus/manifest.json" ]; then mkdir -p "$(dirname "$corpus")"; cp -R "$root/corpora/$size/latent/seed=$seed" "$corpus"; fi
freeze="$(ls freezes/*-"$size"-latent-s"$seed"-external-"$m".json)"
read -r tau setting < <("$PY" -c "
import json,sys; c=json.load(open(sys.argv[1]))['cells']['$m/topology/none/frozen/$grain']; print(c['tau'], c['N'])" "$freeze")
case "$m" in
  thp) args="max_hop=1 penalty=BIC max_iter=5000 epsilon=1"; mpy="$E/thp/venv/bin/python"; src="$E/thp/venv/lib/python3.11/site-packages";;
  lmt) args="epochs=200 lr=0.05 beta_dag=0.1 lambda_e=0.1 init_std=0.35 a_init=-2 seed=0 device=cpu q_in=0.5 q_out=0.01 dtype=float64 param_dtype=float64 chunk_events=0"; mpy="$E/lmt/venv/bin/python"; src="$E/lmt/LMT";;
  causalnet) args="epochs=200 device=auto seed=42 max_hop=1 readout=shipped"; mpy="$E/causalnet/venv-local/bin/python"; src="$E/causalnet/CausalNET";;
esac
# the harness runs size s only after its own TRACE `discover` step completed at xs: point it at the local
# validation-split record (made once with `python -m seq2causebench.discover --split val`, see README)
prior=smallest-rung; nseq=0
if [ "$size" = s ]; then
  nseq=20000; [ "$grain" = session ] && nseq=10000
  prior="out/local-xs-s0/discover-val-$grain"; [ -f "$prior/run/results.json" ] || { echo "no xs discover record at $prior" >&2; exit 2; }
fi
out="out/local-$size-s$seed/$m-test-$grain"; rm -rf "$out" "$out-score"
cell="$m/topology/none/frozen/$grain"
# shellcheck disable=SC2086
"$PY" -m seq2causebench.externalarm --corpus "$corpus" --method "$m" --arms "$m/topology" --ordering end --grain "$grain" \
  --split test --rung "$size" --num-sequences "$nseq" --sequence-sample head --max-len 64 --seed "$seed" --settings "$setting" \
  --method-args $args --cells "$cell=$tau" --freeze "$freeze" --prior-rung-record "$prior" \
  --staging-ledger plans/staging-ledger.json --replica local --aws-profile-name none \
  --method-python "$mpy" --method-src "$src" --output-folder "$out" >"$out.log" 2>&1 || { tail -5 "$out.log" >&2; exit 1; }
"$PY" -m seq2causebench.annotate --corpus "$corpus" --run-dir "$out" --cell "$cell" --pretrain-results none \
  --per-lag-files 0 --output-folder "$out-score" >>"$out.log" 2>&1 || { tail -5 "$out.log" >&2; exit 1; }
"$PY" - "$out-score/score.json" "tables/$size-latent-prior-arms/$size-latent.json" "$cell" "$seed" "$m $size s$seed $grain" <<'P'
import json, sys
a = json.load(open(sys.argv[1]))["directed"]
c = json.load(open(sys.argv[2]))["cells"][sys.argv[3]]
ref = c["metrics"]["directed.f1"]["values"][c["seeds"].index(int(sys.argv[4]))]
print(f"{sys.argv[5]:28s} local P {a['precision']:.3f} R {a['recall']:.3f} F1 {a['f1']:.4f} | paper F1 {ref:.4f}")
P
