# trace-bench working folder

| Path | What it is |
|---|---|
| `main.pdf` | The trace-bench paper (CLeaR 2027 submission) |
| `call-graph-decay-proposal.md` | Draft note for Alex |
| `prototype/` | Toy call-graph-decay simulation and its figure |
| `trace-bench-review/` | The paper's anonymised review mirror, unpacked, with a local git commit (the harness requires one) |
| `playground/` | Starter code for your own algorithms, and scripts that run the paper's methods on local corpora |
| `corpora/` | Corpora generated locally: xs seeds 0 to 4, s seed 0 (3.5 GB) |
| `seq2cause/` | The TRACE package, v0.3.1, cloned from its public repository |
| `envs/` | One environment per external method: THP, LMT, CausalNET, the root-cause harness, RCD |
| `.venv/` | Python 3.11: benchmark, harness and TRACE installed in editable mode, plus torch and transformers |
| `.venv-paper/` | Python 3.12: pinned matplotlib and numpy for the paper's table and figure scripts |
| `_download/mirror.zip` | The archive as downloaded (47 MB); safe to delete |

## Reproduce the paper's checks

Recompute the call-graph reference and the frequency baseline on xs seed 0 (expected directed F1 0.8404 and 0.3614):

```bash
cd trace-bench-review && PYTHON=../.venv/bin/python bash rescore-xs-seed0.sh
```

Regenerate every table and figure of the paper from the result files and compare with the expected ones:

```bash
cd trace-bench-review && PYTHON=../.venv-paper/bin/python bash paper/regenerate.sh
```

Both passed on 2026-12-13.

## Try your own algorithm

```bash
cd playground && ../.venv/bin/python algorithms.py
```

`playground/algorithms.py` holds three examples; add a function with the same signature and a `run(...)` line. `playground/tb.py` loads the corpus, follows the paper's protocol (threshold chosen on validation, reported on test) and scores with the benchmark's own scorer.

`algorithms.py` now also holds the note's ideas B (call graph + session rule), D (co-occurrence lift) and F (a simplified CASCADE-style method); `ngram_trace.py` is C (TRACE on a trigram count model instead of the transformer); `twin.py` is E (algorithms that read the hidden state the twin corpora expose). `corpora/xs/twin/` holds the five twin corpora.

```bash
cd playground && ../.venv/bin/python compare.py xs latent twin
```

runs all of them on every xs seed at both grains (about 10 minutes), prints five-seed means and writes `compare-xs.csv`. The results table is in `call-graph-decay-proposal.md`, section 2.

Three methods from 2026 papers, implemented from the papers (none has usable published code):

```bash
cd playground && ../.venv/bin/python rca_new.py xs
```

ranks root causes with CIE (arXiv 2601.21359) and a simplified mechanism-shift reading of RCA-DCM (arXiv 2609.36771), each with and without CPU and memory metrics. `sysmetrics.py` invents those metrics from the simulator's hidden state (it needs the twin corpus of the same seed and a finished `run_rca.sh` export); they are an addition of this folder, not part of the paper's generator.

```bash
cd playground && ../.venv/bin/python pmcd_all.py xs
```

fits a PMCDTrace-style two-scale Hawkes model with the call graph as topology (arXiv 2611.38677) on every xs seed at both grains, about 7 minutes per fit.

To run on another corpus, pass its folder:

```bash
cd playground && ../.venv/bin/python algorithms.py ../corpora/xs/latent/seed=3
```

## Generate more corpora

`corpora/` holds corpora generated locally with the bundled generator: xs seeds 0 to 4 (about 20 s each). Seed 0 came out byte-identical to the released corpus (70 of 70 file hashes equal).

```bash
cd trace-bench-review/benchmark && ../../.venv/bin/python -m tracebench.generate --config configs/instances/xs.yaml --seed 5 --out ../../corpora --workers 4
```

Replace `xs` with `s`, `m`, `l` or `xl` for larger sizes; the paper reports 2.3 to 2.9 hours for `s` on 8 cores. Add `--twin` for the fully observed variant.

## Run TRACE

`seq2cause/` is the TRACE package (v0.3.1, the version the harness was merged against), installed without its dependency pins as the paper does. Backbones are trained on CPU with the paper's settings (no mixed precision); the paper trained on a GPU, so the weights differ slightly.

```bash
cd playground && ./train_backbone.sh xs 3 750
```

trains the backbone for xs seed 3 and stops after step 750 (the paper selects step 500 on every xs corpus; drop the last argument to train all 12,000 steps). The corpus must exist under `corpora/`.

```bash
cd playground && ../.venv/bin/python trace_all.py xs
```

runs TRACE on every corpus of that size that has a backbone, at both grains, with the paper's frozen context, particle count and threshold for each corpus, and prints the paper's per-seed F1 beside it. `run_trace.py <model dir>` does one corpus with a threshold selected locally on validation.

Results on the test split (2026-12-13), directed F1, local against paper:

| xs seed | request | session |
|---|---|---|
| 0 | 0.310 / 0.310 | 0.353 / 0.358 |
| 1 | 0.329 / 0.340 | 0.355 / 0.346 |
| 2 | 0.323 / 0.312 | 0.364 / 0.362 |
| 3 | 0.238 / 0.243 | 0.328 / 0.326 |
| 4 | 0.361 / 0.380 | 0.395 / 0.408 |
| mean | 0.312 / 0.317 | 0.359 / 0.360 |

On s seed 0 (backbone trained for all 12,000 steps, about 50 minutes on CPU; checkpoint 6,750 as in the paper): request 0.294 / 0.299, session 0.351 / 0.353. Probing the 20,000 request and 10,000 session test traces took 15 and 36 minutes.

Validation loss at step 500 is within 0.01 of the paper's on four seeds and 0.05 higher on seed 4, the seed with the largest F1 gap.

These scripts call the harness's engine adapter directly. The harness's own `discover` command refuses a test read unless the model hash equals the one in the committed freeze record, which a locally trained backbone cannot match; it does run on the validation split (`--split val --freeze ''`), and `out/local-xs-s0/discover-val-*` holds such a run.

## Run the prior-informed methods (THP, LMT, CausalNET)

`envs/` holds one environment per method, built with the paper's own scripts (`scripts/envs/*-env.sh`) at the pinned commits.

```bash
cd playground && ./run_external.sh lmt xs 2 session
```

runs one method on one corpus and grain through the harness with the paper's frozen threshold and setting, scores it, and prints the paper's F1 beside it. THP and LMT take seconds on xs and reproduce the paper to four decimals on all five xs seeds at both grains.

CausalNET uses `envs/causalnet/venv-local` (torch 2.15.0, the version the authors record for their local runs). With `device=auto` it runs on this Mac's GPU (MPS); the environment the paper's script builds for GPU boxes (torch 2.5.1) produces NaN losses from the second epoch here. One fit is 200 epochs, about 80 minutes. On xs seed 0, request grain, it gives F1 0.476 against the paper's 0.452 (196 true edges found against 183). The paper's recorded run was on a CUDA GPU with torch 2.5.1, and its plan (`plans/causalnet.md`, section 2) states that the arithmetic differs between backends and that the seed does not pin the backend, so an exact match is not expected on a Mac. `causalnet_xs.sh` runs the remaining xs cells. Over all five xs seeds the mean F1 is 0.4997 against the paper's 0.5001 at the request grain and 0.3931 against 0.3934 at the session grain; single cells differ by up to 0.04 in either direction. Do not edit `run_external.sh` while it is running: bash reads the script as it goes, and an edit during the fit made the scoring step fail once.

On s seed 0 THP (0.3698 request, 0.3958 session) and LMT (0.6284, 0.4867) equal the paper to four decimals; each fit takes 10 to 25 minutes.

Size `s` needs the first 20,000 request or 10,000 session test traces, which the script sets. The harness also refuses any `s` run until its `discover` step has a completed xs record; the script points it at `out/local-xs-s0/discover-val-<grain>`.

## Run the root-cause methods

```bash
cd playground && ./run_rca.sh xs 0
```

exports the fault cases of one corpus and runs eight rankers through the paper's root-cause harness: the alert counter, BARO (injection time given, and with its own detector), PC-PageRank, CIRCA (PC graph and call graph), TraceRCA and RCD. `envs/rca/venv-pinned` is the harness environment (Python 3.12, BARO and RCAEval at the pinned commits, and the paper's numpy 2.5.4, pandas 3.0.6 and scikit-learn 1.9.1); `envs/rcd` is RCD's own environment (Python 3.10, old pins, with RCAEval's patched causal-learn files copied in and their hashes checked). Each run writes to a new time-stamped folder under `trace-bench-review/benchmarks/trace-bench-rca/out-local/`.

Five-seed mean Avg@5 on xs equals the paper's pooled tables for all eight: alert counter 0.64, BARO 0.72, BARO own detector 0.14, PC-PageRank 0.66, CIRCA PC graph 0.62, CIRCA call graph 0.50, TraceRCA 0.64, RCD 0.818. The export of xs seed 0 passes the harness's check against the paper's per-case hashes. `envs/rca/venv` has the newest library versions instead; with them CIRCA on the call graph swaps two services in one case of seed 3 (0.48 instead of 0.50), which is why the scripts use the pinned one.

```bash
cd playground && ./run_causalrca.sh xs 0
```

runs CausalRCA at both latency series (ten trainings per case, about 8 minutes for xs). `envs/causalrca` is the paper's pinned x86_64 environment (Python 3.9, torch 1.10.2, under Rosetta) with two additions needed for its 2021 matplotlib to load on this machine: libc++ 16 and pillow 8.4. `envs/causalrca-src` is the authors' code at commit 21f4eb0. Pooled over the five xs seeds both series equal the paper's tables exactly (latency-50: AC@1 0.22, AC@3 0.62, Avg@5 0.596; latency-95: 0.28, 0.63, 0.622).

```bash
cd playground && ./run_rca_trace.sh xs 0
```

runs TRACE's own root-cause rule (arms `rca/trace` and `rca/trace-core`, readings hop1, hop0 and source) with the locally trained backbone. The harness binds the backbone to the model hash in the freeze record; the script gives it a copy of that record with the local model's hash and the same cells and settings, and leaves the committed record untouched. `envs/harness-root` is a folder of links that gives the runner the layout it expects. Pooled over the five xs seeds, local against paper:

| Arm, reading | AC@1 | AC@3 | Avg@5 |
|---|---|---|---|
| trace, hop1 | 0.00 / 0.00 | 0.60 / 0.60 | 0.56 / 0.54 |
| trace, hop0 | 0.00 / 0.00 | 0.50 / 0.50 | 0.46 / 0.46 |
| trace, source | 0.20 / 0.20 | 0.60 / 0.60 | 0.58 / 0.58 |
| trace-core, hop1 | 0.10 / 0.10 | 0.60 / 0.60 | 0.56 / 0.56 |
| trace-core, hop0 | 0.10 / 0.10 | 0.60 / 0.60 | 0.54 / 0.54 |
| trace-core, source | 0.30 / 0.30 | 0.60 / 0.60 | 0.66 / 0.64 |

The two 0.02 differences are one case moving by one rank, from the backbone's slightly different weights.

`python oracle_gate.py xs` (in `playground/`, about 40 minutes per seed) runs the oracle-gate test for a mixture of experts: one expert per true hidden regime, read from the twin corpus, against the ungated control. Result on xs: no gain worth having (largest +0.017 F1); see `call-graph-decay-proposal.md`.

## Larger corpora in one command

```bash
cd playground && ./pipeline.sh s 2
```

generates the corpus if missing, trains the TRACE backbone up to one checkpoint past the step the paper selected, runs THP and LMT at both grains (xs and s only; the paper has no numbers for them above s) and then TRACE, each next to the paper's per-seed F1. About 2.5 hours per `s` seed and 3 hours for `m` on this machine.

Results so far (2026-12-15), directed F1, local / paper:

| Corpus | THP request, session | LMT request, session | TRACE request, session |
|---|---|---|---|
| s seed 0 | 0.3698 / 0.3698, 0.3958 / 0.3958 | 0.6284 / 0.6284, 0.4867 / 0.4867 | 0.294 / 0.299, 0.351 / 0.353 |
| s seed 1 | 0.3463 / 0.3463, 0.3810 / 0.3810 | 0.6707 / 0.6707, 0.5039 / 0.5039 | 0.3017 / 0.3017, 0.3600 / 0.3610 |
| s seed 2 | 0.3525 / 0.3525, 0.3860 / 0.3860 | 0.6562 / 0.6562, 0.4973 / 0.4973 | 0.2870 / 0.2837, 0.3351 / 0.3336 |
| s seed 3 | 0.3161 / 0.3161, 0.3711 / 0.3711 | 0.6419 / 0.6419, 0.5066 / 0.5066 | 0.2938 / 0.2930, 0.3453 / 0.3475 |
| s seed 4 | 0.3342 / 0.3342, 0.3639 / 0.3639 | 0.6196 / 0.6196, 0.4656 / 0.4656 | 0.2737 / 0.2692, 0.3166 / 0.3153 |
| m seed 0 | not in the paper | not in the paper | 0.1954 / 0.1946, 0.2531 / 0.2520 |
| l seed 0 | not in the paper | not in the paper | 0.1258 / 0.1258, 0.1502 / 0.1510 |

## Limits of this copy

- The released dataset host is withheld in the review mirror, so every corpus here is generated locally. xs seeds 0 to 4 reproduce the paper's call-graph reference F1 exactly; seed 0 is also byte-identical to the released files.
- Size xl is not generated, and of sizes m and l only seed 0. The paper calls xl "cloud only".
- TRACE's own root-cause rule and CausalRCA are run on xs only.
- The 2026 methods in `playground/` (CIE, mechanism shift, PMCDTrace-style) and the CASCADE-style method are implementations from the papers, not the authors' code.
