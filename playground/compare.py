"""Every algorithm of the note (A to F) next to the paper's reference and frequency baseline, on the
local corpora of one size, both grains, latent and twin variants.

    python compare.py [xs] [latent twin]

Writes compare-<size>.csv and prints five-seed means. Protocol as in tb.run: the threshold is
chosen on the validation split, the test split is reported.
"""
import contextlib
import csv
import io
import sys
from pathlib import Path

import algorithms as A
import twin
from ngram_trace import ngram_trace
from tb import Corpus, run

size = sys.argv[1] if len(sys.argv) > 1 else "xs"
variants = sys.argv[2:] or ["latent", "twin"]
ROOT = Path(__file__).resolve().parent.parent / "corpora" / size
ALGOS = [("call graph (reference)", A.call_graph_reference), ("frequency baseline", A.frequency_baseline),
         ("A pruned call graph", A.pruned_call_graph), ("B call graph + session rule", A.session_rule),
         ("D co-occurrence lift", A.cooccurrence_lift),
         ("F cascade-like", A.cascade_like)]
rows = []
for variant in variants:
    for seed_dir in sorted((ROOT / variant).glob("seed=*")):
        if not (seed_dir / "COMPLETE").exists():
            continue
        seed = int(seed_dir.name.split("=")[1])
        for grain in ("request", "session"):
            corpus = Corpus(seed_dir, grain)
            extra = []
            if variant == "twin":
                se, sl = twin.make(corpus)
                extra = [("E call graph + state effect", se), ("E co-occurrence lift + state", sl)]
            for name, algo in ALGOS + extra:
                with contextlib.redirect_stdout(io.StringIO()):
                    d = run(name, algo, corpus)
                rows.append((variant, seed, grain, name, d["precision"], d["recall"], d["f1"]))
            d, _ = ngram_trace(seed_dir, grain, quiet=True)
            rows.append((variant, seed, grain, "C TRACE on n-gram backbone", d["precision"], d["recall"], d["f1"]))
            print(f"{variant} seed {seed} {grain} done", flush=True)
with open(f"compare-{size}.csv", "w", newline="") as f:
    csv.writer(f).writerows([("variant", "seed", "grain", "algorithm", "precision", "recall", "f1")] + rows)
names = [n for n, _ in ALGOS] + ["C TRACE on n-gram backbone", "E call graph + state effect", "E co-occurrence lift + state"]
for variant in variants:
    print(f"\n{size} {variant}: mean over seeds, precision / recall / F1")
    print(f"{'algorithm':32s} {'request':>22s} {'session':>22s}")
    for n in names:
        cells = []
        for grain in ("request", "session"):
            r = [x for x in rows if x[0] == variant and x[2] == grain and x[3] == n]
            cells.append(" / ".join(f"{sum(x[i] for x in r) / len(r):.3f}" for i in (4, 5, 6)) if r else "-")
        print(f"{n:32s} {cells[0]:>22s} {cells[1]:>22s}")
