"""PMCDTrace-style discovery on every local corpus of one size, both grains.  python pmcd_all.py [xs]"""
import csv
import sys
from pathlib import Path

import numpy as np

from pmcd import pmcd
from tb import Corpus, run

size = sys.argv[1] if len(sys.argv) > 1 else "xs"
taus = np.concatenate([[0.0], np.geomspace(1e-5, 0.95, 40)])
rows = []
for d in sorted((Path(__file__).resolve().parent.parent / "corpora" / size / "latent").glob("seed=*")):
    if (d / "COMPLETE").exists():
        for grain in ("request", "session"):
            r = run(f"{d.name} {grain} PMCDTrace-style", pmcd, Corpus(d, grain), taus=taus)
            rows.append((d.name, grain, r["precision"], r["recall"], r["f1"]))
            sys.stdout.flush()
with open(f"compare-{size}-pmcd.csv", "w", newline="") as f:
    csv.writer(f).writerows([("seed", "grain", "precision", "recall", "f1")] + rows)
for grain in ("request", "session"):
    r = [x for x in rows if x[1] == grain]
    print(f"{grain}: mean P {np.mean([x[2] for x in r]):.3f} R {np.mean([x[3] for x in r]):.3f} F1 {np.mean([x[4] for x in r]):.3f} over {len(r)} seeds")
