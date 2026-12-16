"""Two 2026 root-cause rankers on the local fault cases, with and without synthetic CPU / memory.

  CIE   "Graph-Free Root Cause Analysis" (arXiv 2601.21359), reimplemented from the paper's
        definitions: per metric S = |max(post) - mean(pre)| / std(pre) (zero std -> 1); per component
        the max over internal metrics plus the max over external metrics; rank by the sum.
        Internal = cpu, mem; external = latency, error rate, request count. Ties: services.json order.
  MSHIFT a simplified reading of RCA-DCM (arXiv 2609.36771), NOT the authors' deep causal models:
        the root cause is the service whose own mechanism changed. For each service metric a ridge
        regression on the pre-fault bins predicts it from its causal parents (the same metrics of the
        services it calls, its own request count) and a proxy for the shared latent load (total
        request count); the score is the Wasserstein-1 distance between pre and post residuals in
        pre-residual standard deviations; a service's score is its largest. Cases here have 30-60
        bins, too few for the paper's normalizing flows.

    python rca_new.py [xs]
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance

from sysmetrics import augment

ROOT = Path(__file__).resolve().parent.parent
RCA = ROOT / "trace-bench-review/benchmarks/trace-bench-rca"
INTERNAL, EXTERNAL = ("cpu", "mem"), ("latency-50", "latency-95", "error", "count")


def _split(df, case_dir):
    w = json.loads((Path(case_dir) / "window.json").read_text())
    return df[df["time"] < w["inject_time"]], df[(df["time"] >= w["inject_time"]) & (df["time"] < w["end_time"])]


def cie(df, case_dir, services, internal=True):
    pre, post = _split(df, case_dir)
    def S(col):
        s = pre[col].std(ddof=0)
        return abs(post[col].max() - pre[col].mean()) / (s if s > 0 else 1.0)
    score = {}
    for name in services:
        si = max([S(f"{name}_{m}") for m in INTERNAL if internal and f"{name}_{m}" in df], default=0.0)
        se = max([S(f"{name}_{m}") for m in EXTERNAL if f"{name}_{m}" in df], default=0.0)
        score[name] = si + se
    return sorted(services, key=lambda n: -score[n])   # stable: ties keep services.json order


def mshift(df, case_dir, services, internal=True, lam=1.0):
    pre, post = _split(df, case_dir)
    topo = json.loads((Path(case_dir) / "topology.json").read_text())
    calls = {}
    for e in topo.get("edges", topo.get("calls", [])):
        a, b = (e["caller"], e["callee"]) if isinstance(e, dict) else e[:2]
        calls.setdefault(a, set()).add(b)
    total = lambda d: d[[f"{n}_count" for n in services]].sum(axis=1).to_numpy(float)
    score = {}
    for name in services:
        best = 0.0
        metrics = ("latency-95", "error") + (INTERNAL if internal else ())
        for m in metrics:
            col = f"{name}_{m}"
            if col not in df:
                continue
            parents = [f"{c}_{pm}" for c in sorted(calls.get(name, ())) for pm in ("latency-95", "error") if f"{c}_{pm}" in df]
            def X(d):
                cols = [d[p].to_numpy(float) for p in parents] + [d[f"{name}_count"].to_numpy(float), total(d)]
                return np.column_stack(cols)
            mu, sd = X(pre).mean(0), X(pre).std(0); sd[sd == 0] = 1
            A = np.column_stack([(X(pre) - mu) / sd, np.ones(len(pre))])
            y = pre[col].to_numpy(float)
            beta = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ y)
            r_pre = y - A @ beta
            B = np.column_stack([(X(post) - mu) / sd, np.ones(len(post))])
            r_post = post[col].to_numpy(float) - B @ beta
            s = r_pre.std() or 1.0
            best = max(best, wasserstein_distance(r_pre / s, r_post / s))
        score[name] = best
    return sorted(services, key=lambda n: -score[n])


def main(size="xs"):
    methods = [("CIE, with CPU and memory", lambda *a: cie(*a, internal=True)),
               ("CIE, latency / error / count only", lambda *a: cie(*a, internal=False)),
               ("MSHIFT, with CPU and memory", lambda *a: mshift(*a, internal=True)),
               ("MSHIFT, latency / error only", lambda *a: mshift(*a, internal=False))]
    ranks = {m: [] for m, _ in methods}
    kinds = []
    for seed in range(5):
        runs = sorted(glob.glob(str(RCA / f"out-local/{size}-s{seed}/2*/cases-extras")))
        twin = ROOT / f"corpora/{size}/twin/seed={seed}"
        if not runs or not (twin / "COMPLETE").exists():
            continue
        labels = sorted(json.loads((ROOT / f"corpora/{size}/latent/seed={seed}/labels/cases.json").read_text())["cases"], key=lambda c: c["inject_time_s"])
        dirs = sorted(Path(runs[-1]).glob("case-*"), key=lambda d: json.loads((d / "window.json").read_text())["inject_time"])
        for d, lab in zip(dirs, labels):
            services = [s["name"] for s in json.loads((d / "services.json").read_text())["services"]]
            df = augment(d, twin, seed)
            kinds.append(lab["fault_kind"])
            for name, fn in methods:
                ranks[name].append(fn(df, d, services).index(lab["root_cause_component"]) + 1)
    n = len(kinds)
    print(f"{size}: {n} cases ({', '.join(f'{k} {kinds.count(k)}' for k in sorted(set(kinds)))})")
    for name, r in ranks.items():
        ac = [sum(x <= k for x in r) / n for k in range(1, 6)]
        print(f"{name:36s} AC@1 {ac[0]:.2f}  AC@3 {ac[2]:.2f}  Avg@5 {sum(ac) / 5:.3f}   ranks {r}")


if __name__ == "__main__":
    main(*sys.argv[1:])
