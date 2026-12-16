"""PMCDTrace-style discovery (arXiv 2611.38677, Nov 2026), my own implementation from the paper's
equations; the authors publish no code.

Model: a Hawkes process over event types with a piecewise-constant two-scale kernel. An earlier
event of type u raises the rate of type v by tau*As[u,v] while the lag is below delta (short term)
and by (1-tau)*Al[u,v] afterwards (long term), only between "devices" within k hops of the
topology. Loss = negative log-likelihood + L1 on the fused matrix + the acyclicity penalty
trace((I + beta*A.A)^V) - V + an alignment penalty |As - Al|. Readout: A = tau*As + (1-tau)*Al.

Mapping to trace-bench (my choices, the paper is about telecom alarms):
  event type = (operation, outcome) token, device = operation, topology = the call graph
  (k = 1, the hop setting the paper's other prior-informed arms use here);
  event time = completion time inside its trace; influence only within a trace;
  delta = the median lag between events of a trace (time is rescaled so delta = 1); the long scale runs to the end of the trace.
The paper's penalty weights (5e3) belong to its unnormalised likelihood; here the likelihood is
averaged per event and the weights are LAMBDA below. Parameters the paper does not state (beta,
initial values) are set here. So this is a reading of the method, not a replication.

    python pmcd.py [corpus dir] [request|session]
"""
import glob
import sys

import numpy as np
import pyarrow.parquet as pq
import torch
from seq2causebench.constants import OUTCOME_NAMES

from tb import DEFAULT_CORPUS, MAX_LEN, Corpus, run

TAU, LR, ITERS, BETA = 0.8, 0.005, 3000, 1.0
LAMBDA = {"sparse": 1e-3, "acyclic": 1e-2, "align": 1e-3}


def timed(corpus, split):
    """Per trace: (token strings, completion times in seconds), completion order."""
    pattern = str(corpus.path / "views" / f"end-{corpus.grain}" / "sequences" / f"split={split}" / "**" / "*.parquet")
    out = []
    for f in sorted(glob.glob(pattern, recursive=True)):
        t = pq.read_table(f, columns=["ops", "outcomes", "offsets", "durations"]).to_pydict()
        for ops, outs, off, dur in zip(t["ops"], t["outcomes"], t["offsets"], t["durations"]):
            toks = [f"{int(o)}:{OUTCOME_NAMES[int(c)]}" for o, c in zip(ops[:MAX_LEN], outs[:MAX_LEN])]
            out.append((toks, [(a + b) / 1e9 for a, b in zip(off[:MAX_LEN], dur[:MAX_LEN])]))
    return out


def fit(corpus, traces, seed=0, iters=ITERS):
    toks = corpus.tokens
    idx = {t: i for i, t in enumerate(toks)}
    V = len(toks)
    op = [t.split(":")[0] for t in toks]
    pairs = {(str(a), str(b)) for (a, b) in corpus.call_pairs} | {(str(b), str(a)) for (a, b) in corpus.call_pairs}
    mask = torch.tensor([[1.0 if (op[u], op[v]) in pairs else 0.0 for v in range(V)] for u in range(V)])
    lags = [t[j] - t[i] for _, t in traces[:2000] for i in range(len(t)) for j in range(i + 1, len(t))]
    unit = float(np.median(lags)) if lags else 1.0      # time is measured in units of delta, so rates are O(1)
    traces = [(tk, [x / unit for x in tm]) for tk, tm in traces]
    delta = 1.0
    # sufficient statistics: per target event the counts of earlier in-trace events by type and scale,
    # and per source type the total exposure time at each scale
    rows_s, rows_l, tgt = [], [], []
    expo_s, expo_l, total_t, n_type = np.zeros(V), np.zeros(V), 0.0, np.zeros(V)
    for tk, tm in traces:
        ids = [idx[x] for x in tk if x in idx]
        if len(ids) != len(tk):
            continue
        end = max(tm) if tm else 0.0
        total_t += max(end - min(tm), 1e-3) if tm else 0.0
        for q, (v, tq) in enumerate(zip(ids, tm)):
            cs, cl = np.zeros(V, dtype=np.float32), np.zeros(V, dtype=np.float32)
            for u, tj in zip(ids[:q], tm[:q]):
                (cs if tq - tj < delta else cl)[u] += 1
            rows_s.append(cs); rows_l.append(cl); tgt.append(v); n_type[v] += 1
            rem = max(end - tq, 0.0)
            expo_s[v] += min(rem, delta); expo_l[v] += max(rem - delta, 0.0)
    CS, CL = torch.tensor(np.array(rows_s)), torch.tensor(np.array(rows_l))
    tgt = torch.tensor(tgt)
    ES, EL = torch.tensor(expo_s, dtype=torch.float32), torch.tensor(expo_l, dtype=torch.float32)
    n = len(tgt)
    torch.manual_seed(seed)
    raw_s = torch.nn.Parameter(torch.full((V, V), -3.0)); raw_l = torch.nn.Parameter(torch.full((V, V), -3.0))
    raw_mu = torch.nn.Parameter(torch.log(torch.expm1(torch.tensor(n_type / max(total_t, 1e-3) * 0.5 + 1e-3, dtype=torch.float32))))
    opt = torch.optim.Adam([raw_s, raw_l, raw_mu], lr=LR)
    sp = torch.nn.functional.softplus
    eye = torch.eye(V)
    for _ in range(iters):
        As, Al, mu = sp(raw_s) * mask, sp(raw_l) * mask, sp(raw_mu)
        lam = mu[tgt] + TAU * (CS * As[:, tgt].T).sum(1) + (1 - TAU) * (CL * Al[:, tgt].T).sum(1)
        comp = total_t * mu.sum() + TAU * (ES[:, None] * As).sum() + (1 - TAU) * (EL[:, None] * Al).sum()
        fused = TAU * As + (1 - TAU) * Al
        acyc = torch.trace(torch.linalg.matrix_power(eye + BETA * fused * fused / V, V)) - V
        loss = (-(torch.log(lam + 1e-12).sum() - comp) / n + LAMBDA["sparse"] * fused.abs().sum()
                + LAMBDA["acyclic"] * acyc + LAMBDA["align"] * (As - Al).abs().sum())
        opt.zero_grad(); loss.backward(); opt.step()
    fused = (TAU * sp(raw_s) + (1 - TAU) * sp(raw_l)) * mask
    A = (fused / fused.max()).detach().numpy()
    return {(toks[u], toks[v]): float(A[u, v]) for u in range(V) for v in range(V) if mask[u, v] > 0 and A[u, v] > 0}


def pmcd(corpus, train, read, _cache={}):
    """tb.run signature. One fit on the train split serves the validation and the test read."""
    key = (str(corpus.path), corpus.grain)
    if key not in _cache:
        _cache[key] = fit(corpus, timed(corpus, "train"))
    return _cache[key]


if __name__ == "__main__":
    c = Corpus(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CORPUS, sys.argv[2] if len(sys.argv) > 2 else "request")
    run("PMCDTrace-style", pmcd, c)
