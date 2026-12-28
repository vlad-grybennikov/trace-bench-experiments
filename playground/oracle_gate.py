"""Oracle-gate test for a mixture of experts: is one graph per hidden regime better than one graph?

The gate is NOT learned. It reads the simulator's true hidden state (pool and endpoint health, from
the twin corpus of the same seed, at each trace's start) and assigns every observation to a regime.
One expert is fitted per regime with a method we already have, and the experts' scores are joined.
Everything is scored against the ordinary (latent) truth, so the numbers compare directly with
compare-xs.csv. If the oracle gate does not beat the ungated control, a learned gate cannot.

Gates (a regime is a key computed per trace and per ordered operation pair x -> y):
  none    one regime: the ungated control, same code and same data as the gated rows
  dst     (pool of y's service, health of y's endpoint)       up to 9 regimes per pair
  src     (pool of x's service, health of x's endpoint)       up to 9 regimes per pair
  trace   worst condition among the operations in the trace: nominal / tight-or-degraded /
          exhausted-or-failed                                  3 regimes

Experts and how they are joined:
  frequency   share of traces holding x in which y immediately follows       max over regimes
  lift        P(y after x | x) - P(y)   (algorithm D)                        max over regimes
  pruned      call graph pruned by an outcome-effect estimate (algorithm A)  max over regimes, and
              the regime-weighted mean (= adjusting for the hidden state)
  ngram       TRACE on a trigram model (algorithm C), one model per regime   max over occurrences
              (trace gate only: a language model needs one regime per trace)

    python oracle_gate.py [xs] [seed ...]        writes oracle-gate-<size>.csv
"""
import bisect
import csv
import glob
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

import twin
from tb import MAX_LEN, Corpus

ROOT = Path(__file__).resolve().parent.parent / "corpora"
MIN_SUPPORT = 20     # traces holding x in a regime before that regime's expert may vote
MIN_STRATUM = 10     # per side, for the effect estimate inside one regime
SEVERITY = {"free": 0, "healthy": 0, "na": 0, "tight": 1, "degraded": 1, "exhausted": 2, "failed": 2}
GATES = {
    "none": lambda reg, worst, a, b: 0,
    "dst": lambda reg, worst, a, b: reg[b],
    "src": lambda reg, worst, a, b: reg[a],
    "trace": lambda reg, worst, a, b: worst,
}


class Gate:
    """True hidden state per trace, from the twin corpus that shares the latent corpus's traces."""

    def __init__(self, size, seed, grain):
        self.twin = Corpus(ROOT / size / "twin" / f"seed={seed}", grain)
        self.timelines = twin.state_timelines(self.twin)
        ops = json.loads((self.twin.path / "instantiation.json").read_text())["topology"]["ops"]
        self.service = {int(o["id"]): int(o["service"]) for o in ops}
        self.ops = sorted(self.service)

    def _value(self, node, start):
        if node not in self.timelines:
            return "na"
        times, values, first = self.timelines[node]
        i = bisect.bisect_right(times, start)
        return values[i - 1] if i else first

    def at(self, start):
        """{op: (pool of its service, health of its endpoint)} at one instant."""
        return {o: (self._value(f"pool:{self.service[o]}", start), self._value(f"health:{o}", start)) for o in self.ops}

    def regimes(self, corpus, split):
        """Per trace of the split, in the order of corpus.traces: (per-op regime, worst severity in the trace)."""
        out = []
        for tr, start in zip(corpus.traces(split), corpus.starts(split)):
            reg = self.at(start)
            worst = max((SEVERITY[v] for o, _ in tr for v in reg[o]), default=0)
            out.append((reg, worst))
        return out

    def by_trace_id(self, corpus, split):
        """{trace_id: worst severity}, for code that reads sequences through the harness."""
        pattern = str(corpus.path / "views" / f"end-{corpus.grain}" / "sequences" / f"split={split}" / "**" / "*.parquet")
        ids = [t for f in sorted(glob.glob(pattern, recursive=True)) for t in pq.read_table(f, columns=["trace_id"]).to_pydict()["trace_id"]]
        return {t: w for t, (_, w) in zip(ids, self.regimes(corpus, split))}


def pair_experts(corpus, gate, traces, regimes, key):
    """Frequency and lift, one expert per regime, joined by the maximum over regimes that have
    at least MIN_SUPPORT traces holding x."""
    ops = gate.ops
    n_trace = Counter()   # (op_x, op_y, k)       traces in regime k
    n_x = Counter()       # (x, op_y, k)          ... holding x
    n_y = Counter()       # (op_x, y, k)          ... holding y
    n_adj = Counter()     # (x, y, k)             ... where y immediately follows x
    n_after = Counter()   # (x, y, k)             ... where y appears anywhere after x
    for tr, (reg, worst) in zip(traces, regimes):
        toks = [f"{o}:{c}" for o, c in tr]
        present = {}
        for (o, _), t in zip(tr, toks):
            present.setdefault(o, set()).add(t)
        k = {(a, b): key(reg, worst, a, b) for a in ops for b in ops if a != b}
        for (a, b), kk in k.items():
            n_trace[(a, b, kk)] += 1
            for x in present.get(a, ()):
                n_x[(x, b, kk)] += 1
            for y in present.get(b, ()):
                n_y[(a, y, kk)] += 1
        adj, after, seen = set(), set(), []
        for i, y in enumerate(toks):
            for j in seen:
                if tr[j][0] != tr[i][0]:
                    after.add((toks[j], y, k[(tr[j][0], tr[i][0])]))
            if i and tr[i - 1][0] != tr[i][0]:
                adj.add((toks[i - 1], y, k[(tr[i - 1][0], tr[i][0])]))
            seen.append(i)
        n_adj.update(adj); n_after.update(after)
    op = lambda t: int(t.split(":")[0])
    freq, lift = {}, {}
    for (x, y, kk), c in n_adj.items():
        d = n_x[(x, op(y), kk)]
        if d >= MIN_SUPPORT:
            freq[(x, y)] = max(freq.get((x, y), 0.0), c / d)
    for (x, y, kk), c in n_after.items():
        d = n_x[(x, op(y), kk)]
        if d >= MIN_SUPPORT:
            v = c / d - n_y[(op(x), y, kk)] / n_trace[(op(x), op(y), kk)]
            if v > 0:
                lift[(x, y)] = max(lift.get((x, y), 0.0), v)
    return freq, lift


def pruned_experts(corpus, traces, regimes, key):
    """Algorithm A inside each regime. Returns the two joins: maximum over regimes, and the
    regime-weighted mean (the effect adjusted for the gated state). A pair with no regime that has
    MIN_STRATUM traces on each side keeps its call probability, as in algorithm A."""
    both = {}  # (a, b, k) -> Counter[(oa, ob)]
    for tr, (reg, worst) in zip(traces, regimes):
        last = dict(tr)
        for (a, b) in corpus.call_pairs:
            if a in last and b in last:
                both.setdefault((a, b, key(reg, worst, a, b)), Counter())[(last[a], last[b])] += 1
    by_pair = {}
    for (a, b, k), c in both.items():
        by_pair.setdefault((a, b), []).append(c)
    smax, smean = {}, {}
    for (a, b), p_call in corpus.call_pairs.items():
        strata = by_pair.get((a, b), [])
        for oa in corpus.outcomes_of[a]:
            for ob in corpus.outcomes_of[b]:
                effects = []  # (effect, weight)
                for c in strata:
                    total = sum(c.values())
                    n_with = sum(n for (x, _), n in c.items() if x == oa)
                    n_without = total - n_with
                    if n_with >= MIN_STRATUM and n_without >= MIN_STRATUM:
                        hit_without = sum(n for (x, y), n in c.items() if x != oa and y == ob)
                        effects.append((abs(c[(oa, ob)] / n_with - hit_without / n_without), total))
                e = (f"{a}:{oa}", f"{b}:{ob}")
                if effects:
                    smax[e] = max(v for v, _ in effects)
                    smean[e] = sum(v * w for v, w in effects) / sum(w for _, w in effects)
                else:
                    smax[e] = smean[e] = p_call
    return smax, smean


def select_and_score(corpus, val_scores, test_scores, taus=None):
    """Threshold by validation F1 (ties to the larger threshold), test reported."""
    if taus is None:
        taus = np.round(np.concatenate([[0.0], np.geomspace(0.005, 0.95, 20)]), 4)
    f1 = [corpus.score(val_scores, t)["directed"]["f1"] for t in taus]
    tau = float(max(t for t, f in zip(taus, f1) if f == max(f1)))
    return corpus.score(test_scores, tau)["directed"]


def ngram_experts(corpus, gate, gated):
    """TRACE on a trigram model; with `gated`, one model per trace regime, each trace probed by the
    model of its own regime. Type score = maximum over occurrences, as in ngram_trace.py."""
    import contextlib
    import io

    import torch
    from seq2causebench.corpus import Corpus as HarnessCorpus
    from seq2causebench.data import SequenceStore
    from seq2causebench.engine import probe_columns, probe_sequence, seed_sequence
    from seq2causebench.project import sequence_cells
    from seq2causebench.vocab import Vocab

    from ngram_trace import H, NgramLM
    from run_trace import ARM, NOISE, PATH, PROBE

    hc = HarnessCorpus(str(corpus.path), "end", corpus.grain)
    vocab = Vocab.from_model_vocab(hc.vocab_json())
    size, seed = corpus.path.parts[-3], int(corpus.path.name.split("=")[1])
    fz = json.load(open(glob.glob(str(H / f"freezes/*-{size}-latent-s{seed}.json"))[0]))["cells"][f"trace/core/fixed/frozen/{corpus.grain}"]
    c, n_particles, g = fz["c"], fz["N"], fz["g"]
    stores = {s: SequenceStore.from_corpus(hc, s, vocab, MAX_LEN, n=0, mode="head", seed=0) for s in ("train", "val", "test")}
    regime = {s: [gate.by_trace_id(corpus, s)[t] if gated else 0 for t in stores[s].trace_ids] for s in stores}
    models = {}
    for r in sorted(set(regime["train"])):
        seqs = lambda s: [np.asarray(stores[s].get(i)) for i in range(len(stores[s])) if regime[s][i] == r]
        lm = NgramLM(seqs("train"), len(vocab))
        val = seqs("val")
        if val:
            losses = {}
            for a in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0):
                lm.set_alpha(a); losses[a] = lm.loss(val)
            lm.set_alpha(min(losses, key=losses.get))
        models[r] = lm
    fallback = models[max(models, key=lambda r: regime["train"].count(r))]
    columns = probe_columns(PROBE, NOISE)
    col = columns[ARM][PATH]

    def scores(split):
        best = {}
        for s in range(len(stores[split])):
            ids_np = stores[split].get(s)
            if len(ids_np) - c < 2:
                continue
            seed_sequence(seed, split, s)
            with contextlib.redirect_stdout(io.StringIO()):
                res = probe_sequence(PROBE, NOISE, models.get(regime[split][s], fallback), None,
                                     torch.as_tensor(np.asarray(ids_np), dtype=torch.long), c, g, n_particles, columns, "none")
            _, _, _, u, v, values = sequence_cells({col: res.matrices[col]}, np.asarray(ids_np[c:]), vocab, MAX_LEN - 1)
            for a, b, x in zip(u.tolist(), v.tolist(), values[col].tolist()):
                if x > best.get((a, b), -np.inf):
                    best[(a, b)] = x
        return {(vocab.token_string(a), vocab.token_string(b)): x for (a, b), x in best.items()}

    val, test = scores("val"), scores("test")
    taus = np.unique(np.concatenate([[0.0], np.quantile(list(val.values()), np.linspace(0.02, 0.98, 49))]))
    return select_and_score(corpus, val, test, taus), {r: regime["train"].count(r) for r in models}


def main():
    size = sys.argv[1] if len(sys.argv) > 1 else "xs"
    seeds = [int(s) for s in sys.argv[2:]] or sorted(int(p.name.split("=")[1]) for p in (ROOT / size / "twin").glob("seed=*") if (p / "COMPLETE").exists())
    rows = []
    for seed in seeds:
        for grain in ("request", "session"):
            corpus = Corpus(ROOT / size / "latent" / f"seed={seed}", grain)
            gate = Gate(size, seed, grain)
            tr = {s: corpus.traces(s) for s in ("train", "val", "test")}
            rg = {s: gate.regimes(corpus, s) for s in tr}
            assert corpus.starts("test") == gate.twin.starts("test"), "latent and twin traces differ"
            for name, key in GATES.items():
                out = {}
                for split in ("val", "test"):  # each expert is counted on train + the split being read
                    traces, regs = tr["train"] + tr[split], rg["train"] + rg[split]
                    f, l = pair_experts(corpus, gate, traces, regs, key)
                    pmax, pmean = pruned_experts(corpus, tr["train"], rg["train"], key)
                    out[split] = {"frequency": f, "lift": l, "pruned (max)": pmax, "pruned (mean)": pmean}
                for expert in out["val"]:
                    d = select_and_score(corpus, out["val"][expert], out["test"][expert])
                    rows.append((seed, grain, expert, name, d["precision"], d["recall"], d["f1"]))
            for name, gated in (("none", False), ("trace", True)):
                d, sizes = ngram_experts(corpus, gate, gated)
                rows.append((seed, grain, "ngram TRACE", name, d["precision"], d["recall"], d["f1"]))
            shares = Counter(w for _, w in rg["train"])
            print(f"seed {seed} {grain}: trace regimes nominal/mild/severe = "
                  + " / ".join(f"{shares[i] / len(rg['train']):.2f}" for i in range(3)), flush=True)
    suffix = "-s" + "".join(map(str, seeds)) if len(sys.argv) > 2 else ""
    with open(f"oracle-gate-{size}{suffix}.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([("seed", "grain", "expert", "gate", "precision", "recall", "f1")] + rows)
    print(f"\n{size}: mean over {len(seeds)} seeds, precision / recall / F1")
    print(f"{'expert':16s} {'gate':6s} {'request':>22s} {'session':>22s}")
    for expert in ("frequency", "lift", "pruned (max)", "pruned (mean)", "ngram TRACE"):
        for name in GATES:
            cells = []
            for grain in ("request", "session"):
                r = [x for x in rows if x[1] == grain and x[2] == expert and x[3] == name]
                cells.append(" / ".join(f"{sum(x[i] for x in r) / len(r):.3f}" for i in (4, 5, 6)) if r else "")
            if any(cells):
                print(f"{expert:16s} {name:6s} {cells[0]:>22s} {cells[1]:>22s}")


if __name__ == "__main__":
    main()
