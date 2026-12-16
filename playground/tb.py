"""Small helpers for trying new discovery algorithms on a trace-bench corpus.

An algorithm is a function
    algo(corpus, train, read) -> {(src_token, dst_token): score}
where `train` and `read` are lists of traces (each a list of (op_id, outcome_name) in
completion order) and tokens are strings such as "4:5xx". `run` follows the paper's protocol:
scores from the validation split pick the threshold, scores from the test split are reported.
Scoring is done by the benchmark's own scorer.
"""
import glob
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from seq2causebench.constants import OUTCOME_NAMES
from seq2causebench.floorprior import column_to_op, op_pairs_from_prior
from tracebench.score import load_context, score_corpus

HERE = Path(__file__).resolve().parent
DEFAULT_CORPUS = HERE.parent / "trace-bench-review" / "data" / "xs-latent-seed0" / "corpus"
MAX_LEN = 64  # the paper reads at most 64 tokens per trace


class Corpus:
    def __init__(self, path=DEFAULT_CORPUS, grain="request"):
        self.path, self.grain = Path(path), grain
        self.alphabet = json.loads((self.path / "graphs" / "alphabet.json").read_text())
        self.tokens = [t["token"] for t in self.alphabet["tokens"]]
        self.outcomes_of = {}  # op_id -> outcome names that exist as tokens
        for t in self.alphabet["tokens"]:
            if t["op_id"] is None:  # a state token of the observable twin
                continue
            self.outcomes_of.setdefault(int(t["op_id"]), []).append(t["outcome"])
        prior = json.loads((self.path / "topology" / "prior.json").read_text())
        # {(callee_op, caller_op): call probability}; outcomes propagate callee -> caller
        self.call_pairs = op_pairs_from_prior(prior, column_to_op({**self.alphabet, "tokens": [t for t in self.alphabet["tokens"] if t["op_id"] is not None]}))
        self._context = load_context(self.path, grain)

    def traces(self, split):
        """Traces of a split: lists of (op_id, outcome_name), completion order."""
        pattern = str(self.path / "views" / f"end-{self.grain}" / "sequences" / f"split={split}" / "**" / "*.parquet")
        out = []
        for f in sorted(glob.glob(pattern, recursive=True)):
            t = pq.read_table(f, columns=["ops", "outcomes"]).to_pydict()
            for ops, outs in zip(t["ops"], t["outcomes"]):
                out.append([(int(o), OUTCOME_NAMES[int(c)]) for o, c in zip(ops[:MAX_LEN], outs[:MAX_LEN])])
        return out

    def starts(self, split):
        """Start time (ns) of every trace of a split, in the order of `traces`."""
        pattern = str(self.path / "views" / f"end-{self.grain}" / "sequences" / f"split={split}" / "**" / "*.parquet")
        return [s for f in sorted(glob.glob(pattern, recursive=True)) for s in pq.read_table(f, columns=["start_ns"]).to_pydict()["start_ns"]]

    def score(self, scores, tau):
        """Benchmark score of the edges whose score reaches tau."""
        pred = {"directed": [{"src": a, "dst": b, "score": float(s)} for (a, b), s in scores.items() if s >= tau],
                "bidirected": []}
        return score_corpus(self.path, pred, grain=self.grain, context=self._context)


def run(name, algo, corpus, taus=None):
    taus = np.round(np.concatenate([[0.0], np.geomspace(0.005, 0.95, 20)]), 4) if taus is None else taus
    train = corpus.traces("train")
    val_scores = algo(corpus, train, corpus.traces("val"))
    f1 = [corpus.score(val_scores, t)["directed"]["f1"] for t in taus]
    best = max(f1)
    tau = float(max(t for t, f in zip(taus, f1) if f == best))  # ties go to the larger threshold
    d = corpus.score(algo(corpus, train, corpus.traces("test")), tau)["directed"]
    print(f"{name:<28} tau={tau:<7} precision={d['precision']:.3f} recall={d['recall']:.3f} F1={d['f1']:.4f}")
    return d
