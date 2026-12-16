"""Run TRACE (seq2cause, through the harness's own engine adapter) on a corpus and score it.

    python run_trace.py <model dir> [--corpus DIR] [--context 2] [--particles 8]

Uses the paper's "as released" configuration for the summary graph: library ("core") estimator,
information gain, noise drawn over real event ids, type-level score = maximum over occurrences.
The threshold is selected on the validation split and applied once to the test split.
This is a local re-run, outside the harness's freeze and staging checks.
"""
import argparse
import contextlib
import io
import time

import numpy as np
import torch
from seq2causebench.corpus import Corpus as HarnessCorpus
from seq2causebench.data import SequenceStore
from seq2causebench.engine import load_backbone, probe_columns, probe_sequence, seed_sequence
from seq2causebench.project import sequence_cells
from seq2causebench.vocab import Vocab

from tb import DEFAULT_CORPUS, MAX_LEN, Corpus

PROBE, NOISE, ARM, PATH = "core", "real", "trace/core", "fixed"


def type_scores(hf_model, adapter, harness_corpus, vocab, split, c, n_particles, seed=0, g=None, n=0):
    """{(src_token, dst_token): max information gain over every occurrence in the split}."""
    store = SequenceStore.from_corpus(harness_corpus, split, vocab, MAX_LEN, n=n, mode="head", seed=seed)
    columns = probe_columns(PROBE, NOISE)
    col = columns[ARM][PATH]
    g = c if g is None else g
    best = {}
    t0 = time.monotonic()
    for s in range(len(store)):
        ids_np = store.get(s)
        if len(ids_np) - c < 2:
            continue
        ids = torch.as_tensor(np.asarray(ids_np), dtype=torch.long)
        seed_sequence(seed, split, s)
        with contextlib.redirect_stdout(io.StringIO()):  # the package prints a timing line per call
            res = probe_sequence(PROBE, NOISE, hf_model, adapter, ids, c, g, n_particles, columns, "none")
        _, _, _, u, v, values = sequence_cells({col: res.matrices[col]}, np.asarray(ids_np[c:]), vocab, MAX_LEN - 1)
        for a, b, x in zip(u.tolist(), v.tolist(), values[col].tolist()):
            if x > best.get((a, b), -np.inf):
                best[(a, b)] = x
    print(f"  probed {len(store)} {split} traces in {time.monotonic() - t0:.0f} s, {len(best)} type pairs scored")
    return {(vocab.token_string(a), vocab.token_string(b)): x for (a, b), x in best.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    ap.add_argument("--grain", default="request", choices=["request", "session"])
    ap.add_argument("--context", type=int, default=2)
    ap.add_argument("--particles", type=int, default=8)
    ap.add_argument("--paper-tau", type=float, default=None, help="also score test at this fixed threshold")
    args = ap.parse_args()

    hf_model, adapter, sha = load_backbone(args.model, "cpu")
    hc = HarnessCorpus(args.corpus, "end", args.grain)
    vocab = Vocab.from_model_vocab(hc.vocab_json())
    scorer = Corpus(args.corpus, args.grain)
    print(f"model {sha[:12]}  context {args.context}  particles {args.particles}  grain {args.grain}")

    val = type_scores(hf_model, adapter, hc, vocab, "val", args.context, args.particles)
    taus = np.unique(np.concatenate([[0.0], np.quantile(list(val.values()), np.linspace(0.02, 0.98, 49))]))
    f1 = [scorer.score(val, t)["directed"]["f1"] for t in taus]
    tau = float(max(t for t, f in zip(taus, f1) if f == max(f1)))

    test = type_scores(hf_model, adapter, hc, vocab, "test", args.context, args.particles)
    for label, t in [("validation-selected", tau)] + ([("paper's frozen", args.paper_tau)] if args.paper_tau is not None else []):
        d = scorer.score(test, t)["directed"]
        print(f"TRACE, {label} tau={t:.6g}: precision={d['precision']:.3f} recall={d['recall']:.3f} "
              f"F1={d['f1']:.4f} (tp {d['tp']}, fp {d['fp']}, fn {d['fn']})")


if __name__ == "__main__":
    main()
