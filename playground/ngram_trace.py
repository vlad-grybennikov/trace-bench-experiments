"""C. TRACE with an n-gram backbone instead of the transformer.

The model is an interpolated trigram (Dirichlet back-off: trigram -> bigram -> unigram) counted on
the train split; the back-off weight is chosen by validation loss. It is wrapped so that the
harness's TRACE probe (seq2causebench.engine, the same code path as run_trace.py) can call it like
the transformer. Nothing is trained by gradient descent.

    python ngram_trace.py [corpus dir] [request|session]
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch
from seq2causebench.corpus import Corpus as HarnessCorpus
from seq2causebench.data import SequenceStore
from seq2causebench.vocab import Vocab

from run_trace import type_scores
from tb import DEFAULT_CORPUS, MAX_LEN, Corpus

H = Path(__file__).resolve().parent.parent / "trace-bench-review/benchmarks/trace-bench"


class _Out(dict):
    __getattr__ = dict.__getitem__


class NgramLM:
    """Causal language model interface: logits[:, t] is the distribution of token t+1."""

    def __init__(self, sequences, vocab_size, alpha=1.0):
        V = vocab_size
        self.device = torch.device("cpu")
        self.config = type("Config", (), {"vocab_size": V})()
        c1 = np.ones(V); c2 = np.zeros((V, V)); c3 = np.zeros((V, V, V), dtype=np.float32)
        for s in sequences:
            s = np.asarray(s)
            np.add.at(c1, s, 1)
            np.add.at(c2, (s[:-1], s[1:]), 1)
            np.add.at(c3, (s[:-2], s[1:-1], s[2:]), 1)
        self.counts = (c1, c2, c3)
        self.set_alpha(alpha)

    def set_alpha(self, alpha):
        c1, c2, c3 = self.counts
        p1 = c1 / c1.sum()
        p2 = (c2 + alpha * p1) / (c2.sum(1, keepdims=True) + alpha)
        p3 = (c3 + alpha * p2[None]) / (c3.sum(2, keepdims=True) + alpha)
        self.l2 = torch.as_tensor(np.log(p2), dtype=torch.float32)
        self.l3 = torch.as_tensor(np.log(p3), dtype=torch.float32)

    def eval(self):
        return self

    @torch.no_grad()
    def __call__(self, input_ids=None, attention_mask=None, **_):
        ids = input_ids
        logits = self.l2[ids]                                  # [B, L, V]: position 0 has one token of context
        if ids.shape[1] > 1:
            logits = logits.clone()
            logits[:, 1:] = self.l3[ids[:, :-1], ids[:, 1:]]
        return _Out(logits=logits)

    def loss(self, sequences):
        tot, n = 0.0, 0
        for s in sequences:
            ids = torch.as_tensor(np.asarray(s), dtype=torch.long)[None]
            lp = torch.log_softmax(self(input_ids=ids).logits[0, :-1], -1)
            tot -= lp.gather(1, ids[0, 1:, None]).sum().item(); n += ids.shape[1] - 1
        return tot / max(n, 1)


def fit(hc, vocab):
    """The n-gram model of a corpus, back-off weight chosen on the validation split."""
    seqs = lambda split: [np.asarray(st.get(i)) for st in [SequenceStore.from_corpus(hc, split, vocab, MAX_LEN, n=0, mode="head", seed=0)] for i in range(len(st))]
    train, val = seqs("train"), seqs("val")
    lm = NgramLM(train, hc_vocab_size(hc))
    losses = {}
    for a in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0):
        lm.set_alpha(a); losses[a] = lm.loss(val)
    best = min(losses, key=losses.get); lm.set_alpha(best)
    return lm, best, losses[best]


def hc_vocab_size(hc):
    return len(Vocab.from_model_vocab(hc.vocab_json()))


def ngram_trace(corpus_dir, grain, c=None, n_particles=None, g=None, seed=0, quiet=False):
    """Directed scores of TRACE on an n-gram backbone: validation picks tau, test is reported."""
    hc = HarnessCorpus(str(corpus_dir), "end", grain)
    vocab = Vocab.from_model_vocab(hc.vocab_json())
    lm, alpha, val_loss = fit(hc, vocab)
    if c is None:  # the paper's frozen context / particles for the latent corpus of the same size and seed
        size, seed = Path(corpus_dir).parts[-3], int(Path(corpus_dir).name.split("=")[1])
        f = json.load(open(glob.glob(str(H / f"freezes/*-{size}-latent-s{seed}.json"))[0]))["cells"][f"trace/core/fixed/frozen/{grain}"]
        c, n_particles, g = f["c"], f["N"], f["g"]
    scorer = Corpus(corpus_dir, grain)
    val = type_scores(lm, None, hc, vocab, "val", c, n_particles, seed=seed, g=g)
    taus = np.unique(np.concatenate([[0.0], np.quantile(list(val.values()), np.linspace(0.02, 0.98, 49))]))
    f1 = [scorer.score(val, t)["directed"]["f1"] for t in taus]
    tau = float(max(t for t, f in zip(taus, f1) if f == max(f1)))
    d = scorer.score(type_scores(lm, None, hc, vocab, "test", c, n_particles, seed=seed, g=g), tau)["directed"]
    if not quiet:
        print(f"n-gram TRACE  alpha={alpha} val_loss={val_loss:.4f} c={c} N={n_particles} tau={tau:.4g} "
              f"precision={d['precision']:.3f} recall={d['recall']:.3f} F1={d['f1']:.4f}")
    return d, val_loss


if __name__ == "__main__":
    ngram_trace(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CORPUS, sys.argv[2] if len(sys.argv) > 2 else "request")
