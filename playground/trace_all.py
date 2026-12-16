"""TRACE on every local corpus of one size that has a trained backbone, both grains, with the
paper's frozen settings (context, particles, guidance, threshold) for that corpus, next to the
paper's recorded per-seed F1.

    python trace_all.py [xs|s|m|l] [seed ...]
"""
import glob
import json
import sys
from pathlib import Path

from seq2causebench.corpus import Corpus as HarnessCorpus
from seq2causebench.engine import load_backbone
from seq2causebench.vocab import Vocab

from run_trace import type_scores
from tb import Corpus

size = sys.argv[1] if len(sys.argv) > 1 else "xs"
H = Path(__file__).resolve().parent.parent / "trace-bench-review/benchmarks/trace-bench"
paper = json.load(open(H / f"tables/{size}-latent/{size}-latent.json"))["cells"]
CELL = "trace/core/fixed/frozen"
# the paper's test read: every trace at xs; the first 20,000 request / 10,000 session traces from s up
N_TEST = {"request": 0, "session": 0} if size == "xs" else {"request": 20000, "session": 10000}
SEEDS = [int(x) for x in sys.argv[2:]] or range(5)
rows = []
for seed in SEEDS:
    corpus = H / f"corpora/instances/{size}/latent/seed={seed}"
    freeze = json.load(open(glob.glob(str(H / f"freezes/*-{size}-latent-s{seed}.json"))[0]))
    step = freeze["diagnostics"]["model_choice"]["step"]
    model = H / f"out/local-{size}-s{seed}/pretrain/checkpoint-{step:07d}"
    if not (model / "model.safetensors").exists():
        print(f"seed {seed}: no local backbone at step {step}, skipped")
        continue
    hf_model, adapter, _ = load_backbone(str(model), "cpu")
    for grain in ("request", "session"):
        f = freeze["cells"][f"{CELL}/{grain}"]
        hc = HarnessCorpus(str(corpus), "end", grain)
        vocab = Vocab.from_model_vocab(hc.vocab_json())
        scores = type_scores(hf_model, adapter, hc, vocab, "test", f["c"], f["N"], seed=seed, g=f["g"], n=N_TEST[grain])
        d = Corpus(corpus, grain).score(scores, f["tau"])["directed"]
        rec = paper[f"{CELL}/{grain}"]
        ref = rec["metrics"]["directed.f1"]["values"][rec["seeds"].index(seed)]
        rows.append((seed, grain, f["c"], f["N"], f["tau"], d["precision"], d["recall"], d["f1"], ref))
        print(f"seed {seed} {grain:8s} c={f['c']} N={f['N']:<2d} tau={f['tau']:<7g} "
              f"P {d['precision']:.3f} R {d['recall']:.3f} F1 {d['f1']:.4f} | paper F1 {ref:.4f}", flush=True)
for grain in ("request", "session"):
    r = [x for x in rows if x[1] == grain]
    if r:
        print(f"{grain}: local mean F1 {sum(x[7] for x in r)/len(r):.4f}, paper mean {sum(x[8] for x in r)/len(r):.4f} over {len(r)} seeds")
