"""E. The observable twin: the same traces, with the hidden state variables written out.

The twin's truth holds the latent corpus's event-to-event edges plus state-to-event edges, and no
bidirected ones. The sequence views carry events only, so the state in effect at each trace's start
is read from raw/*/state.jsonl.gz. Two ways to use it:
  state_effect   call graph + an edge state=value -> event when the event's outcome distribution
                 shifts with that state value (the estimator of algorithm A applied to state)
  state_lift     co-occurrence lift (algorithm D) + the same lift from state values to events
"""
import bisect
import glob
import gzip
import json
from collections import Counter
from datetime import datetime, timezone

import algorithms as A


def state_timelines(corpus):
    """{node: (sorted change times in ns, values after each change, initial value)}"""
    ev = []
    for f in sorted(glob.glob(str(corpus.path / "raw" / "shard=*" / "state.jsonl.gz"))):
        with gzip.open(f, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                t = datetime.strptime(r["ts"], "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=timezone.utc)
                ev.append((int(t.timestamp() * 1000) * 1_000_000, r["node"], r["value"], r["previous"]))
    ev.sort()
    out = {}
    for ts, node, value, prev in ev:
        times, values, _ = out.setdefault(node, ([], [], prev))
        times.append(ts); values.append(value)
    return out


def states_of(corpus, split, timelines):
    """Per trace of the split: the set of state tokens in effect at its start."""
    known = set(corpus.tokens)
    res = []
    for start in corpus.starts(split):
        toks = set()
        for node, (times, values, first) in timelines.items():
            i = bisect.bisect_right(times, start)
            tok = f"state:{node}={values[i - 1] if i else first}"
            if tok in known:
                toks.add(tok)
        res.append(toks)
    return res


def make(corpus):
    """The two twin algorithms for one corpus (they need trace start times, so they close over it)."""
    tl = state_timelines(corpus)
    cache = {}

    def states(split):
        if split not in cache:
            cache[split] = states_of(corpus, split, tl)
        return cache[split]

    order = iter(["val", "test"])

    def state_effect(corpus_, train, read, min_support=20):
        scores = dict(A.call_graph_reference(corpus_, train, read))
        n = Counter(); hit = Counter(); tot = Counter()
        for tr, st in zip(train, states("train")):
            last = dict(tr)
            for b, ob in last.items():
                tot[b] += 1; hit[(b, ob)] += 1
                for s in st:
                    n[(s, b)] += 1; hit[(s, b, ob)] += 1
        for (s, b), n_with in n.items():
            n_without = tot[b] - n_with
            if n_with < min_support or n_without < min_support:
                continue
            for ob in corpus_.outcomes_of[b]:
                d = abs(hit[(s, b, ob)] / n_with - (hit[(b, ob)] - hit[(s, b, ob)]) / n_without)
                scores[(s, f"{b}:{ob}")] = d
        return scores

    def state_lift(corpus_, train, read):
        split = next(order)
        scores = dict(A.cooccurrence_lift(corpus_, train, read))
        traces = train + read
        sts = states("train") + states(split)
        n_s, n_y, n_sy = Counter(), Counter(), Counter()
        for tr, st in zip(traces, sts):
            ys = {f"{o}:{c}" for o, c in tr}
            n_y.update(ys); n_s.update(st)
            n_sy.update((s, y) for s in st for y in ys)
        total = len(traces)
        for (s, y), c in n_sy.items():
            lift = c / n_s[s] - n_y[y] / total
            if lift > 0:
                scores[(s, y)] = lift
        return scores

    return state_effect, state_lift
