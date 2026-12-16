"""Example algorithms on the xs seed-0 corpus. Run:  python algorithms.py

The first two re-implement the paper's reference and frequency baseline as a sanity check
(the harness's own numbers for this corpus are F1 0.8404 and 0.3614). Add your own below.
"""
from collections import Counter

from tb import Corpus, run


def call_graph_reference(corpus, train, read):
    """Every call edge reversed, on every outcome pair, scored by its call probability."""
    return {(f"{a}:{oa}", f"{b}:{ob}"): p
            for (a, b), p in corpus.call_pairs.items()
            for oa in corpus.outcomes_of[a] for ob in corpus.outcomes_of[b]}


def frequency_baseline(corpus, train, read):
    """Share of traces containing x in which x' immediately follows x (different operation)."""
    n_tok, n_pair = Counter(), Counter()
    for tr in read:
        toks = [f"{o}:{c}" for o, c in tr]
        n_tok.update(set(toks))
        n_pair.update({(x, y) for (x, y), (ox, oy) in zip(zip(toks, toks[1:]), zip(tr, tr[1:])) if ox[0] != oy[0]})
    return {(x, y): n / n_tok[x] for (x, y), n in n_pair.items()}


def pruned_call_graph(corpus, train, read, min_support=20):
    """Call graph as prior, pruned by an empirical effect estimate from the train split.

    For a call pair (callee a, caller b) and tokens a:oa -> b:ob, the score is
    |P(b ends ob | a ended oa) - P(b ends ob | a ended otherwise)| over traces holding both.
    With fewer than `min_support` traces on either side the call probability is kept.
    """
    both = {pair: Counter() for pair in corpus.call_pairs}  # (oa, ob) counts over traces holding both ops
    for tr in train:
        last = dict(tr)  # final attempt of each operation in the trace
        for (a, b) in corpus.call_pairs:
            if a in last and b in last:
                both[(a, b)][(last[a], last[b])] += 1
    scores = {}
    for (a, b), p_call in corpus.call_pairs.items():
        c = both[(a, b)]
        total = sum(c.values())
        for oa in corpus.outcomes_of[a]:
            n_with = sum(n for (x, _), n in c.items() if x == oa)
            n_without = total - n_with
            for ob in corpus.outcomes_of[b]:
                if n_with < min_support or n_without < min_support:
                    s = p_call
                else:
                    hit_with = c[(oa, ob)]
                    hit_without = sum(n for (x, y), n in c.items() if x != oa and y == ob)
                    s = abs(hit_with / n_with - hit_without / n_without)
                scores[(f"{a}:{oa}", f"{b}:{ob}")] = s
    return scores


def session_rule(corpus, train, read):
    """B. Call graph plus one rule for what the call graph cannot hold: an edge from a gateway (BFF)
    or client token to the token that immediately follows it, scored by the frequency baseline
    counted over the train split and the split being read. This carries journey steps, the
    gateway-to-client pair and a step's effect on the next step's calls. (Retry edges, same
    operation on both ends, are not part of the scored directed truth and are left out.)"""
    scores = dict(call_graph_reference(corpus, train, read))
    edge_ops = {int(t["op_id"]) for t in corpus.alphabet["tokens"] if t["kind"] in (0, 2)}
    for (x, y), s in frequency_baseline(corpus, train, train + read).items():
        if int(x.split(":")[0]) in edge_ops:
            scores[(x, y)] = max(s, scores.get((x, y), 0.0))
    return scores


def cooccurrence_lift(corpus, train, read):
    """D. Trace-only: how much more often y appears later in a trace that holds x than in any trace,
    P(y after x | x in trace) - P(y in trace), at any distance, different operations only.
    Counted over the train split and the split being read."""
    n_tok, n_after = Counter(), Counter()
    traces = train + read
    for tr in traces:
        toks = [f"{o}:{c}" for o, c in tr]
        n_tok.update(set(toks))
        seen, pairs = [], set()
        for i, y in enumerate(toks):
            for j in seen:
                if tr[j][0] != tr[i][0]:
                    pairs.add((toks[j], y))
            seen.append(i)
        n_after.update(pairs)
    n = len(traces)
    return {(x, y): c / n_tok[x] - n_tok[y] / n for (x, y), c in n_after.items() if c / n_tok[x] > n_tok[y] / n}


def cascade_like(corpus, train, read, max_gap=16):
    """F. A simplified discovery method in the style of CASCADE (Cueppers et al., 2024); not the
    authors' code. Every event is either background or caused by one individual earlier event of a
    parent type. An edge x -> y is added greedily when attributing y events to their nearest free
    preceding x event shortens the description of the data (log-likelihood gain minus a model cost),
    each y event is explained by at most one parent, and the type graph stays acyclic. Delays are
    position gaps within the trace (geometric). Score of an accepted edge: share of x events that
    trigger a y. Train and read split together."""
    import math
    traces = [[f"{o}:{c}" for o, c in tr] for tr in train + read]
    ops = [[o for o, _ in tr] for tr in train + read]
    n_pos = sum(len(t) for t in traces)
    n_tok = Counter(t for tr in traces for t in tr)
    matches = {}  # (x, y) -> [(trace, y position, gap)]
    for ti, toks in enumerate(traces):
        where = {}
        for i, t in enumerate(toks):
            where.setdefault(t, []).append(i)
        for y, ypos in where.items():
            for x, xpos in where.items():
                if x == y or ops[ti][xpos[0]] == ops[ti][ypos[0]]:
                    continue
                free = list(xpos)
                for q in ypos:  # nearest free preceding x within max_gap
                    cand = [j for j in free if j < q and q - j <= max_gap]
                    if cand:
                        j = cand[-1]; free.remove(j)
                        matches.setdefault((x, y), []).append((ti, q, q - j))

    def gain(x, y, ms):
        m = len(ms)
        if m < 5:
            return -1.0, 0.0
        alpha = min(m / n_tok[x], 1 - 1e-9)
        mean_gap = sum(g for _, _, g in ms) / m
        p = min(1.0 / mean_gap, 1 - 1e-9)  # geometric delay
        rho = n_tok[y] / n_pos             # background rate of y per position
        ll = sum(math.log2(alpha * p * (1 - p) ** (g - 1)) - math.log2(rho) for _, _, g in ms)
        ll += (n_tok[x] - m) * math.log2(1 - alpha)
        cost = 2 * math.log2(len(n_tok)) + math.log2(max(n_tok[x], 2)) + math.log2(max_gap)
        return ll - cost, alpha

    first = sorted(((gain(x, y, ms)[0], x, y) for (x, y), ms in matches.items()), reverse=True)
    explained, parents, scores = set(), {}, {}

    def reaches(a, b):  # is b reachable from a along accepted edges
        stack, seen = [a], set()
        while stack:
            u = stack.pop()
            if u == b:
                return True
            if u not in seen:
                seen.add(u); stack.extend(parents.get(u, ()))
        return False

    for g0, x, y in first:
        if g0 <= 0:
            break
        ms = [m for m in matches[(x, y)] if (m[0], m[1]) not in explained]
        g, alpha = gain(x, y, ms)
        if g <= 0 or reaches(x, y):   # parents maps child -> its parents; x reachable-from-y check
            continue
        parents.setdefault(y, set()).add(x)
        explained.update((m[0], m[1]) for m in ms)
        scores[(x, y)] = alpha
    return scores


if __name__ == "__main__":
    import sys
    # optional argument: a corpus folder, e.g. ../corpora/xs/latent/seed=1
    corpus = Corpus(sys.argv[1]) if len(sys.argv) > 1 else Corpus()
    run("call graph (reference)", call_graph_reference, corpus)
    run("frequency baseline", frequency_baseline, corpus)
    run("pruned call graph", pruned_call_graph, corpus)
