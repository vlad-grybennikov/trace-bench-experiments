"""Toy call-graph-decay experiment.

A deliberately small stand-in for the trace-bench generator, NOT the generator itself:
layered call graph with per-edge call probability and propagation strength (0 = non-critical),
binary outcomes (ok / fail), worst-of style propagation, one hidden state per service.

A "deployment" mutates a fraction rho of call edges. We then score what was known before
the deployment against the truth after it.
"""
import argparse
import csv
import numpy as np

THETA = 0.05  # strength threshold, as in the paper


class System:
    def __init__(self, rng, n_bff=8, n_services=10, n_endpoints=5):
        self.layer, self.service = [], []
        for _ in range(n_bff):
            self.layer.append(0); self.service.append(0)
        for s in range(n_services):
            lay = 1 + s % 3
            for _ in range(n_endpoints):
                self.layer.append(lay); self.service.append(1 + s)
        self.layer = np.array(self.layer); self.service = np.array(self.service)
        self.n = len(self.layer)
        self.own_fail = rng.uniform(0.02, 0.08, self.n)
        self.edges = {}  # (caller, callee) -> [call_prob, propagation strength]
        for u in range(self.n):
            if self.layer[u] == 3:
                continue
            for v in rng.choice(self._deeper(u), size=rng.integers(1, 4), replace=False):
                self.edges[(u, int(v))] = self._new_edge(rng)

    def _deeper(self, u):
        return np.flatnonzero(self.layer > self.layer[u])

    @staticmethod
    def _new_edge(rng):
        w = 0.0 if rng.random() < 0.3 else rng.uniform(THETA, 1.0)  # 30 % non-critical
        return [rng.uniform(0.2, 1.0), w]

    def copy(self):
        import copy
        return copy.deepcopy(self)

    def deploy(self, rng, rho):
        """Mutate a fraction rho of call edges; returns the new system."""
        new = self.copy()
        keys = list(new.edges)
        k = int(round(rho * len(keys)))
        for i in rng.choice(len(keys), size=k, replace=False):
            u, v = keys[i]
            kind = rng.choice(["remove", "retarget", "reweight", "criticality"])
            if kind == "remove":
                del new.edges[(u, v)]
            elif kind == "retarget":
                val = new.edges.pop((u, v))
                cands = [c for c in new._deeper(u) if (u, int(c)) not in new.edges]
                new.edges[(u, int(rng.choice(cands)))] = val
            elif kind == "reweight":
                new.edges[(u, v)][0] = rng.uniform(0.2, 1.0)
            else:  # behaviour change with no call-graph change
                w = new.edges[(u, v)][1]
                new.edges[(u, v)][1] = rng.uniform(THETA, 1.0) if w == 0 else 0.0
        for _ in range(k // 4):  # new calls
            u = int(rng.choice(np.flatnonzero(new.layer < 3)))
            cands = [c for c in new._deeper(u) if (u, int(c)) not in new.edges]
            new.edges[(u, int(rng.choice(cands)))] = new._new_edge(rng)
        return new

    # ---- truth -----------------------------------------------------------
    def callees(self):
        out = {u: [] for u in range(self.n)}
        for (u, v), (p, w) in self.edges.items():
            out[u].append((v, p, w))
        return out

    def directed_truth(self):
        """Propagation edges callee -> caller whose strength reaches the threshold."""
        return {(v, u) for (u, v), (p, w) in self.edges.items() if w >= THETA}

    def reference(self):
        """Call-graph reference: every call edge reversed."""
        return {(v, u) for (u, v) in self.edges}

    def bidirected_truth(self):
        """Same-service pairs (shared hidden state) that can share a request tree."""
        out_adj = self.callees()
        reach = []
        for b in np.flatnonzero(self.layer == 0):
            seen, stack = set(), [int(b)]
            while stack:
                x = stack.pop()
                if x in seen:
                    continue
                seen.add(x); stack.extend(v for v, _, _ in out_adj[x])
            reach.append(seen)
        pairs = set()
        for seen in reach:
            ops = sorted(x for x in seen if self.layer[x] > 0)
            for i, a in enumerate(ops):
                for b in ops[i + 1:]:
                    if self.service[a] == self.service[b]:
                        pairs.add((a, b))
        return pairs

    # ---- traces ----------------------------------------------------------
    def simulate(self, rng, n_requests):
        """Returns per-request dict op -> failed(bool) for invoked ops."""
        out_adj = self.callees()
        n_serv = self.service.max() + 1
        bffs = np.flatnonzero(self.layer == 0)
        traces = []
        for _ in range(n_requests):
            hidden = rng.random(n_serv) < 0.05
            res = {}

            def call(u):
                if u in res:
                    return res[u]
                fail = rng.random() < (0.6 if hidden[self.service[u]] else self.own_fail[u])
                res[u] = False  # placeholder; graph is a DAG so no real recursion
                for v, p, w in out_adj[u]:
                    if rng.random() < p:
                        if call(v) and rng.random() < w:
                            fail = True
                res[u] = fail
                return fail

            call(int(rng.choice(bffs)))
            traces.append(res)
        return traces


def learn_pruned(system_edges, traces, min_support=5):
    """Call graph as prior, pruned by an empirical effect estimate on co-invoked pairs.

    Keeps (callee -> caller) when P(caller fails | callee fails) - P(caller fails | callee ok)
    reaches THETA; with too little support the prior edge is kept.
    """
    stats = {e: [0, 0, 0, 0] for e in system_edges}  # n_fail, caller_fail|fail, n_ok, caller_fail|ok
    for res in traces:
        for (u, v) in system_edges:
            if u in res and v in res:
                s = stats[(u, v)]
                if res[v]:
                    s[0] += 1; s[1] += res[u]
                else:
                    s[2] += 1; s[3] += res[u]
    kept = set()
    for (u, v), (nf, cf, no, co) in stats.items():
        if nf < min_support or no < min_support:
            kept.add((v, u))
        elif cf / nf - co / no >= THETA:
            kept.add((v, u))
    return kept


def prf(pred, truth):
    tp = len(pred & truth)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(truth) if truth else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def delta_topology(a, b):
    ea, eb = set(a.edges), set(b.edges)
    return 1 - len(ea & eb) / len(ea | eb)


def delta_weighted(a, b):
    keys = set(a.edges) | set(b.edges)
    pa = np.array([a.edges.get(k, [0])[0] for k in keys])
    pb = np.array([b.edges.get(k, [0])[0] for k in keys])
    return 1 - np.minimum(pa, pb).sum() / np.maximum(pa, pb).sum()


def patch(old_learned, old_sys, new_sys):
    """Carry old pruning decisions over; apply only the call-graph diff."""
    old_ref, new_ref = old_sys.reference(), new_sys.reference()
    return (old_learned & new_ref) | (new_ref - old_ref)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--train", type=int, default=20000)
    args = ap.parse_args()
    rhos = [0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5]
    fresh_ns = [300, 1000, 3000, 10000]
    rows = []
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        old = System(rng)
        old_learned = learn_pruned(old.edges, old.simulate(rng, args.train))
        old_dir, old_bi = old.directed_truth(), old.bidirected_truth()
        for rho in rhos:
            new = old.deploy(rng, rho)
            truth, bi = new.directed_truth(), new.bidirected_truth()
            row = dict(seed=seed, rho=rho,
                       delta_topology=delta_topology(old, new),
                       delta_weighted=delta_weighted(old, new),
                       truth_loss_directed=1 - prf(old_dir, truth)[2],
                       truth_loss_bidirected=1 - prf(old_bi, bi)[2],
                       f1_stale_reference=prf(old.reference(), truth)[2],
                       f1_fresh_reference=prf(new.reference(), truth)[2],
                       f1_stale_learned=prf(old_learned, truth)[2],
                       f1_patched=prf(patch(old_learned, old, new), truth)[2])
            new_traces = new.simulate(rng, max(fresh_ns))
            for n in fresh_ns:
                row[f"f1_fresh_{n}"] = prf(learn_pruned(new.edges, new_traces[:n]), truth)[2]
            rows.append(row)
    with open(args.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader(); wr.writerows(rows)


if __name__ == "__main__":
    main()
