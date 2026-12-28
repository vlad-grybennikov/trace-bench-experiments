# trace-bench follow-ups: algorithms to try and a call-graph-decay metric

Draft for discussion with Alex. Based on the CLeaR 2027 submission "trace-bench: A Microservice Trace Benchmark with an Inspectable Causal Mechanism" (`main.pdf`). Numbers in sections 1 and 2 are the paper's. Numbers in section 3.3 come from a toy simulation written for this note, not from trace-bench data.

## 1. What the paper leaves open

The headline result is that the call graph alone is the strongest "method" on the summary graph, and nothing learned improves on it.

| Paper result | Gap it exposes |
|---|---|
| Call-graph reference: precision 0.72, recall 1.00, F1 0.84 at the request grain | 28% of its pairs carry no dependence, and no method prunes them |
| CausalNET, LMT and THP, given the call graph, each return less than they were given | "A method that is given the call graph must return more than it was given"; none does |
| Session grain: reference recall capped (0.85 pooled) because journey, retry and client edges are not in the call graph | No method adds those edges |
| TRACE without the prior equals the frequency baseline (F1 0.21 against 0.21) | Only one trace-only method was run, so the model's contribution is untested |
| 181,000 to 209,000 bidirected truth edges at xl | No method targets them, and nothing was run on the observable twin |
| A corpus is one deployment with one call graph, sampled once | Nothing measures what happens to truth or to learned knowledge when the deployment changes |

The last row is the opening for call-graph decay.

## 2. Algorithms to test before the meeting

All of these run on CPU at xs and s. Ordered by value per hour.

**Local reproduction (2026-12-13).** Everything below can be compared against the paper's own methods rerun on this machine, on five xs corpora regenerated from the bundled generator (the call-graph reference F1 matches the paper's per-seed values exactly). Directed F1, five-seed mean, request / session:

| Method | Local | Paper |
|---|---|---|
| Call graph (reference) | 0.820 / 0.643 | 0.820 / 0.643 |
| LMT with the prior | 0.646 / 0.497 | 0.646 / 0.497 |
| THP with the prior | 0.356 / 0.233 | 0.356 / 0.233 |
| TRACE | 0.312 / 0.359 | 0.317 / 0.360 |

TRACE differs in the third decimal because its backbone was retrained on CPU. Eight root-cause methods also reproduce the paper's xs column (commands in `README.md`). Pruning (idea A) beats the reference on one of the five seeds: seed 3, 0.722 against 0.698, the corpus where the call graph is weakest.

**All six ideas implemented (2026-12-13).** `playground/compare.py` runs every algorithm below on the five xs corpora, at both grains, on the latent corpora and on their observable twins; per-seed rows are in `playground/compare-xs.csv`. Threshold chosen on validation, test reported, scored by the benchmark's scorer. Five-seed means, precision / recall / F1:

| Algorithm | Request | Session |
|---|---|---|
| Call graph (reference) | 0.699 / 1.000 / 0.820 | 0.699 / 0.596 / 0.643 |
| Frequency baseline | 0.364 / 0.320 / 0.339 | 0.410 / 0.319 / 0.358 |
| TRACE, transformer (local rerun) | F1 0.312 | F1 0.359 |
| A. Pruned call graph | 0.725 / 0.959 / 0.824 | 0.699 / 0.596 / 0.643 |
| B. Call graph + session rule | 0.699 / 1.000 / 0.820 | 0.668 / 0.739 / **0.701** |
| C. TRACE on an n-gram backbone | 0.350 / 0.346 / 0.344 | 0.381 / 0.340 / 0.358 |
| D. Co-occurrence lift | 0.305 / 0.355 / 0.315 | 0.246 / 0.248 / 0.245 |
| F. CASCADE-style (own simplified version) | 0.778 / 0.138 / 0.232 | 0.814 / 0.089 / 0.160 |

On the twin the truth gains 267 state-to-event edges per corpus (seed 0: 720 directed against 453) and loses all bidirected ones; the event sequences are unchanged:

| Algorithm (twin) | Request | Session |
|---|---|---|
| Call graph (reference) | 0.699 / 0.595 / 0.643 | 0.699 / 0.426 / 0.529 |
| E. Call graph + state effect | 0.685 / 0.816 / **0.743** | 0.664 / 0.588 / **0.622** |
| D. Co-occurrence lift | 0.234 / 0.266 / 0.248 | 0.211 / 0.201 / 0.205 |
| E. Co-occurrence lift + state | 0.314 / 0.373 / 0.334 | 0.238 / 0.300 / 0.263 |

What this says:

- **B works at the session grain**: +0.06 F1 over the reference (0.701 against 0.643), from one rule: an edge from a gateway or client token to the token that follows it. The 0.78 target is not reached. Retry edges turned out not to be part of the scored directed truth, so they add nothing.
- **C answers the backbone question at xs**: TRACE on a trigram count model scores the same as or better than TRACE on the transformer (0.344 against 0.312 request, 0.358 against 0.359 session), with no training. Its validation loss is slightly worse (1.63 against 1.59 on seed 0), so the transformer's better fit does not turn into better graphs. xs only; s is not run yet.
- **A stays marginal**: +0.004 on average, all of it from seed 3.
- **D is not a stronger bar**: lift at any distance scores below immediate adjacency at both grains.
- **F is precise but finds few edges** (precision about 0.8, recall about 0.1). It is my own simplified reading of CASCADE (one cause per event, greedy edge addition with a description-length gain, acyclic), with position gaps as delays; it is not the authors' code, so it is not a fair number for CASCADE itself.
- **E: with the state visible, a simple estimator recovers most state-to-event edges** (recall 0.60 to 0.82 at the request grain on top of the call graph). Event-to-event precision stays at 0.70, so the false call-graph edges are not explained away by state alone in this simple form.

**Three 2026 methods added (2026-12-14).** None has usable published code, so each is my implementation from the paper, with the gaps filled as noted.

*Root cause ranking, the ten xs fault cases (five crash, five degrade), next to the paper's rankers rerun locally:*

| Ranker | AC@1 | AC@3 | Avg@5 |
|---|---|---|---|
| RCD (paper's best at xs) | | | 0.818 |
| BARO, injection time given | | | 0.72 |
| PC-PageRank | | | 0.66 |
| Alert counter | | | 0.64 |
| CIE (arXiv 2601.21359), latency / error / count only | 0.30 | 0.90 | 0.72 |
| CIE with synthetic CPU and memory | 0.40 | 0.50 | 0.64 |
| Mechanism shift (simplified RCA-DCM, arXiv 2609.36771), latency / error only | 0.30 | 0.70 | 0.68 |
| Mechanism shift with synthetic CPU and memory | 0.60 | 0.90 | **0.82** |

- **CPU and memory are invented here** (`playground/sysmetrics.py`): the generator has no resource metrics, so I derive them from the simulator's own hidden state (load, pool, cache, endpoint health, read from the twin corpus of the same seed) plus the request count and seeded noise. The constants are my choices. Any result that uses them says as much about those choices as about the ranker.
- **CIE** is implemented as the paper defines it (z-score against the pre-fault window, maximum over the fault window, maximum over a component's metrics, internal plus external). Without resource metrics it equals BARO's 0.72. With them it gets worse on crashes: it only scores upward excursions, and a crashed service's CPU and memory fall.
- **Mechanism shift** is not RCA-DCM itself. The paper trains deep causal models per candidate; its repository has no licence and each case here has 30 to 60 time bins, too few for that. Mine keeps the idea (the root cause is the service whose own mechanism changed, given its callees and a shared latent load) with ridge regressions and a Wasserstein distance on residuals. With CPU and memory it ties RCD.
- Ten cases is a small sample: one case moving one rank changes Avg@5 by 0.02.

*Graph discovery:* a PMCDTrace-style two-scale Hawkes model with the call graph as topology (`playground/pmcd.py`, arXiv 2611.38677), five xs seeds, precision / recall / F1 (per-seed rows in `playground/compare-xs-pmcd.csv`):

| Prior-informed method | Request | Session |
|---|---|---|
| Call graph (reference) | 0.699 / 1.000 / 0.820 | 0.699 / 0.596 / 0.643 |
| LMT (paper, rerun) | F1 0.646 | F1 0.497 |
| PMCDTrace-style | 0.448 / 0.795 / 0.533 | 0.414 / 0.707 / 0.522 |
| THP (paper, rerun) | F1 0.356 | F1 0.233 |

It lands between THP and LMT at the request grain and slightly above LMT at the session grain, and well below the bare call graph. On three of five seeds at the request grain validation picks a threshold that keeps every call pair in both directions (precision 0.36 to 0.40, recall 1.0): the model's topology is undirected, and its learned weights do not separate the true direction well enough to beat keeping both. So most of its score comes from the prior, not from what it learns. Several settings are mine because the paper does not state them (see the header of `pmcd.py`), so this is a reading of the method and not a replication.

**Oracle-gate test for a mixture of experts (2026-12-28).** Idea under test: fit one graph per hidden regime instead of one graph for all traces, so that dependencies active only in some regimes are not averaged away. Before learning a gate, `playground/oracle_gate.py` gives the gate the simulator's true hidden state (pool and endpoint health at each trace's start, read from the twin corpus of the same seed), fits one expert per regime with methods we already have, joins the experts and scores against the ordinary latent truth. Five xs seeds, precision / recall / F1; per-seed rows in `playground/oracle-gate-xs.csv`.

| Expert | Gate | Request | Session |
|---|---|---|---|
| Frequency | none (control) | 0.376 / 0.364 / 0.368 | 0.395 / 0.408 / 0.399 |
| | destination state | 0.341 / 0.356 / 0.343 | 0.348 / 0.402 / 0.369 |
| | source state | 0.331 / 0.360 / 0.342 | 0.397 / 0.361 / 0.377 |
| | trace condition | 0.391 / 0.363 / 0.374 | 0.452 / 0.360 / 0.397 |
| Co-occurrence lift (D) | none (control) | 0.283 / 0.325 / 0.297 | 0.220 / 0.240 / 0.227 |
| | destination state | 0.289 / 0.336 / 0.302 | 0.248 / 0.253 / 0.244 |
| | source state | 0.255 / 0.358 / 0.294 | 0.206 / 0.248 / 0.223 |
| | trace condition | 0.268 / 0.373 / 0.307 | 0.244 / 0.234 / 0.238 |
| Pruned call graph (A), regime-weighted mean | none (control) | 0.725 / 0.954 / 0.823 | 0.699 / 0.596 / 0.643 |
| | destination state | 0.716 / 0.987 / 0.829 | 0.710 / 0.589 / 0.644 |
| n-gram TRACE (C), one model per regime | none (control) | 0.350 / 0.346 / 0.344 | 0.381 / 0.340 / 0.358 |
| | trace condition | 0.367 / 0.331 / 0.342 | 0.368 / 0.349 / 0.356 |

Gates: *destination / source state* = (pool of that operation's service, health of its endpoint), up to nine regimes per pair; *trace condition* = worst condition among the operations in the trace (nominal, tight or degraded, exhausted or failed), three regimes. Experts are joined by the maximum over regimes with at least 20 supporting traces; for A also by the regime-weighted mean, which is the effect adjusted for the gated state.

Reading: **the oracle gate does not help.** The largest gain is +0.017 F1 (lift at the session grain, destination gate, better on five of five seeds); every other gain is at most 0.010, and several gates lose. The n-gram TRACE with one model per regime is level with one model (0.342 against 0.344, 0.356 against 0.358). Stratifying A by the true state lifts it by 0.006 at the request grain, from one seed. A learned gate can only do worse than the true state, so a mixture of experts in this form is not worth building for this benchmark's summary graph. Likely reasons: the scored truth is one graph thresholded on average strength, so regime-only edges are not in it; splitting the data three to nine ways costs more in noise than it returns; and the experts themselves (adjacency, lift) are limited by something other than averaging over regimes.

Limits: xs only. The state is read once, at the start of a trace or session, though it can change during a session. The gate uses pool and health only (not cache, load, network or auth state). The frequency control here counts on train plus the split read, so it is higher than the paper-protocol baseline in the table above (0.368 against 0.339). This tests discrete regimes joined by a maximum; it says nothing about a gate inside a learned sequence model.

### A. Prune the prior with an empirical effect estimate (highest priority)

The truth strength of an edge is the total variation distance between the child's outcome distributions under two values of the parent, thresholded at 0.05. The direct estimator is: for every call-graph pair, among requests where both operations were invoked, compare the caller's outcome distribution when the callee failed against when it succeeded, and keep the pair if the difference reaches 0.05. Where support is too thin, keep the prior's call-probability score.

This attacks the 0.72 precision directly and cannot lose recall on unobserved pairs. Hidden state will bias it, so it is a baseline and not a causal estimator, but it is the natural learning-free row the paper lacks. Target: beat F1 0.84 at the request grain on xs and s. In the toy of section 3.3 the same rule lifts F1 from 0.82 to 0.88.

**First real run (xs seed 0, request grain, `playground/algorithms.py`): it does not beat the reference yet.** Validation selects no pruning, so the result equals the reference (F1 0.8404). The estimate does separate the classes (median 0.15 on true edges against 0.025 on false ones, for the 400 of 625 pairs with enough support), but any single threshold removes true edges as fast as false ones: at 0.05 it cuts false positives from 172 to 82 and loses 87 of 453 true edges (F1 0.81). Of the 172 false positives, 105 are pairs absent from the truth altogether and 67 are below the strength threshold. Next things to try: a per-outcome-pair threshold, a confidence interval instead of a point estimate, and using the trace's parent links so that only direct caller-callee attempts are compared.

### B. Add session edges by rule

Take the call graph and add (i) a retry edge from a failed attempt of an operation to its next attempt, and (ii) the frequency baseline restricted to BFF and client tokens, which covers journey steps and the BFF-to-client error pair (18 to 22% of session-grain sample truth). Target: session-grain F1 above 0.78.

### C. TRACE with an n-gram backbone

Appendix B reports that at l and xl the transformer's validation loss sits above the order-2 plug-in model. Swapping the backbone for an interpolated n-gram model costs CPU minutes and answers whether the transformer contributes anything on these traces.

### D. A stronger trace-only heuristic

The frequency baseline scores only immediate adjacency. A same-request co-occurrence lift at any distance is the obvious next heuristic and a fairer bar for trace-only methods.

### E. The observable twin

No method was run on the twin, where causal sufficiency holds. Running the frequency baseline, A and (if a model is available) TRACE on the xs twin separates "hard because of hidden state" from "hard because of sample size".

### F. One more trace-only discovery method (if time allows)

CASCADE (Cüppers et al., 2024) is already cited and is the closest published competitor to TRACE on event sequences.

## 3. Call-graph decay

### 3.1 Idea

The paper's own premise is that operators can extract the call graph by static analysis. That means the size of a deployment's change to the call graph is known at deploy time, before a single new trace exists. The question is how much of what was known before the deployment is still true after it, and whether the call-graph diff predicts that.

Two quantities and the relation between them:

- **Change, Delta:** distance between the call graphs of two deployments.
- **Validity:** the score of a pre-deployment artefact against post-deployment truth. The artefact can be the old truth graph, the old call-graph reference, an old learned graph, or an old TRACE model.

trace-bench is well placed for this because it publishes the truth for every corpus. Validity is therefore just the existing scorer applied across two corpora: yesterday's answer against today's truth.

### 3.2 Definitions

Let a deployment t have call graph G_t over operations, with call probability p_t(u, v) on each edge and zero where there is no edge.

**Change.**

    Delta_topology(s, t) = 1 - |E_s and E_t| / |E_s or E_t|
    Delta_weighted(s, t) = 1 - sum min(p_s, p_t) / sum max(p_s, p_t)

Both lie in [0, 1]. The weighted form also registers traffic re-routing. Call probabilities are independent per edge, so a weighted Jaccard distance fits better than a divergence between callee distributions.

**Validity**, each reported separately for directed edges, bidirected edges and session-only edges:

- Truth loss: 1 - F1(truth_s scored against truth_t).
- Stale-prior cost: F1 of the new call-graph reference minus F1 of the old one, both against truth_t.
- Stale-knowledge cost: the same for a learned graph, and hit@1 per failed request for the upstream-closure rule on an old graph.

**The decay metric**, in three forms:

1. *Sensitivity* beta: the slope of truth loss against Delta. Expected loss after a deploy is about beta x Delta. Below 1 the damage stays local; above 1 it spreads beyond the edited edges.
2. *Half-life*: fit validity after k deployments as exp(-lambda k) and report ln 2 / lambda in deployments.
3. *Trace-equivalent value*: the number of post-deployment traces a fresh learner needs to match old knowledge patched with the call-graph diff. This puts decay in units an operator cares about.

**Patching.** Keep every old decision on call edges that still exist, drop edges whose call was removed, and add new call edges at their prior score. This needs no new traces.

### 3.3 First evidence from a toy simulation

The toy is a small stand-in, not the trace-bench generator: 58 operations in 4 layers, call probabilities, 30% non-critical edges, binary outcomes, one hidden state per service. A deployment changes a fraction of call edges by removal, retargeting, re-weighting or a criticality flip, and adds some new calls. 20 seeds, 7 change levels. Code: `prototype/decay_toy.py`; data: `prototype/results.csv`.

![Toy decay sweep](prototype/decay.png)

| Call edges changed | Old learned graph | Old graph + diff | New call graph, no traces | New graph + 3,000 traces | New graph + 10,000 traces |
|---|---|---|---|---|---|
| 0% | 0.884 | 0.884 | 0.820 | 0.864 | 0.880 |
| 10% | 0.827 | 0.870 | 0.820 | 0.857 | 0.878 |
| 20% | 0.781 | 0.855 | 0.805 | 0.850 | 0.868 |
| 50% | 0.599 | 0.800 | 0.775 | 0.823 | 0.840 |

Directed F1 against post-deployment truth. "Learned" means algorithm A trained on 20,000 pre-deployment requests.

What the toy shows:

- **Directed truth decays in proportion to the call graph.** Slope 0.85, correlation 0.98. Delta is a usable gauge for this edge class.
- **Bidirected truth decays faster and less predictably.** Slope 1.26, correlation 0.82. One edit near the BFF changes which operations can share a request tree, so confounded pairs appear and disappear far from the edit.
- **Unpatched knowledge falls below the bare new call graph** once more than about 10% of call edges change.
- **Patched knowledge is worth several thousand traces.** Up to 20% change it matches a fresh learner given between 3,000 and 10,000 new requests.
- **The diff has a blind spot.** Criticality flips change the truth without changing the call graph, which is why the patched line still declines.

These are properties of a toy built to resemble the paper's mechanism. Whether the slopes hold on trace-bench is the experiment to run.

### 3.4 What it needs in trace-bench

1. A deployment operator in the generator: keep seed, hidden-state tables and operation names; mutate k call edges; emit the new corpus and its truth. Operation names must stay matched across the two corpora.
2. A cross-corpus mode in the scorer: score artefacts of corpus s against the truth of corpus t.
3. A sweep at xs and s: change levels 0, 2, 5, 10, 20%, five seeds. Level 0 with a new seed gives the noise floor.

No GPU is needed for the truth-loss and stale-prior curves, since both come from published artefacts. The TRACE curve needs one extra probe run per pair.

### 3.5 Weak points to raise before Alex does

- **Directed request-grain truth is a subset of the reversed call graph by construction**, so some proportionality is built in. The informative parts are the bidirected and session edges, the strength threshold, and learned artefacts.
- **Changes that leave the call graph alone** (criticality, retry policy, pool sizes, caches) make Delta read zero while truth moves. A held-out likelihood drop of the old model on new traces would cover that case.
- **Static-analysis call graphs are not exact.** The paper assumes the call graph is known; in practice it has its own errors, and a diff of two noisy graphs is noisier still.
- **Real deployments are not uniform random edits.** They cluster in a few services. The operator should support clustered edits.
- **The toy is not evidence about trace-bench.** It shows the metric is measurable and behaves sensibly, nothing more.

## 4. Write-up plan

A three to four page note, written as an extension to the benchmark paper.

| Section | Content | Needs |
|---|---|---|
| 1. Motivation | One corpus is one deployment; the prior beats every learner; what happens when the deployment changes | Nothing new |
| 2. Beating the prior | Algorithms A and B against the call-graph reference | Table: precision, recall, F1 at both grains, xs and s |
| 3. Does the model matter | Algorithms C and D against TRACE and the frequency baseline | Two table rows per size |
| 4. Call-graph decay | Definitions of 3.2 | Figure: truth loss against Delta by edge class, on xs |
| 5. Value of old knowledge | Stale, patched and fresh curves | Figure: the right-hand panel above, on real corpora |
| 6. Limits | Section 3.5 | Nothing new |

Order of work:

1. Algorithm A on xs seed 0. It needs only the reconstructed traces, the call graph and the scorer.
2. Algorithms B and D, same inputs.
3. Deployment operator and cross-corpus scoring, then the xs sweep.
4. Replace the toy figure with the real one.

A first version for Alex needs step 1 plus section 3 as it stands, with the toy figure clearly labelled.
