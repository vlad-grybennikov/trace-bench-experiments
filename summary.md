# trace-bench: what we added on top of the paper

Status on 2026-12-16. All numbers are from runs on this machine unless marked "paper". Everything new was run at size xs only (five seeds for graph discovery, ten fault cases for root cause). Details and per-seed rows: `call-graph-decay-proposal.md`, `README.md`, `playground/compare-xs.csv`, `playground/compare-xs-pmcd.csv`.

## 1. New algorithms and their results

The paper tested: the call-graph reference, the frequency baseline, TRACE, THP, LMT and CausalNET for graph discovery, and a set of root-cause rankers (alert counter, BARO, PC-PageRank, CIRCA, TraceRCA, RCD, CausalRCA and TRACE's own rule). All of these reproduce locally (section 6).

We added nine algorithms: six for graph discovery (A to F), one more prior-informed discovery method (PMCDTrace-style), and two root-cause rankers (CIE, mechanism shift).

### Graph discovery, standard (latent) corpora

Five-seed mean on xs, precision / recall / F1, directed edges. Threshold chosen on validation, test reported, scored by the benchmark's own scorer.

| Algorithm | Uses call graph | Request | Session |
|---|---|---|---|
| *Paper's methods, rerun* | | | |
| Call graph (reference) | yes | 0.699 / 1.000 / 0.820 | 0.699 / 0.596 / 0.643 |
| LMT | yes | F1 0.646 | F1 0.497 |
| CausalNET | yes | F1 0.500 | F1 0.393 |
| THP | yes | F1 0.356 | F1 0.233 |
| Frequency baseline | no | 0.364 / 0.320 / 0.339 | 0.410 / 0.319 / 0.358 |
| TRACE (transformer) | no | F1 0.312 | F1 0.359 |
| *New* | | | |
| A. Pruned call graph | yes | 0.725 / 0.959 / 0.824 | 0.699 / 0.596 / 0.643 |
| B. Call graph + session rule | yes | 0.699 / 1.000 / 0.820 | 0.668 / 0.739 / **0.701** |
| PMCDTrace-style | yes | 0.448 / 0.795 / 0.533 | 0.414 / 0.707 / 0.522 |
| C. TRACE on an n-gram backbone | no | 0.350 / 0.346 / 0.344 | 0.381 / 0.340 / 0.358 |
| D. Co-occurrence lift | no | 0.305 / 0.355 / 0.315 | 0.246 / 0.248 / 0.245 |
| F. CASCADE-style | no | 0.778 / 0.138 / 0.232 | 0.814 / 0.089 / 0.160 |

### Graph discovery, observable twin

The twin is the same corpus with the simulator's hidden state written out as extra tokens. The truth gains 267 state-to-event edges per corpus and has no hidden-confounder edges. The paper ran no method on it.

| Algorithm | Request | Session |
|---|---|---|
| Call graph (reference) | 0.699 / 0.595 / 0.643 | 0.699 / 0.426 / 0.529 |
| E. Call graph + state effect | 0.685 / 0.816 / **0.743** | 0.664 / 0.588 / **0.622** |
| D. Co-occurrence lift | F1 0.248 | F1 0.205 |
| E. Co-occurrence lift + state | F1 0.334 | F1 0.263 |

### Root-cause ranking

Each ranker returns, for every fault case, a list of services ordered from most to least suspected. The scores measure how high the truly faulty service sits in that list:

- **AC@1** (accuracy at 1): the share of cases where the faulty service is ranked first.
- **AC@3**: the share of cases where it is among the first three.
- **Avg@5**: the mean of AC@1, AC@2, AC@3, AC@4 and AC@5. One number that rewards putting the fault near the top, not only exactly first.

All three run from 0 to 1, higher is better. A case where the faulty service is missing from the list counts as a miss at every position. These are the benchmark's own definitions (`tracebench/score_rca.py`).

Ten xs fault cases (five crash, five degrade). One case moving one rank changes Avg@5 by 0.02. Blank cells are values I did not record for that ranker.

| Ranker | AC@1 | AC@3 | Avg@5 |
|---|---|---|---|
| *Paper's, rerun* | | | |
| RCD (paper's best at xs) | | | 0.818 |
| BARO, injection time given | | | 0.72 |
| PC-PageRank | | | 0.66 |
| Alert counter | | | 0.64 |
| CausalRCA (95th-percentile latency) | 0.28 | 0.63 | 0.622 |
| TRACE's own rule (best reading) | | | 0.66 |
| *New* | | | |
| CIE, latency / error / count only | 0.30 | 0.90 | 0.72 |
| CIE with synthetic CPU and memory | 0.40 | 0.50 | 0.64 |
| Mechanism shift, latency / error only | 0.30 | 0.70 | 0.68 |
| Mechanism shift with synthetic CPU and memory | 0.60 | 0.90 | **0.82** |

### What the results say

- **Nothing beats the call graph at the request grain.** A gains 0.004, all of it from one seed.
- **B beats it at the session grain** by 0.06 F1 with one rule.
- **The transformer does not earn its cost at xs.** TRACE on a trigram count model (C) scores the same or better, with no training.
- **Seeing the hidden state helps a lot** (E): a simple estimator recovers most state-to-event edges.
- **Mechanism shift ties the paper's best ranker only when given CPU and memory**, which are our own invention (section 2).

## 2. Synthetic CPU and memory metrics

The generator produces latency, error and request-count series per service and no resource metrics. `playground/sysmetrics.py` adds `<service>_cpu` and `<service>_mem` to each fault case.

They are derived from the simulator's own hidden state, read from the twin corpus of the same seed, so they move for the same reasons the traces do:

| Metric | Formula (u = request count over its 95th percentile) |
|---|---|
| CPU % | 10 + 40u, +16 under high load (−4 under low), +14 when degraded, +10 with a cold cache, cut by 75% while crashed, plus autocorrelated noise |
| Memory % | 38 + 6u, +8 when the connection pool is tight (+22 when exhausted), +12 with a warm cache (−10 cold), −18 while crashed, plus noise |

Limits:

- **The constants are my choices**, not the paper's and not fitted to any real system. A result that uses these metrics says as much about those choices as about the ranker.
- External services get no metrics.
- They exist only for the ten xs root-cause cases; they are not part of the corpora and no graph-discovery method uses them.

## 3. Each algorithm in brief

### Paper's methods

| Method | What it does |
|---|---|
| Call-graph reference | Returns the static call graph reversed (callee outcome causes caller outcome). No learning. |
| Frequency baseline | Scores a pair by how often one event immediately follows the other. |
| TRACE | Trains a small transformer language model on event sequences, then scores a pair by how much removing the earlier event changes the model's prediction of the later one. |
| THP | Topological Hawkes process: fits event rates that excite each other along the call graph. |
| LMT | Hawkes process with a learned adjacency matrix; the call graph enters as a soft prior, with sparsity and acyclicity penalties. |
| CausalNET | Neural event model that lets influence spread along the call graph by hops. |
| Root-cause rankers | Rank services by anomaly or causal score after a fault: alert counter, BARO (two variants), PC-PageRank, CIRCA (two variants), TraceRCA, RCD, CausalRCA, and TRACE's own upstream rule. |

### New

| Method | What it does | Source |
|---|---|---|
| A. Pruned call graph | For each call-graph pair, compares the caller's outcomes when the callee failed against when it succeeded; drops the pair if the difference is under 0.05. | Own |
| B. Session rule | Call graph plus an edge from every gateway or client event to the event that follows it, scored by frequency. | Own |
| C. n-gram TRACE | TRACE's scoring unchanged, with the transformer replaced by a smoothed trigram count model. | Own |
| D. Co-occurrence lift | P(y appears after x in the same trace) minus P(y appears at all). Any distance, not only adjacent. | Own |
| E. State effect (twin only) | Call graph plus edges from a visible state to an event when that state shifts the event's outcome distribution. | Own |
| F. CASCADE-style | Greedily adds the edge that most shortens a description of the data, one cause per event, acyclic. | Simplified from Cüppers et al. 2024; not the authors' code |
| PMCDTrace-style | Two-timescale Hawkes model, call graph as topology, sparsity and acyclicity penalties. | arXiv 2611.38677; no published code, several settings are mine |
| CIE | Scores each service by its largest z-score against the pre-fault window, over all its metrics. No graph. | arXiv 2601.21359; implemented as defined |
| Mechanism shift | Predicts each service's metrics from its callees and total load before the fault; the root cause is the service whose prediction errors changed most afterwards. | Simplified from RCA-DCM, arXiv 2609.36771; ridge regression in place of deep causal models |

### Papers behind the new algorithms

Every link below was opened on 2026-12-16 and shows the paper named.

| Algorithm | Paper | Links | How close our version is |
|---|---|---|---|
| F. CASCADE-style | Cüppers, Xu, Ahmed, Vreeken. "Causal Discovery from Event Sequences by Local Cause-Effect Attribution". NeurIPS 2024. | [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/2b22bacd7ad8677f4837b28a11fe496f-Abstract-Conference.html), [code](https://github.com/joschac/cascade) | Simplified reimplementation; the authors' code was not used |
| PMCDTrace-style | Tian, Li, Chen, Kechadi. "Prior-Driven Multi-Scale Causal Discovery in Topological Event Sequences for Anomaly Tracing". arXiv, 28 Nov 2026. | [arXiv 2611.38677](https://arxiv.org/abs/2611.38677) | From the paper's equations; no published code; unstated settings filled in by me |
| CIE | Pham. "Graph-Free Root Cause Analysis". arXiv, 29 Jan 2026 (revised 11 Nov 2026). | [arXiv 2601.21359](https://arxiv.org/abs/2601.21359) | As the paper defines it; no published code |
| Mechanism shift | Rahman, Lee, Jiang, Jonnalagedda, Guo, Kocaoglu. "Beyond Conditional Independence: Root Cause Analysis with Deep Causal Models" (RCA-DCM). arXiv, 29 Sep 2026. | [arXiv 2609.36771](https://arxiv.org/abs/2609.36771), [code](https://github.com/Musfiqshohan/RCA-DCM) (no licence file, not used) | Same idea, much simpler models |
| C. n-gram TRACE | The trace-bench paper itself (`main.pdf`), which defines TRACE and reports in Appendix B that an order-2 count model fits l and xl better than the transformer | | TRACE's scoring unchanged, backbone swapped |
| A, B, D, E | No paper: own rules written for this benchmark | | |

Considered and not implemented: Tian, Dong, Li, Fang, Chen, Holzinger, Yan, Ong. "Resilient Concurrent Causal Discovery for Topological Event Sequences". [arXiv 2608.21815](https://arxiv.org/abs/2608.21815), 22 Aug 2026. S²GCSL was also considered, but I could not find a page for it, so it has no link here.

## 4. Request against session, and with or without the call graph

### Request grain and session grain

| | Request grain | Session grain |
|---|---|---|
| One sequence is | one request: the gateway call and every service call under it | one client session: several requests in a row |
| True edges are | callee outcome to caller outcome | the same, plus journey steps, client reactions and gateway-to-client effects across requests |
| Call-graph recall at xs | 1.00 | 0.60 |
| Call-graph F1 at xs | 0.820 | 0.643 |

At the request grain every true directed edge lies on the call graph, so the reference has perfect recall and the only room to improve is precision (0.70: about 30% of call pairs carry no real dependence). At the session grain about 40% of true edges are not call-graph edges at all, so recall is the gap. That is why A (pruning) can only matter at the request grain and B (adding edges) only at the session grain.

### With or without the call graph

| | With the call graph (prior-informed) | Without (trace-only) |
|---|---|---|
| Input | traces plus the static call graph | traces only |
| Methods | reference, THP, LMT, CausalNET, A, B, E, PMCDTrace-style | frequency baseline, TRACE, C, D, F |
| Best request F1 at xs | 0.824 (A) | 0.344 (C) |
| Best session F1 at xs | 0.701 (B) | 0.358 (frequency, C) |

Two findings carry over from the paper and hold for the new methods:

- **Every learned method given the call graph returns less than it was given.** THP, LMT, CausalNET and PMCDTrace-style all score below the bare reference. Only the two rule-based additions (A, B) match or exceed it.
- **No trace-only method gets near the prior.** The gap is about 0.48 F1 at the request grain and 0.29 at the session grain. Among trace-only methods nothing clearly beats counting adjacent pairs.

## 5. The call-graph decay experiment

**It has been run on a toy simulation only, not on trace-bench data.** The generator has no way yet to produce two corpora that differ by a controlled change to the call graph.

**Question.** When a deployment changes the call graph, how much of what was known before is still true, and does the size of the call-graph change predict that?

**Setup** (`prototype/decay_toy.py`, results in `prototype/results.csv`): 58 operations in 4 layers, binary outcomes, one hidden state per service. A "deployment" changes a fraction of call edges (remove, retarget, re-weight, flip criticality) and adds some. 20 seeds, 7 change levels. "Learned graph" means algorithm A trained on 20,000 pre-deployment requests.

**Terms.**

- **Deployment**: one release that changes which operations call which. The system before it is "old", after it "new".
- **Call edge**: "operation A calls operation B". The set of all call edges is the call graph.
- **Call edges changed**: the share of the old system's call edges the deployment touched. Each touched edge gets one of four random changes: the call is removed, pointed at a different callee, given a new call probability, or has its criticality flipped (whether a callee failure makes the caller fail; this last one leaves the call graph unchanged). One new call is also added for every four edges touched.
- **Truth**: the set of real cause-effect pairs (a callee's failure causing its caller's failure), known exactly because we wrote the simulator. Each system has its own truth.
- **Learned graph**: the output of algorithm A: start from the call graph and drop a pair when the traces show the callee's failure does not move the caller's failure rate by at least 0.05.
- **Trace**: one simulated request with the outcome of every operation it touched.
- **Diff**: the list of call edges added and removed by the deployment. It is known at deploy time, before any new trace exists.
- **F1**: one score from 0 to 1 combining precision (how many returned pairs are true) and recall (how many true pairs were returned).

**What each column is.** Every column is a different answer to "what causes what in the new system?", scored against the new system's truth. Values are means over 20 random systems.

| Column | What was done | New traces used |
|---|---|---|
| Old learned graph | Learn a graph from 20,000 requests of the old system and keep using it unchanged after the deployment. This is stale knowledge. | 0 |
| Old graph patched with the diff | Take the old learned graph, delete pairs whose call was removed, and add every new call as a pair. Old decisions on surviving calls are kept. | 0 |
| New call graph, no traces | Ignore everything learned and return the new call graph as it is. This is the paper's reference method on the new system. | 0 |
| New graph + 3,000 traces | Throw the old knowledge away and run algorithm A from scratch on 3,000 requests of the new system. | 3,000 |
| New graph + 10,000 traces | The same with 10,000 requests. | 10,000 |

**How to read a row.** At 20% changed: stale knowledge scores 0.781, below the bare new call graph (0.805), so it is now worse than knowing nothing but the call graph. Patching it lifts it to 0.855, which is about what a fresh learner reaches after 3,000 new requests (0.850) and a little under what it reaches after 10,000 (0.868). The 0% row is the no-change control: old and patched are identical (0.884), and the fresh learners sit slightly below only because they saw fewer requests than the 20,000 the old graph was learned from.

Directed F1 against the truth after the deployment:

| Call edges changed | Old learned graph | Old graph patched with the diff | New call graph, no traces | New graph + 3,000 traces | New graph + 10,000 traces |
|---|---|---|---|---|---|
| 0% | 0.884 | 0.884 | 0.820 | 0.864 | 0.880 |
| 10% | 0.827 | 0.870 | 0.820 | 0.857 | 0.878 |
| 20% | 0.781 | 0.855 | 0.805 | 0.850 | 0.868 |
| 50% | 0.599 | 0.800 | 0.775 | 0.823 | 0.840 |

Findings in the toy:

- **Directed truth decays in step with the call graph**: slope 0.85, correlation 0.98. The call-graph diff is a usable gauge.
- **Hidden-confounder (bidirected) truth decays faster and less predictably**: slope 1.26, correlation 0.82.
- **Stale knowledge becomes worse than the bare new call graph** once more than about 10% of call edges change.
- **Patching old knowledge with the diff is worth several thousand traces**: up to 20% change it matches a fresh learner given 3,000 to 10,000 new requests.
- **Blind spot**: changes that leave the call graph alone (criticality, retries, pools, caches) move the truth while the diff reads zero.

To run it on trace-bench we need a deployment operator in the generator, a cross-corpus mode in the scorer, and a sweep at xs and s (change levels 0, 2, 5, 10, 20%, five seeds). None of that is built.

## 6. Reproduction of the paper (for context)

| What | Local against paper |
|---|---|
| Call-graph reference, THP, LMT at xs and s, all five seeds | exact |
| TRACE at xs, s (five seeds each), m and l (seed 0) | within 0.005 F1 per seed |
| CausalNET at xs, five-seed mean | 0.500 / 0.500 request, 0.393 / 0.393 session; single seeds differ by up to 0.04 (different GPU backend) |
| Eight root-cause rankers and CausalRCA at xs | exact |
| TRACE's own root-cause rule at xs | within 0.02 Avg@5 |

Not run: size xl, seeds 1 to 4 of m and l, and any of the new algorithms above xs.
