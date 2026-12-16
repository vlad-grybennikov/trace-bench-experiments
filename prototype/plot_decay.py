"""Plot the toy decay sweep: results.csv -> decay.png"""
import csv
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

src, dst = sys.argv[1], sys.argv[2]
rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(src))]
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})

fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.8))
for ax in (a, b):
    ax.grid(color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

# Panel A: truth change against call-graph change
x = np.array([r["delta_topology"] for r in rows])
a.plot([0, 0.5], [0, 0.5], color=INK2, linewidth=1, linestyle=(0, (4, 3)))
a.text(0.44, 0.47, "loss = change", color=INK2, fontsize=9, rotation=38, ha="center")
for col, colr, mark, name in (("truth_loss_directed", BLUE, "o", "directed edges"),
                              ("truth_loss_bidirected", ORANGE, "s", "bidirected edges")):
    y = np.array([r[col] for r in rows])
    beta = (x @ y) / (x @ x)
    a.scatter(x, y, s=22, color=colr, marker=mark, edgecolor="white", linewidth=0.6,
              label=f"{name} (slope {beta:.2f})")
a.set_xlabel("call-graph change (edge Jaccard distance)")
a.set_ylabel("share of ground truth that changed (1 − F1)")
a.set_title("Truth lost per unit of call-graph change", loc="left", fontsize=11)
a.legend(frameon=False, loc="upper left")

# Panel B: what old knowledge is worth after a deployment
g = defaultdict(list)
for r in rows:
    g[r["rho"]].append(r)
rhos = sorted(g)
series = (("f1_stale_learned", BLUE, "o", "old learned graph, untouched"),
          ("f1_patched", ORANGE, "s", "old learned graph + call-graph diff"),
          ("f1_fresh_reference", AQUA, "^", "new call graph, no traces"),
          ("f1_fresh_10000", YELLOW, "D", "new call graph + 10,000 new traces"))
for col, colr, mark, name in series:
    y = [np.mean([r[col] for r in g[k]]) for k in rhos]
    b.plot([100 * k for k in rhos], y, color=colr, linewidth=2, marker=mark, markersize=6,
           markeredgecolor="white", markeredgewidth=0.8, label=name)
b.set_xlabel("call edges changed by the deployment (%)")
b.set_ylabel("directed F1 against post-deployment truth")
b.set_title("Value of pre-deployment knowledge", loc="left", fontsize=11)
b.legend(frameon=False, loc="lower left")

n_seeds = len({r["seed"] for r in rows})
fig.suptitle(f"Toy simulation (not trace-bench data): 58 operations, {n_seeds} seeds", x=0.01,
             ha="left", fontsize=10, color=INK2)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(dst, dpi=160, facecolor="white")
