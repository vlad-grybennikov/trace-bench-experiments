"""Synthetic CPU and memory metrics for every deployed service, derived from the simulator's own state.

trace-bench exports request count, error rate and latency per service. Resource metrics are not
part of the generator, so this module invents them in the generator's spirit: each metric is a fixed
function of the service's hidden state trajectory (load, connection pool, cache, endpoint health --
read from the twin corpus of the same seed, which records the same trajectory) and of its request
count, plus seeded autocorrelated noise. THESE METRICS ARE AN ADDITION OF THIS FOLDER, not of the
paper; the constants below are choices, not fitted values.

    cpu %  = 10 + 40 u + load + 14 degraded - 0.75 failed x (10 + 40 u) + 10 cold_cache + noise(sd 2)
             load: low -4, mid 0, high +16;  u = request count / the service's 95th-percentile count
    mem %  = 38 + 6 u + pool + cache - 18 failed + noise(sd 1)
             pool: free 0, tight +8, exhausted +22;  cache: warm +12, cold -10
State terms are the share of the bin spent in that state (health: share of the service's endpoints).
External services get no resource metrics (a third party's hosts are not observable).
"""
import bisect
import glob
import gzip
import json
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

LOAD = {"low": -4.0, "mid": 0.0, "high": 16.0}
POOL = {"free": 0.0, "tight": 8.0, "exhausted": 22.0}
CACHE = {"warm": 12.0, "cold": -10.0}


def _timelines(twin_dir):
    ev = []
    for f in sorted(glob.glob(str(Path(twin_dir) / "raw" / "shard=*" / "state.jsonl.gz"))):
        with gzip.open(f, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                t = datetime.strptime(r["ts"], "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=timezone.utc).timestamp()
                ev.append((t, r["node"], r["value"], r["previous"], r["service"]))
    ev.sort()
    out = {}
    for t, node, value, prev, service in ev:
        d = out.setdefault(node, {"service": service, "times": [], "values": [], "first": prev})
        d["times"].append(t); d["values"].append(value)
    return out


def _share(tl, t0, t1):
    """{value: share of [t0, t1) spent at that value} for one node."""
    times, values = tl["times"], tl["values"]
    i = bisect.bisect_right(times, t0)
    cur, t, res = (values[i - 1] if i else tl["first"]), t0, {}
    while i < len(times) and times[i] < t1:
        res[cur] = res.get(cur, 0.0) + times[i] - t
        cur, t = values[i], times[i]; i += 1
    res[cur] = res.get(cur, 0.0) + t1 - t
    return {k: v / (t1 - t0) for k, v in res.items()}


def augment(case_dir, twin_dir, seed):
    """The case's data.csv with `<service>_cpu` and `<service>_mem` columns added."""
    case_dir = Path(case_dir)
    df = pd.read_csv(case_dir / "data.csv")
    width = float(df["time"].iloc[1] - df["time"].iloc[0])
    tls = _timelines(twin_dir)
    by_service = {}
    for node, tl in tls.items():
        by_service.setdefault(tl["service"], {}).setdefault(node.split(":")[0], []).append(tl)
    services = json.loads((case_dir / "services.json").read_text())["services"]
    for s in services:
        name = s["name"]
        if s["kind"] == "external":
            continue
        st = by_service.get(name, {})
        count = df[f"{name}_count"].to_numpy(float)
        u = count / max(np.percentile(count, 95), 1.0)
        rng = np.random.default_rng(zlib.crc32(f"{seed}/{name}".encode()))
        cpu, mem = np.empty(len(df)), np.empty(len(df))
        e_cpu = e_mem = 0.0
        for k, t0 in enumerate(df["time"].to_numpy(float)):
            sh = lambda group: [_share(tl, t0, t0 + width) for tl in st.get(group, [])]
            mean = lambda group, table: float(np.mean([sum(table.get(v, 0.0) * w for v, w in x.items()) for x in sh(group)])) if st.get(group) else 0.0
            degraded = mean("health", {"degraded": 1.0}); failed = mean("health", {"failed": 1.0})
            cold = mean("cache", {"cold": 1.0})
            work = 10 + 40 * u[k]
            e_cpu = 0.6 * e_cpu + rng.normal(0, 2.0 * 0.8); e_mem = 0.8 * e_mem + rng.normal(0, 1.0 * 0.6)
            cpu[k] = work + mean("load", LOAD) + 14 * degraded - 0.75 * failed * work + 10 * cold + e_cpu
            mem[k] = 38 + 6 * u[k] + mean("pool", POOL) + mean("cache", CACHE) - 18 * failed + e_mem
        df[f"{name}_cpu"] = np.clip(cpu, 0.5, 100).round(2)
        df[f"{name}_mem"] = np.clip(mem, 1, 100).round(2)
    return df
