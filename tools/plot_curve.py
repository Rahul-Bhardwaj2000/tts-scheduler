"""Plot the step-time-vs-streams curve: engine-only (batched-bench) and, if a
trace is given, the live server's generation-only steps on the same axes.

Usage: .venv/bin/python tools/plot_curve.py results/step-curve.json OUT.png [trace.jsonl ...]
"""

import json
import statistics
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

curve = json.load(open(sys.argv[1]))
out = sys.argv[2]
traces = sys.argv[3:]

fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)

xs = [t["streams"] for t in curve["table"]]
ys = [t["step_ms_median"] for t in curve["table"]]
lo = [t["step_ms_median"] - t["step_ms_min"] for t in curve["table"]]
hi = [t["step_ms_max"] - t["step_ms_median"] for t in curve["table"]]
ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o-", capsize=3, label="engine only (llama-batched-bench)")

f = curve["fit_step_ms"]
fx = list(range(0, max(xs) + 2))
ax.plot(fx, [f["a"] + f["b_per_stream"] * x for x in fx], "--", color="gray",
        label=f"fit {f['a']:.2f} + {f['b_per_stream']:.3f}·n ms")

for tr in traces:
    by_n = defaultdict(list)
    for line in open(tr):
        s = json.loads(line)
        if s["gen"] and not s["prefill"] and not s["paused"]:
            by_n[len(s["gen"])].append(s["decode_ms"])
    pts = sorted((n, statistics.median(v)) for n, v in by_n.items() if len(v) >= 20)
    if pts:
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "s-", ms=4, alpha=0.8,
                label=f"server steps ({tr.split('/')[-1]})")

ax.set_xlabel("streams in the decode step")
ax.set_ylabel("step duration (ms)")
ax.set_title("Decode step time vs concurrent streams (Soprano-1.1-80M Q8, 3 cores)")
ax.legend()
ax.grid(alpha=0.3)
fig.savefig(out, dpi=120)
print(f"wrote {out}")
