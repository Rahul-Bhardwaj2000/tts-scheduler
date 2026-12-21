"""Timeline plot of a server step trace (LLAMA_BA_TRACE JSONL).

Usage: .venv/bin/python tools/plot_trace.py TRACE.jsonl OUT.png [t0_s t1_s]

Top panel:   one row per slot; green dots = got a generation token that step,
             blue bars = prefill tokens, red = paused, orange = deferred.
Bottom panel: step duration over time.
Times are relative to the first step in the window.
"""

import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

path, out = sys.argv[1], sys.argv[2]
t0arg = float(sys.argv[3]) if len(sys.argv) > 3 else None
t1arg = float(sys.argv[4]) if len(sys.argv) > 4 else None

steps = [json.loads(l) for l in open(path)]
if not steps:
    raise SystemExit("empty trace")
base = steps[0]["t_us"]
for s in steps:
    s["t"] = (s["t_us"] - base) / 1e6
if t0arg is not None:
    steps = [s for s in steps if t0arg <= s["t"] <= (t1arg or 1e18)]
    base2 = steps[0]["t"]
    for s in steps:
        s["t"] -= base2

fig, (ax, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True,
                              height_ratios=[3, 1], constrained_layout=True)

for s in steps:
    t = s["t"]
    for sid, _nctx in s["gen"]:
        ax.plot(t, sid, ".", color="tab:green", ms=2.5)
    for sid, ntok in s["prefill"]:
        ax.plot([t, t + s["decode_ms"] / 1e3], [sid, sid], color="tab:blue", lw=3,
                solid_capstyle="butt")
    for sid in s["paused"]:
        ax.plot(t, sid, ".", color="tab:red", ms=2.5)
    for sid in s["deferred"]:
        ax.plot(t, sid, ".", color="tab:orange", ms=4)

ax.set_ylabel("slot id")
ax.set_title(f"{path}: green=decode token, blue=prefill, red=paused, orange=admission-deferred")
ax2.plot([s["t"] for s in steps], [s["decode_ms"] for s in steps],
         lw=0.8, color="tab:purple")
ax2.set_ylabel("step ms")
ax2.set_xlabel("time (s)")
fig.savefig(out, dpi=120)
print(f"wrote {out} ({len(steps)} steps)")
