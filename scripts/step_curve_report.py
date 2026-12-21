"""Parse llama-batched-bench outputs (results/step-curve-rep*.txt), aggregate
across repeats, fit step_ms = a + b*n_streams, and write
results/step-curve.json plus a readable table.

Step time at batch size B is derived as  B / S_TG  (one decode step gives every
stream one token). Also reports per-stream tok/s and the real-time capacity
(largest measured B where per-stream rate >= 15.625 tok/s in every repeat).
"""

import json
import re
import statistics
import sys
from pathlib import Path

PLAYBACK = 15.625

rows = {}  # B -> list of dicts across reps
loads = []
for f in sys.argv[1:]:
    for line in Path(f).read_text().splitlines():
        if line.startswith("# "):
            loads.append(line.strip())
            continue
        m = re.match(r"\|\s*(\d+) \|\s*(\d+) \|\s*(\d+) \|\s*(\d+) \|"
                     r"\s*([\d.]+) \|\s*([\d.]+) \|\s*([\d.]+) \|\s*([\d.]+) \|", line)
        if m:
            pp, tg, b, nkv, t_pp, s_pp, t_tg, s_tg = (float(x) for x in m.groups())
            rows.setdefault(int(b), []).append(
                {"s_tg": s_tg, "s_pp": s_pp, "step_ms": 1e3 * b / s_tg,
                 "per_stream": s_tg / b})

table = []
for b in sorted(rows):
    r = rows[b]
    step = [x["step_ms"] for x in r]
    table.append({
        "streams": b,
        "reps": len(r),
        "step_ms_median": statistics.median(step),
        "step_ms_min": min(step), "step_ms_max": max(step),
        "per_stream_tok_s_median": statistics.median(x["per_stream"] for x in r),
        "per_stream_tok_s_min": min(x["per_stream"] for x in r),
        "prefill_tok_s_median": statistics.median(x["s_pp"] for x in r),
    })

# linear fit on medians, excluding B=1 (thread wake effects dominate there)
pts = [(t["streams"], t["step_ms_median"]) for t in table if t["streams"] >= 2]
n = len(pts)
mx = sum(x for x, _ in pts) / n
my = sum(y for _, y in pts) / n
bcoef = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
acoef = my - bcoef * mx
resid = max(abs(y - (acoef + bcoef * x)) for x, y in pts)

capacity = 0
for t in table:
    if t["per_stream_tok_s_min"] >= PLAYBACK:
        capacity = t["streams"]

out = {"table": table,
       "fit_step_ms": {"a": acoef, "b_per_stream": bcoef, "max_resid_ms": resid,
                        "note": "fit on medians, B>=2"},
       "realtime_capacity_streams": capacity,
       "playback_tok_s": PLAYBACK,
       "loadavg_lines": loads}
Path("results/step-curve.json").write_text(json.dumps(out, indent=1))

print(f"{'streams':>8}{'step ms (med, min-max)':>28}{'tok/s per stream':>18}{'prefill tok/s':>14}")
for t in table:
    print(f"{t['streams']:>8}{t['step_ms_median']:>14.2f} ({t['step_ms_min']:.2f}-{t['step_ms_max']:.2f})"
          f"{t['per_stream_tok_s_median']:>18.1f}{t['prefill_tok_s_median']:>14.0f}")
print(f"\nfit: step_ms = {acoef:.2f} + {bcoef:.3f} * streams (max resid {resid:.2f} ms, B>=2)")
print(f"real-time capacity (every rep >= {PLAYBACK} tok/s per stream): {capacity} streams")
print("saved results/step-curve.json")
