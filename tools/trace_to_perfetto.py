"""Convert a LLAMA_BA_TRACE step trace to Chrome/Perfetto trace-event JSON.

Usage: python3 tools/trace_to_perfetto.py TRACE.jsonl OUT.json
Open OUT.json at https://ui.perfetto.dev (or chrome://tracing).

Tracks: one row per slot (slices: prefill / decode / PAUSED / DEFERRED),
plus counter tracks for step duration and batch size.
"""

import json
import sys

src, dst = sys.argv[1], sys.argv[2]
ev = []
for line in open(src):
    s = json.loads(line)
    t = s["t_us"]
    dur = max(1, int(s["decode_ms"] * 1000))
    for sid, nctx in s["gen"]:
        ev.append({"ph": "X", "pid": 1, "tid": sid, "ts": t, "dur": dur,
                   "name": "decode", "args": {"n_ctx": nctx}})
    for sid, ntok in s["prefill"]:
        ev.append({"ph": "X", "pid": 1, "tid": sid, "ts": t, "dur": dur,
                   "name": f"prefill({ntok})", "cat": "prefill"})
    for sid in s["paused"]:
        ev.append({"ph": "X", "pid": 1, "tid": sid, "ts": t, "dur": dur,
                   "name": "PAUSED", "cat": "paused"})
    for sid in s["deferred"]:
        ev.append({"ph": "X", "pid": 1, "tid": sid, "ts": t, "dur": dur,
                   "name": "DEFERRED", "cat": "deferred"})
    ev.append({"ph": "C", "pid": 2, "ts": t, "name": "step_ms",
               "args": {"ms": s["decode_ms"]}})
    ev.append({"ph": "C", "pid": 2, "ts": t, "name": "batch_tokens",
               "args": {"n": s["n_tokens"]}})

meta = [{"ph": "M", "pid": 1, "name": "process_name", "args": {"name": "llama-server slots"}},
        {"ph": "M", "pid": 2, "name": "process_name", "args": {"name": "step counters"}}]
json.dump({"traceEvents": meta + ev}, open(dst, "w"))
print(f"wrote {dst}: {len(ev)} events")
