"""Milestone 5 analysis: fit step_ms = a + b*n to the SERVER's own gen-only
steps (from LLAMA_BA_TRACE), predict the TTFA gain pausing should give, and
compare with the measured gain.

Model of a probe's TTFA at background load N (all terms in ms):
    TTFA ~ wait + prefill_step + 4 * s(N+1) + first_chunk + net
      wait          ~ s(N)/2            (probe arrives mid-step)
      prefill_step  ~ s(N) + p/PP       (probe prompt of p tokens joins one
                                         batch; PP = prefill tok/ms)
      4 steps       the probe's tokens 2..5 (token 1 comes out of the prefill
                    batch); 5 tokens = first decodable chunk
      first_chunk   measured vocoder cost (8.3 ms)
      net           HTTP + client overhead, taken as the residual at bg=0..8
With pausing, every s(x) becomes s(x - k) where k = how many streams the
policy actually paused (median, read from the pause trace).

Usage: .venv/bin/python bench/gain_model.py
Reads results/traces/*.jsonl, results/matrix-summary.json, results/step-curve.json.
Writes results/gain-model.json and prints the comparison table.
"""

import json
import statistics
from collections import defaultdict
from pathlib import Path

FIRST_CHUNK_MS = 8.3
PREFILL_TOK_PER_MS = 1.48  # from results/step-curve.json prefill column

LOADS = [8, 16, 24, 32]


def server_curve():
    """Pooled gen-only step medians from the stock traces, and a linear fit."""
    by_n = defaultdict(list)
    for f in Path("results/traces").glob("stock-bg*.jsonl"):
        for line in open(f):
            s = json.loads(line)
            if s["gen"] and not s["prefill"]:
                by_n[len(s["gen"])].append(s["decode_ms"])
    med = {n: statistics.median(v) for n, v in by_n.items() if len(v) >= 30}
    pts = sorted((n, m) for n, m in med.items() if n >= 2)
    n = len(pts)
    mx = sum(x for x, _ in pts) / n
    my = sum(y for _, y in pts) / n
    b = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
    a = my - b * mx
    resid = max(abs(y - (a + b * x)) for x, y in pts)
    return a, b, resid, med


def paused_k(load):
    """Median number of paused streams during pause windows, from the pause trace."""
    ks = []
    f = Path(f"results/traces/pause-bg{load}.jsonl")
    if not f.exists():
        return 0
    for line in open(f):
        s = json.loads(line)
        if s["paused"]:
            ks.append(len(s["paused"]))
    return statistics.median(ks) if ks else 0


def probe_prompt_tokens(summary_dir=Path("results/matrix")):
    toks = []
    for f in summary_dir.glob("stock-bg8-r*.json"):
        d = json.loads(f.read_text())
        toks += [s["n_prompt"] for s in d["streams"]
                 if s["kind"] == "probe" and s.get("n_prompt")]
    return statistics.median(toks) if toks else 30


def main():
    a, b, resid, med = server_curve()
    s = lambda n: a + b * max(1, n)
    p = probe_prompt_tokens()
    summary = json.loads(Path("results/matrix-summary.json").read_text())

    def predict(N, k):
        eff = lambda n: s(n - k)
        return (eff(N) / 2                      # arrival mid-step
                + eff(N) + p / PREFILL_TOK_PER_MS  # the prefill step
                + 4 * eff(N + 1)                # tokens 2..5
                + FIRST_CHUNK_MS)

    # calibrate the constant network/client term on the stock bg=8 point
    meas8 = summary["steady"]["stock-bg8"]["ttfa_p50"]
    net = meas8 - predict(8, 0)

    out = {"server_fit": {"a_ms": a, "b_ms_per_stream": b, "max_resid_ms": resid,
                          "gen_only_medians": med},
           "probe_prompt_tokens": p, "net_ms_calibrated_at_bg8": net, "rows": []}
    print(f"server gen-only fit: step_ms = {a:.2f} + {b:.3f}*n (max resid {resid:.2f})")
    print(f"probe prompt ~{p:.0f} tokens; net/client residual (calibrated at stock bg8) = {net:.0f} ms\n")
    print("| bg | k paused (med) | predicted stock | measured stock | predicted pause | measured pause | predicted gain | measured gain |")
    print("|---|---|---|---|---|---|---|---|")
    for N in LOADS:
        k = paused_k(N)
        ps, pp = predict(N, 0) + net, predict(N, k) + net
        ms = summary["steady"].get(f"stock-bg{N}", {}).get("ttfa_p50")
        mp = summary["steady"].get(f"pause-bg{N}", {}).get("ttfa_p50")
        row = {"bg": N, "k_paused": k, "pred_stock": ps, "meas_stock": ms,
               "pred_pause": pp, "meas_pause": mp,
               "pred_gain": ps - pp,
               "meas_gain": (ms - mp) if ms and mp else None}
        out["rows"].append(row)
        mg = f"{row['meas_gain']:.0f}" if row["meas_gain"] is not None else "-"
        print(f"| {N} | {k:.0f} | {ps:.0f} | {ms and round(ms)} | {pp:.0f} "
              f"| {mp and round(mp)} | {ps-pp:.0f} | {mg} |")
    Path("results/gain-model.json").write_text(json.dumps(out, indent=1))
    print("\nsaved results/gain-model.json")


if __name__ == "__main__":
    main()
