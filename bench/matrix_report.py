"""Aggregate results/matrix/*.json into the milestone-5 tables.

Usage: python3 bench/matrix_report.py [results/matrix]
Writes results/matrix-summary.json and prints markdown tables.
"""

import json
import re
import statistics
import sys
from pathlib import Path


def pct(xs, p):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def load(dirpath: Path):
    steady, burst = {}, {}
    for f in sorted(dirpath.glob("*.json")):
        m = re.match(r"(?:(burst)-)?(stock|pause_admit|pause)-(?:bg(\d+)-)?r(\d+)$", f.stem)
        if not m:
            continue
        is_burst, cfg, bg, rep = m.group(1), m.group(2), m.group(3), int(m.group(4))
        d = json.loads(f.read_text())
        key = (cfg, int(bg)) if bg else cfg
        (burst if is_burst else steady).setdefault(key, []).append(d)
    return steady, burst


def agg(runs):
    probes = [s for d in runs for s in d["streams"]
              if s["kind"] == "probe" and s.get("ttfa_ms") is not None]
    bgs = [s for d in runs for s in d["streams"]
           if s["kind"] == "background" and s.get("ttfa_ms") is not None]
    ttfa = [s["ttfa_ms"] for s in probes]
    per_rep_p50 = [pct([s["ttfa_ms"] for s in d["streams"]
                        if s["kind"] == "probe" and s.get("ttfa_ms") is not None], 50)
                   for d in runs]
    loadavg = [d["loadavg_before"][0] for d in runs]
    return {
        "runs": len(runs),
        "probes": len(probes),
        "probe_errors": sum(d["summary"]["probes_err"] for d in runs),
        "ttfa_p50": pct(ttfa, 50), "ttfa_p95": pct(ttfa, 95),
        "ttfa_p50_rep_min": min(per_rep_p50), "ttfa_p50_rep_max": max(per_rep_p50),
        "probe_stalls": sum(s.get("stall_count", 0) for s in probes),
        "probe_stalls_pb": sum(s.get("stall_count_pb", 0) for s in probes),
        "bg_utts": len(bgs),
        "bg_underruns": sum(s.get("stall_count", 0) for s in bgs),
        "bg_underrun_ms": sum(s.get("stall_ms", 0) for s in bgs),
        "bg_underruns_pb": sum(s.get("stall_count_pb", 0) for s in bgs),
        "bg_underrun_ms_pb": sum(s.get("stall_ms_pb", 0) for s in bgs),
        "bg_gen_p50": pct([s["gen_tok_per_s"] for s in bgs if s.get("gen_tok_per_s")], 50),
        "loadavg_min": min(loadavg), "loadavg_max": max(loadavg),
    }


def main():
    dirpath = Path(sys.argv[1] if len(sys.argv) > 1 else "results/matrix")
    steady, burst = load(dirpath)

    out = {"steady": {}, "burst": {}}
    print("## Steady-state: one probe at a time (TTFA in ms; underruns are totals "
          "over all runs; _pb = with 250 ms client prebuffer)\n")
    print("| config | bg | TTFA p50 | p95 | p50 range over runs | probe stalls (raw/pb) "
          "| bg underruns raw | pb | bg gen tok/s | loadavg |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for (cfg, bg) in sorted(steady, key=lambda k: (k[1], k[0])):
        a = agg(steady[(cfg, bg)])
        out["steady"][f"{cfg}-bg{bg}"] = a
        print(f"| {cfg} | {bg} | {a['ttfa_p50']:.0f} | {a['ttfa_p95']:.0f} "
              f"| {a['ttfa_p50_rep_min']:.0f}-{a['ttfa_p50_rep_max']:.0f} "
              f"| {a['probe_stalls']}/{a['probe_stalls_pb']} "
              f"| {a['bg_underruns']} ({a['bg_underrun_ms']:.0f}ms) "
              f"| {a['bg_underruns_pb']} ({a['bg_underrun_ms_pb']:.0f}ms) "
              f"| {a['bg_gen_p50']:.1f} | {a['loadavg_min']:.1f}-{a['loadavg_max']:.1f} |")

    print("\n## Burst: 6 probes at once (bg=16)\n")
    print("| config | TTFA p50 | p95 | probe stalls (raw/pb) | bg underruns raw | pb |")
    print("|---|---|---|---|---|---|")
    for cfg in sorted(burst):
        a = agg(burst[cfg])
        out["burst"][cfg] = a
        print(f"| {cfg} | {a['ttfa_p50']:.0f} | {a['ttfa_p95']:.0f} "
              f"| {a['probe_stalls']}/{a['probe_stalls_pb']} "
              f"| {a['bg_underruns']} ({a['bg_underrun_ms']:.0f}ms) "
              f"| {a['bg_underruns_pb']} ({a['bg_underrun_ms_pb']:.0f}ms) |")

    Path("results/matrix-summary.json").write_text(json.dumps(out, indent=1))
    print("\nsaved results/matrix-summary.json")


if __name__ == "__main__":
    main()
