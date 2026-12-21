"""Measure the Vocos vocoder's decode cost on this VM by running llama-tts
over texts of increasing length and fitting  vocoder_s = a + b * n_frames.

llama-tts prints per-phase timings rounded to 10 ms; the fit over many points
recovers a and b to ~1-2 ms (rounding error is uniform and independent).

Derived numbers written to results/decoder-cost.json:
  first_chunk_ms = a + 5b   (streaming decode of the first chunk: 5 tokens in)
  chunk_ms       = a + 9b   (steady-state chunk: 2*RECEPTIVE_FIELD+1 = 9 tokens
                             re-decoded per official soprano streaming step)
These are DERIVED from a linear fit to whole-utterance decode times, not
directly measured streaming decodes (ggml has no streaming path for Soprano).
"""

import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "third_party/llama.cpp/build/bin/llama-tts"
MODEL = ROOT / "models/Soprano-1.1-80M-Q8_0.gguf"
MMPROJ = ROOT / "models/mmproj-Soprano-1.1-80M-F16.gguf"

SENT = ("The quick brown fox jumps over the lazy dog while the morning sun "
        "rises over the quiet valley and the birds begin to sing. ")
TEXTS = ["Hi.", "Hello there.", "Hello there, how are you today?"] + [
    (SENT * k)[:n].rsplit(" ", 1)[0] + "." for k, n in
    [(1, 60), (1, 110), (2, 170), (2, 260), (3, 380), (4, 520), (5, 700), (6, 900)]
]
REPS = 3

rx_frames = re.compile(r"generated (\d+) frames")
rx_tim = re.compile(r"prompt eval ([\d.]+)s \+ generation ([\d.]+)s \+ vocoder ([\d.]+)s")


def run_one(text: str):
    out = subprocess.run(
        ["taskset", "-c", "0-2", str(BIN), "-m", str(MODEL), "--mmproj", str(MMPROJ),
         "-t", "3", "-p", text, "--output", "/dev/null"],
        capture_output=True, text=True, timeout=180)
    log = out.stdout + out.stderr
    mf, mt = rx_frames.search(log), rx_tim.search(log)
    if not (mf and mt):
        print(f"PARSE FAILURE for text[:40]={text[:40]!r}\n{log[-800:]}", file=sys.stderr)
        return None
    return {"frames": int(mf.group(1)), "prompt_s": float(mt.group(1)),
            "gen_s": float(mt.group(2)), "vocoder_s": float(mt.group(3))}


def fit(points):  # ordinary least squares y = a + b x
    n = len(points)
    xs = [p["frames"] for p in points]
    ys = [p["vocoder_s"] for p in points]
    mx, my = sum(xs) / n, sum(ys) / n
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    a = my - b * mx
    resid = [y - (a + b * x) for x, y in zip(xs, ys)]
    return a, b, max(abs(r) for r in resid)


def main():
    import os
    points = []
    t0 = time.time()
    for text in TEXTS:
        for _ in range(REPS):
            p = run_one(text)
            if p:
                points.append(p)
                print(f"frames={p['frames']:4d} vocoder={p['vocoder_s']:.2f}s "
                      f"gen={p['gen_s']:.2f}s", flush=True)
    a, b, max_resid = fit(points)
    gen_rates = [p["frames"] / p["gen_s"] for p in points if p["gen_s"] >= 0.05 and p["frames"] > 50]
    result = {
        "method": "linear fit of llama-tts whole-utterance vocoder timings; "
                  "see script docstring. DERIVED, not a streaming measurement.",
        "points": points,
        "fit": {"a_ms": a * 1e3, "b_ms_per_frame": b * 1e3, "max_resid_ms": max_resid * 1e3},
        "first_chunk_ms": (a + 5 * b) * 1e3,
        "chunk_ms": (a + 9 * b) * 1e3,
        "cli_gen_tok_per_s_batch1": statistics.median(gen_rates) if gen_rates else None,
        "loadavg": os.getloadavg(),
        "wall_s": time.time() - t0,
    }
    out = ROOT / "results/decoder-cost.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(f"\nvocoder_s = {a*1e3:.1f}ms + {b*1e3:.3f}ms/frame  (max residual {max_resid*1e3:.0f}ms)")
    print(f"first_chunk_ms = {result['first_chunk_ms']:.1f}  chunk_ms = {result['chunk_ms']:.1f}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
