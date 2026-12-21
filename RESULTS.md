# Results

All numbers measured on this project's VM: 4 vCPUs (AMD EPYC 9V45, Zen 5),
CPU-only, server pinned to cores 0-2, load generator to core 3, Soprano-1.1-80M
Q8_0 under llama.cpp v1.2.0 (patched; `patches/`). Playback consumes 15.625
tokens/s per stream; the first decodable chunk needs 5 generated tokens.
TTFA = time to first *decodable audio chunk*: token stream timing plus the
separately measured vocoder cost (8.3 ms first chunk; `results/decoder-cost.json`) —
the serving runs generate tokens only, vocoder cost is added analytically and
is the same constant for every config, so it cannot bias comparisons.

The VM is shared; ambient load varied between runs (loadavg column). Each
configuration is 5 runs; spread is shown as the range of per-run medians.

## 1. The step-time curve (the quantity the whole idea depends on)

Engine only (`llama-batched-bench`, 5 repeats, `results/step-curve.json`):

    step_ms = 4.48 + 0.856 * n_streams     (max residual 1.04 ms, B=2..64)

Real-time capacity engine-only: **64 streams** (17.1 tok/s per stream at B=64,
each rep >= 15.625).

Through the serving stack (gen-only steps from the live server's step traces,
stock config; `results/gain-model.json`):

    step_ms = 7.10 + 2.118 * n_streams     (max residual 8.4 ms - live-load noise)

![step curve](plots/step-curve.png)

Two findings there:

- **The curve is far from flat on CPU.** Per-stream cost dominates fixed cost
  beyond ~5 streams, so removing k streams from a step genuinely shortens it
  by ~0.86·k ms (engine) / ~2.1·k ms (server path). This is the regime where
  buffer-aware pausing can work at all.
- **The serving stack ~2.5x-es the per-stream cost** (0.856 → 2.118 ms:
  per-token sampling with repetition penalty, SSE/JSON per stream per token,
  slot bookkeeping, HTTP threads sharing the 3 cores). Server-path real-time
  capacity is therefore ~(64-7.1)/2.118 ≈ **27 streams** in the fit; in
  practice the matrix runs at 24 background streams already fell below
  playback rate (12.9-13.0 tok/s per stream) because background-restart
  prefills (~400 tokens, ~300 ms, during which every stream stalls) and
  ambient VM load come on top. Engine-only capacity 64 vs served capacity
  ~16-24: the stack, not the model, is the first bottleneck here.

## 2. Primary metric: TTFA of a newly arriving stream (steady state)

One probe at a time against N established streams; 5 runs x 10 probes per
cell. Full table: `results/matrix-summary.json`; raw runs in `results/matrix/`.
"pb" = with a 250 ms client jitter buffer (a real player's prebuffer); raw
starts playback the instant the first chunk exists.

| config | bg | TTFA p50 ms | p95 | p50 range over runs | bg underruns (pb) over 5 runs |
|---|---|---|---|---|---|
| stock       | 8  | 193 | 473  | 187-201  | 14 (1.1 s) |
| pause       | 8  | **114** | **323** | 106-122 | 6 (0.5 s) |
| pause_admit | 8  | 116 | 520  | 104-130  | **0** |
| stock       | 16 | 319 | 626  | 283-359  | 391 (43 s) |
| pause       | 16 | 292 | 597  | 195-319  | 273 (29 s) |
| pause_admit | 16 | 294 | 1013 | 257-428  | **0** |
| stock       | 24 | 427 | 744  | 411-584  | 51891 (1665 s) |
| pause       | 24 | 408 | 922  | 375-431  | 46180 (1548 s) |
| pause_admit | 24 | 927 | 1782 | 810-1059 | **3 (0.3 s)** |
| stock       | 32 | 450 | 864  | 424-709  | 118320 (3971 s) |
| pause       | 32 | 455 | 976  | 424-689  | 117232 (3777 s) |
| pause_admit | 32 | 786 | 1637 | 663-888  | **8 (0.4 s)** |

Reading it honestly:

- **Where the no-underrun condition actually holds** (bg=8; and pause_admit at
  every load), pausing cuts TTFA p50 by **41%** (193 → 114 ms) and p95 by 32%
  (473 → 323 ms). The brief's primary claim holds there: the newcomer gets its
  first chunk sooner at no audible cost — background underruns went *down*
  (14 → 6 pb), because a paused stream also skips the batch during the probe's
  prefill step.
- **bg=16** is the boundary: pausing still helps (26 ms median; one run
  reached p50 195 ms vs stock's best 283) but both stock and pause show
  hundreds of prebuffered underruns, concentrated in streams that had just
  (re)started when a ~300 ms restart prefill landed. The clean fix is not
  pausing but admission: **pause_admit at bg=16 beats stock on both axes**
  (294 vs 319 ms p50, 0 vs 391 underruns).
- **bg=24 and 32 are beyond served capacity** (background generation 11.4-13.0
  tok/s < 15.625: every stream is stuttering continuously in stock). Pausing
  changes nothing (measured gain 19 ms at 24, **-5 ms at 32**): nobody holds a
  buffer, so there is nothing to pause - exactly the failure mode the brief
  predicted ("at full load nobody has a buffer to spend"). Only admission
  control keeps established streams clean (3 and 8 pb underruns vs ~50k and
  ~118k), by making new starts (including background restarts) wait: TTFA
  p50 roughly doubles. That is load shedding, honestly: protecting the
  playing streams by queueing the starters.

## 3. Does the fixed-cost/per-stream-cost model predict the gain?

Model (bench/gain_model.py): TTFA ≈ arrival wait (s(N)/2) + prefill step
(s(N) + 49 tokens / 1.48 tok/ms) + 4·s(N+1) + 8.3 ms vocoder + 11 ms
client/HTTP residual (calibrated once, at stock bg=8). With pausing, s(x)
becomes s(x-k), k = median streams actually paused (from the traces).

| bg | k paused | predicted stock | measured | predicted pause | measured | predicted gain | measured gain |
|---|---|---|---|---|---|---|---|
| 8  | 6 | 193 | 193 | 123 | 114 | 70 | 79 |
| 16 | 6 | 286 | 319 | 216 | 292 | 70 | 26 |
| 24 | 4 | 379 | 427 | 333 | 408 | 47 | 19 |
| 32 | 3 | 472 | 450 | 437 | 455 | 35 | -5 |

- At bg=8 the linear model nails both the absolute numbers and the gain
  (predicted 70 ms, measured 79 ms).
- From bg=16 up it over-predicts the gain. The model assumes the paused set k
  is in place for the whole first-chunk window; the traces show pausing engages
  only after the probe's prefill is noticed and, at higher loads, fewer streams
  are above the high watermark (k falls from 6 to 3 as buffers thin out), and
  restart-prefill collisions (~300 ms) dominate the tail either way. The
  measured gain collapsing to zero at bg=32 is the model's own boundary
  condition: k→0 as buffers→0.

## 4. Burst arrivals (secondary metric): 6 probes at once, bg=16

| config | probe TTFA p50 | p95 | bg underruns (pb) |
|---|---|---|---|
| stock       | 486  | 712  | 102 (10.6 s) |
| pause       | 417  | 620  | 62 (5.9 s) |
| pause_admit | 3204 | 9841 | **0** |

Pausing helps a burst modestly on both axes. Admission control
(`LLAMA_BA_ADMIT_NEWCOMERS=1`, i.e. one not-yet-audible stream at a time,
plus a 300 ms min-buffer guard) eliminates underruns entirely but serializes
the burst: the 6th caller waits ~5-10 s. The knob between those two extremes
(admit 2-3 at once, cap the wait with `LLAMA_BA_ADMIT_MAX_MS`) was not swept;
that is the obvious next experiment.

## 5. What this says about the hypothesis

Confirmed, with its own boundary conditions measured:

1. Pausing buffered streams shortens steps and gets newcomers to first audio
   sooner — by 41% p50 at light load on this CPU, matching the a+b·n model.
2. The gain shrinks as load rises and disappears at saturation, because the
   mechanism spends buffer and saturation leaves none. It is a *latency*
   optimization for the headroom regime, not a capacity optimization —
   capacity even drops slightly (paused streams idle the weight-read sharing).
3. The thing that protects established streams at and beyond capacity is
   admission control, not pausing. The two compose: pause for TTFA in
   headroom, admit-gate for integrity near saturation.

## 6. GPU projection (labelled: projection, not measurement)

The same formula, gain ≈ (W + 0.5)·b·k (W = steps to first chunk, b =
per-stream step cost, k = streams pausable), with published GPU operating
points instead of measurements:

- Baseten's Orpheus deployment (H100 MIG): 16 streams at 83 tok/s/stream means
  step time ≤ 12 ms at B=16; SAIL report 216 Orpheus streams RTF<1 on one
  H100, i.e. step ≤ 12 ms at B=216. Both imply b well under 0.05 ms/stream in
  the pre-saturation regime (vs 2.1 ms here) — the GPU curve is nearly flat
  until compute/KV saturation.
- Orpheus needs W = 28 tokens for its first SNAC chunk. With b = 0.02-0.05 ms
  and k = 50 paused streams: gain ≈ 28.5 · b · k ≈ **30-70 ms** — real but
  small against the 200-540 ms TTFB those write-ups report, which is dominated
  by queueing and prefill.
- Projection conclusion: on GPUs, decode-pausing buys little TTFA below
  saturation (flat curve), which is consistent with the published systems
  (VoxServe explicitly does not throttle decode; Nari/LiveServe use priority
  ordering and admission near saturation, where effective b blows up). The
  CPU result here is the same mechanism in a regime where b is 40-100x larger,
  which is why the effect is visible and measurable.

## Reproduce

```bash
scripts/step_curve.sh                      # milestone 2 curve
scripts/run_matrix.sh                      # the full table (~1.5 h)
.venv/bin/python bench/matrix_report.py
.venv/bin/python bench/gain_model.py
.venv/bin/python tools/plot_curve.py results/step-curve.json out.png results/traces/stock-bg16.jsonl
.venv/bin/python tools/plot_trace.py results/traces/pause-bg16.jsonl out.png 116 124
```

Timeline of a probe arriving under pausing (blue = prefill, red = paused,
bottom = step duration; compare the same window in stock):

![pause timeline](plots/timeline-pause-bg16.png)
![stock timeline](plots/timeline-stock-bg16.png)
