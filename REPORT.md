# Final report

Written 2026-12-21. Raw facts first, reading of them second, open items last.

## Milestones: done and verified

1. **Prior art and model choice — done.** README §1-3. The three closest
   systems (VoxServe, LiveServe/OmniCast, Andes) were spot-checked against
   their arXiv sources; the idea is published as a concept in 2026, and this
   project is positioned as the minimal measurable CPU implementation, not a
   new idea. Model: Soprano-1.1-80M (Apache-2.0, ungated, 15.625 audio
   tokens/s — the lowest requirement of any candidate; survey facts
   re-verified against HF API and the soprano repo). Engine: llama.cpp pinned
   at v1.2.0 — vLLM CPU was measured (in the sibling inference-bench project,
   same VM) at ~35 tok/s/stream for a same-size backbone in bf16, below every
   candidate's token rate, and a second vLLM venv would not fit the disk.
2. **Baseline + step-time curve — done.** `results/step-curve.json`, 5
   repeats: step_ms = 4.48 + 0.856·n (engine); real-time capacity 64 streams
   engine-only. Served (traces): step_ms ≈ 7.1 + 2.1·n; capacity ~16-24 in
   practice (restart prefills + ambient load).
3. **Listener-model load generator — done.** `bench/ttsload.py`: per-stream
   playback clock, buffer accounting, TTFA to the first decodable chunk
   (vocoder cost measured: 1.0 ms + 1.459 ms/frame, `results/decoder-cost.json`),
   raw and 250 ms-prebuffer underrun accounting, steady and burst modes, mock
   server mode (`tools/mock_server.py`) — validated in both a
   faster-than-playback and a slower-than-playback mock regime.
4. **Scheduler change — done.** Buffer-aware pausing + admission control
   inside llama-server's `update_slots()`/`pre_decode()`, behind env flags
   (`LLAMA_BA_*`, stock is one unset variable away), kept as a 92-line hook
   diff + one new header against the pinned commit (`patches/`, with
   `apply.sh`). Policy is pure and unit-tested (22 checks, `tests/`). The
   server estimates each stream's buffer itself from tokens emitted vs time
   since that stream's first chunk. Per-step JSONL tracing included.
5. **Results — done.** `RESULTS.md`: 3 configs × 4 loads × 5 runs steady +
   burst runs, p50/p95 TTFA with per-run spread, raw and prebuffered
   underruns, the a+b·n fit checked against the measured gain (within 13% at
   bg=8), and a clearly-labelled GPU projection. Headline: −41% TTFA p50 at
   light load with fewer underruns; zero gain at saturation (as predicted);
   admission control, not pausing, is what protects streams near capacity.
6. **Observability labs — done.** `OBSERVABILITY.md` (8 labs, every command
   run on this VM as written) + `OBSERVABILITY-ANSWERS.md` kept separate.
   Material lab finding: this Azure guest has no hardware PMU; labs use
   software events, tracepoints, and benchmark-measured bandwidth.

## Not done / cut

- No sweep of the admission knobs (`ADMIT_NEWCOMERS` 2-3, `ADMIT_MAX_MS`):
  the burst table shows the two extremes (0 underruns at 3.2 s p50 start vs
  62-102 underruns at ~0.45 s). The middle is the obvious next run.
- Higher watermark sweeps (only 3000/1500 ms tested).
- The GPU numbers are projections from published operating points, not
  measurements; labelled as such in RESULTS.md §6.
- llama-server's own `/tts` endpoint path is not used for serving experiments
  (its TTS slots bypass the shared batch in v1.2.0, so it cannot exercise
  continuous batching); the LM is served via `/completion` and the vocoder
  cost is added analytically from its measured cost. Stated in RESULTS.md.

## Model and engine, and why (short form)

Soprano-1.1-80M because the experiment needs *headroom*: at 15.625 audio
tok/s and ~440 tok/s single-stream generation on 3 cores, the scheduling
regime (many real-time streams, step time growing with batch) actually
exists on this hardware. Every alternative (NeuTTS 50 tok/s gated, OuteTTS
~85 tok/s, Orpheus 82 tok/s at 3.8B) either could not run faster than
playback here, was gated with no HF token on the VM, or both. llama.cpp
because it serves this model from one GGUF with a readable, patchable
slot scheduler, and because vLLM CPU was measured too slow for any
candidate. Full reasoning in README §2-3.

## The numbers that matter

- Step time: engine 4.48 + 0.856·n ms; served ~7.1 + 2.1·n ms. The 2.5× on
  per-stream cost is serving overhead (flame graph: ~89% of CPU is in gemm
  kernels; the rest — sampling with repetition penalty, SSE/JSON, OpenMP
  sync — scales per stream).
- TTFA p50/p95 (ms), steady, probe against N background streams
  (stock → pause → pause+admit):
  - N=8: 193/473 → **114/323** → 116/520 (underruns prebuffered: 14 → 6 → 0)
  - N=16: 319/626 → 292/597 → 294/1013 (391 → 273 → 0)
  - N=24: 427/744 → 408/922 → 927/1782 (51891 → 46180 → 3)
  - N=32: 450/864 → 455/976 → 786/1637 (118320 → 117232 → 8)
- Burst of 6 at N=16: stock 486/712 with 102 underruns; pause 417/620 with
  62; admit 3204/9841 with 0.
- Vocoder: 1.0 + 1.459 ms/frame (24× real-time on one core); first chunk 8.3 ms.
- Background-restart prefills (~400 tokens) cost ~300-330 ms during which no
  stream gets a token: the single largest underrun cause near capacity.

## VM changes and state

- Installed (sudo apt): nothing new (perf, bpftrace, cmake, g++ were present).
- sysctl: `kernel.perf_event_paranoid` 4 → 1 (not persisted).
- Everything else lives inside `~/tts-scheduler/` (llama.cpp build ~1.1 GB,
  models 146 MB, venv ~700 MB). No servers left running; all processes
  started by this project were stopped by PID.
- Disk after everything: ~5.6 GB free (started at 6.7 GB).

## Open questions / decisions for Rahul

1. The admission middle ground (admit 2-3 newcomers, cap the defer) is
   unexplored and is the most likely place a "best of both" row exists.
2. Watermark sensitivity (high/low = 3000/1500 ms was a first guess that
   worked) — worth one sweep if this goes on a resume, to show the choice is
   not magic.
3. Whether to upstream the step tracer as a llama.cpp PR (the pause policy is
   experiment-grade; the tracer is generally useful).
