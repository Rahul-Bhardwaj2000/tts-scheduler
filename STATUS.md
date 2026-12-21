# Status

Updated: 2026-12-21 ~01:00 UTC

## Done
- Milestone 1 (committed): prior art spot-checked, Soprano-1.1-80M chosen,
  llama.cpp v1.2.0 pinned and built. See README.
- Milestone 2 (committed): engine step-time curve, 5 reps:
  step_ms = 4.48 + 0.856*streams; real-time capacity 64 streams engine-only.
  The server path is ~2x costlier per stream (sampling + SSE): ~57.8 ms/step at
  batch 32 vs 32.3 engine-only, so server-path capacity is nearer ~24-30.
- Milestone 3 (committed): bench/ttsload.py listener-model load generator
  (playback clock, buffer, TTFA to first decodable chunk + measured vocoder
  cost, raw & 250ms-prebuffer underrun accounting, steady & burst modes,
  cancelable background streams), validated against tools/mock_server.py.
  Vocoder cost measured: 1.0 ms + 1.459 ms/frame (results/decoder-cost.json).
- Milestone 4 (committed): buffer-aware pausing + admission control patch
  against pinned llama.cpp (patches/, env-flag gated LLAMA_BA_*), per-step
  JSONL trace, 22-check unit test suite for the pure policy. Smoke A/B at
  bg=16: TTFA p50 317->220 ms, p95 592->280 ms.

## In progress
- Milestone 5: full matrix running in background since ~00:49 UTC
  (scripts/run_matrix.sh: stock|pause|pause_admit x bg 8/16/24/32 x 5 reps
  steady + burst runs; ~1 h). Then bench/matrix_report.py + bench/gain_model.py.

## Next
- Milestone 6: observability labs. Assets ready: tools/runqlat.bt,
  tools/plot_trace.py, tools/trace_to_perfetto.py, tools/membench (copied from
  inference-bench), FlameGraph clone, py-spy. Labs will run against a dedicated
  lab server after the matrix finishes, every command verified.

## Notes
- Port 8090 (8080 belongs to the personal assistant). Server pinned cores 0-2,
  client core 3.
- sysctl changed: kernel.perf_event_paranoid 4 -> 1 (for perf labs; will note
  in README). This VM exposes NO hardware PMU (no cycles/instructions
  counters): perf must use software events; membench measures bandwidth.

## Running processes started by this project
- scripts/run_matrix.sh (pid noted in scratchpad; starts/stops its own
  llama-server instances on 127.0.0.1:8090, pinned to cores 0-2).
