# Status

Updated: 2026-12-21 ~03:00 UTC

## All six milestones are done and committed. See REPORT.md for the summary.

1. Prior art + model/engine choice: README §1-3.
2. Step-time curve + capacity: results/step-curve.json, RESULTS.md §1.
3. Listener-model load generator: bench/ttsload.py (+ mock server).
4. Buffer-aware pausing + admission control: patches/ (92-line diff + header
   vs pinned llama.cpp v1.2.0), unit tests in tests/ (22 checks pass).
5. Results matrix: RESULTS.md (3 configs x 4 loads x 5 runs + burst,
   gain-model check, GPU projection labelled as projection).
6. Observability labs: OBSERVABILITY.md (all commands run and verified),
   answers in OBSERVABILITY-ANSWERS.md.

## Blocked
- Nothing.

## Running processes started by this project
- None. All servers and loads were stopped by PID.

## For anyone picking this up
- Serve: `scripts/serve.sh` (127.0.0.1:8090; 8080 is in use by another
  service). Full experiment: `scripts/run_matrix.sh` (~1.5 h).
- Open items (knob sweeps, upstreaming the tracer) in REPORT.md's last section.
