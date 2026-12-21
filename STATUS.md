# Status

Updated: 2026-12-21 ~00:45 UTC

## Done
- Milestone 1 (committed): prior art spot-checked (VoxServe, LiveServe/OmniCast,
  Andes — all verified against sources, see README §1), model chosen
  (Soprano-1.1-80M, 15.625 audio tok/s, Apache-2.0, ungated), engine chosen
  (llama.cpp server pinned at v1.2.0, built in third_party/llama.cpp/build).
- Soprano verified end to end on this VM: /completion with prompt
  `[STOP][TEXT]{text}[START]` yields audio tokens (41 tokens = 2.6 s for a short
  sentence); /v1/audio/speech and llama-tts produce real non-silent 32 kHz WAVs.
- Single-stream LM speed: ~444 tok/s (28x the playback rate). Prefill ~1150 tok/s.
- Vocoder cost measured (results/decoder-cost.json): 1.0 ms + 1.459 ms/frame;
  derived first-chunk (5 tokens) ≈ 8.3 ms, steady chunk (9 tokens) ≈ 14.2 ms.
- Load generator bench/ttsload.py (listener model: playback clock, buffer,
  TTFA to first decodable chunk, underrun/stall detection) tested against
  tools/mock_server.py in both fast (no underruns) and too-slow (underruns
  detected) regimes.
- First batched-bench sweep: per-stream rate still 34 tok/s at 32 streams, so
  real-time capacity is well beyond 32; full 5-repeat curve up to 64 running now.

## In progress
- Milestone 2: scripts/step_curve.sh running (5 reps, B=1..64) in background.

## Notes / gotchas for anyone picking this up
- Port 8080 belongs to the live personal-assistant service (`pa-serve`).
  This project uses 127.0.0.1:8090. Start server: `scripts/serve.sh`.
- The serving experiments run the LM only (no mmproj); vocoder cost is added
  analytically from results/decoder-cost.json — labelled as derived in results.
- llama-tts caps generation at 512 frames by default; irrelevant for the server
  path but explains truncation in decoder-cost points.

## Blocked
- Nothing.

## Running processes started by this project
- Background task: scripts/step_curve.sh (llama-batched-bench on cores 0-2).
  No server currently listening (smoke-test servers were killed by PID).
