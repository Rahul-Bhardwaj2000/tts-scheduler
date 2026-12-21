# tts-scheduler: buffer-aware scheduling for LLM-TTS serving on CPU

An inference-performance experiment: when a new text-to-speech stream arrives at a
continuously-batched serving engine, does temporarily pausing streams that hold
buffered audio get the newcomer to its first audible chunk sooner, without any
paused stream underrunning?

Everything here runs on one shared Azure VM: 4 vCPUs (AMD EPYC 9V45, Zen 5),
15 GB RAM, CPU only. See `BRIEF.md` for the full problem statement, `STATUS.md`
for current progress.

## 1. Prior art

A survey (search done 2026-12-21, full notes in `PRIOR-ART-SURVEY.md`) found that
**the core idea is already published as a concept in 2026**, in at least three
speech-serving systems, with text-streaming ancestors from 2024. The three
closest systems, spot-checked against their sources:

- **VoxServe** ([arXiv:2602.00269](https://arxiv.org/abs/2602.00269), UW/GT/Stanford,
  [code](https://github.com/vox-serve/vox-serve)) — a TTS-serving framework where
  "a request's first chunk and chunks close to their playback deadline go to the
  urgent lane" (abstract, verified). Claims 1.5× the sustainable request rate of
  the best existing system at a 200 ms time-to-first-audio target without playback
  stalls. v2 defers *prefill admission* (bounded at 100 ms) when running streams
  have little slack — the mirror image of our admission-control secondary
  experiment — but explicitly does **not** throttle decode for well-buffered
  streams. (The v1/v2 threshold details are from the survey's read of the full
  text; I verified the abstract-level claims.)
- **LiveServe/OmniCast** ([arXiv:2606.22983](https://arxiv.org/html/2606.22983),
  CUHK) — verified: three urgency tiers (U0 = playing with buffer at or below a
  safe level, U1 = no first audio yet, U2 = buffered ahead), scheduled U0→U1→U2
  under a per-round token/KV budget, so well-buffered streams are *delayed* (its
  wording) rather than hard-paused. Verified numbers: P90 audio time-to-first-packet
  down 1.55× on average (up to 2.21×), 1.13 s → 0.68 s under Poisson arrivals, and
  ~75% of "calculated-but-unheard" tokens eliminated. Built on vLLM-Omni, measured
  on 8×H200.
- **Andes** ([arXiv:2404.16283](https://arxiv.org/html/2404.16283v2), 2024) — the
  text-streaming ancestor both speech papers cite. Verified: it schedules by QoE
  gain per unit context length with a greedy knapsack-style heuristic, deprioritises
  requests that have "accumulated enough tokens for the user to consume", and was
  implemented in vLLM. Verified numbers: up to 4.7× average QoE, up to 61% GPU
  saving, average TTFT 10.5 s → 1.8 s while token speed fell only 11.2 → 10.9 tok/s.
  For text the consumption rate is a guess (reading speed); for TTS it is exact.

Also relevant (from the survey, not independently re-checked): the Nari Labs
Qwen3-TTS engine (first-audio requests anchor each batch), TokenFlow
([arXiv:2510.02758](https://arxiv.org/abs/2510.02758), pauses high-buffer requests,
on SGLang), Scorpio (credit-based step skipping from TPOT slack, vLLM fork),
vLLM-Omni PR #10194 (client-side burst buffering only, no scheduler change), and
the Baseten/SAIL Orpheus write-ups (throughput engineering, no playback-aware
scheduling; SAIL reports mean TTFB 540 ms at 216 streams — the number this idea
attacks).

**Where this project sits.** Nothing found implements a hard buffer-threshold
pause (high/low watermark, longest-context-first) inside a *stock* engine's decode
loop as a small reviewable patch, publishes the step-time-versus-batch-size curve
that determines the gain, or measures any of this on CPU where step time is
strongly batch-size dependent. The published systems are GPU-scale schedulers with
soft priority ordering under token budgets; this project is the minimal,
measurable version: one engine (llama.cpp server), one policy behind a flag, the
step-time curve published next to every result, and a fixed-cost/per-stream-cost
model checked against the measured gain. Results must be read against VoxServe,
LiveServe/OmniCast and Andes, not presented as a new idea.

## 2. Model choice: Soprano-1.1-80M

Candidates surveyed in `MODEL-SURVEY.md` (facts I rely on re-verified today).
The chooser constraints: runs faster than its playback token rate on ~3 Zen 5
cores *with headroom at several concurrent streams*; official or
engine-org GGUF; not gated (no HF token exists on this VM); licence that allows
publishing results; a codec whose first-chunk cost we can actually measure on CPU.

| Candidate | audio tok/s needed | gated | licence | verdict |
|---|---|---|---|---|
| **Soprano-1.1-80M** | **15.625** | no | Apache-2.0 | **chosen** |
| NeuTTS Air (0.7B) | 50 | yes (auto) | Apache-2.0 | no HF token on VM; 50 tok/s is marginal beyond ~2 streams |
| NeuTTS Nano (229M) | 50 | yes (auto) | NeuTTS Open License 1.0 | same gate; non-OSI licence |
| OuteTTS-0.3-500M | ~85–90 (75 codec + word/markup tokens) | no | CC-BY-SA-4.0 | needs ~2.5× the per-stream rate vLLM bf16 achieved for the same backbone size; WavTokenizer path removed from current llama.cpp |
| OuteTTS-1.0-0.6B | ~195 | no | Apache-2.0 | far beyond this CPU |
| Orpheus 3B | ~82 | yes (auto) | Apache-2.0 | 3.8B params, hopeless on 4 CPU cores (would need ~2.5 GB/step·82 steps/s ≈ 200 GB/s of weight traffic) |
| Kani-TTS 370M | 50 | no | licence conflict (lfm1.0 vs Apache) | no GGUF; codec needs NeMo toolkit |

Why Soprano wins, specifically:

- **Headroom is the experiment.** The hypothesis only operates when streams can
  generate faster than playback. Soprano needs 15.625 tok/s per stream
  (2048 samples per token at 32 kHz, verified in
  [`soprano/tts.py`](https://github.com/ekwek1/soprano/blob/main/soprano/tts.py):
  `TOKEN_SIZE = 2048`, `wavfile.write(..., 32000, ...)`). An 80M-param backbone
  (Qwen3 arch, 17 layers, d=512) should decode at hundreds of tok/s on 3 cores
  — measured below, not assumed — giving a real-time capacity of many streams,
  so the step-time curve and the scheduling policy have room to act.
- **Ungated, Apache-2.0** both for weights (`ekwek/Soprano-1.1-80M`) and the GGUF
  conversion (`ggml-org/Soprano-1.1-80M-GGUF`, the llama.cpp org's own
  auto-conversion; verified `gated: False`, `license:apache-2.0`, files
  `Soprano-1.1-80M-Q8_0.gguf` 85 MB, `mmproj-Soprano-1.1-80M-F16.gguf` 61 MB).
  Caveat recorded: the GGUF is from the engine org, not the model author.
- **The codec runs inside llama.cpp.** The Vocos-style decoder ships as the
  mmproj GGUF and runs in ggml on CPU, so its true first-chunk cost is measurable
  here without a 2 GB torch install (disk budget is ~6.5 GB total).
- **Known streaming geometry** (verified in `soprano/tts.py`): the decoder has a
  receptive field of 4 tokens and emits 2048-sample (64 ms) chunks; the first
  decodable chunk needs `RECEPTIVE_FIELD + chunk_size = 5` generated tokens.
  Caveat: the decoder consumes the LM's hidden states, not token ids, so
  client-side decode from a token stream is impossible; the load generator takes
  token timing from `/completion` streaming and adds the separately measured
  decoder cost (labelled as such in results).
- Single fixed voice, no reference-audio prefill (prompt is just
  `[STOP][TEXT]{text}[START]`), no phonemizer dependency. Official sampling:
  temperature 0.0, top_p 0.95, repetition_penalty 1.2.

Runner-up: NeuTTS Nano Q4 + `neucodec-onnx-decoder-int8` is the better model if a
HF token ever lands on this VM *and* true client-side chunked decode is wanted
(token-id input), at the cost of 50 tok/s per stream and a 175–650-token
reference prefill per request.

## 3. Engine choice: llama.cpp server (pinned, patched)

Two candidates, per the brief. Decided by one measured fact and one structural one:

- **vLLM CPU cannot serve any candidate in real time here.** The sibling project
  `~/inference-bench` measured Qwen2.5-0.5B-Instruct bf16 on this VM's vLLM CPU
  wheel at ~35 tok/s single-stream (TPOT 28 ms), falling to ~25 tok/s/stream at
  c=8. Every surviving TTS candidate with a vLLM-servable checkpoint needs 50+
  tok/s/stream (no quantized checkpoints exist for the TTS models, and the CPU
  wheel's quantization story is limited). A fresh vLLM venv would also cost
  3.3 GB of the ~6.5 GB free disk.
- **llama.cpp serves Soprano natively** (model + decoder GGUF, `/tts` endpoint and
  plain `/completion` for the LM alone) and its server scheduler is one readable
  C++ function (`update_slots()` in `tools/server/server.cpp`) with slot-based
  continuous batching — the right surface for a small, reviewable scheduling
  patch, kept as a diff against a pinned release (`v1.2.0`, 2026-12-16) with an
  apply script.

What is reused from `~/inference-bench`: the measurement discipline (pin server
and client to separate cores, ≥5 repeats per configuration, record load average,
report spread), the loadgen/report/mock-server structure, and its vLLM baseline
numbers as the cross-engine reference point for the same-size backbone.

## 4. Results

Headline (full tables, spread, model fit and GPU projection in
**[RESULTS.md](RESULTS.md)**): at loads with real-time headroom, buffer-aware
pausing cuts a newcomer's time-to-first-audio **p50 by 41%** (193 → 114 ms at
8 background streams, p95 473 → 323 ms) while *reducing* background underruns;
the measured gain matches the fixed-cost/per-stream-cost model within 13%.
The gain shrinks with load and vanishes at saturation (measured -5 ms at 32
streams) because saturation leaves no buffer to spend — the mechanism's own
boundary condition, predicted up front in the brief. At and beyond capacity,
only admission control protects established streams (≤8 prebuffered underruns
vs ~118 000 for stock at 32 streams), at the cost of start latency. The
serving stack itself (sampling, SSE, HTTP threads) multiplies the engine's
per-stream step cost by 2.5, halving served capacity: an independent finding
the flame-graph lab pins down.

## 5. Observability labs

`OBSERVABILITY.md` holds eight hands-on labs against this project (step
tracing, /metrics, perf stat/record + flame graphs, py-spy, bpftrace
run-queue latency, memory bandwidth, Perfetto), each run and verified on this
VM; `OBSERVABILITY-ANSWERS.md` has the spoilers. One lab finding worth
flagging here: **this Azure guest exposes no hardware PMU** (no
cycles/instructions/cache counters; only software events and tracepoints),
so the labs measure bandwidth by benchmark and sample by task-clock.

## System changes made on this VM

- `sudo sysctl kernel.perf_event_paranoid=1` (was 4), for the perf labs.
  Not persisted; a reboot restores the default.
- Installed into this repo only (no system packages beyond what was present):
  llama.cpp build, Python venv (httpx, matplotlib, py-spy), FlameGraph clone.

## Repository layout

```
BRIEF.md              the task
PRIOR-ART-SURVEY.md   prior-art survey (another agent's, spot-checked here)
MODEL-SURVEY.md       model-candidate survey (another agent's, facts re-verified)
RESULTS.md            milestone 5: tables, spread, model fit, GPU projection
OBSERVABILITY.md      milestone 6: hands-on labs (answers kept separate)
REPORT.md             final report: what is done, verified, open
STATUS.md             live progress
patches/              the scheduler change as a diff vs pinned llama.cpp v1.2.0
tests/                unit tests for the pure scheduling policy
bench/                load generator (listener model), reports, gain model
scripts/              serve, step curve, decoder cost, full matrix
tools/                mock server, plots, perfetto converter, runqlat.bt, membench
results/              everything measured (step curve, matrix, traces, plots)
```

Reproduce: `scripts/serve.sh` needs `models/Soprano-1.1-80M-Q8_0.gguf` (and
the mmproj for audio) from `ggml-org/Soprano-1.1-80M-GGUF` on Hugging Face,
plus a llama.cpp v1.2.0 clone in `third_party/llama.cpp` with
`patches/apply.sh` applied.
