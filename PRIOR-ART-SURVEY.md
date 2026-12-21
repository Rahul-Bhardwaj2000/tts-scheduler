## Prior-art survey: buffer-aware scheduling for LLM-TTS serving

**The idea is already published, in several places, all in 2026.** The closest matches are LiveServe/OmniCast, VoxServe and the Nari Labs engine; Andes and TokenFlow are the text-streaming ancestors. Pages marked "opened" were fetched and read through a summarising fetch tool, so quotes are as that tool returned them; "search result only" means I did not open the page.

### Closest prior art (speech-specific)

- **LiveServe / OmniCast** (CUHK; v1 22 Jun 2026, v2 1 Nov 2026) — https://arxiv.org/html/2606.22983v1 and https://arxiv.org/html/2606.22983 (both opened)
  - Built on vLLM-Omni 0.20.1; evaluated on Qwen3-Omni and Ming-Flash-Omni 2.0 on 8×H200.
  - Three urgency tiers: U0 = playing and buffer at or below P_safe (lowest buffer first), U1 = no first audio yet, U2 = buffer sufficient.
  - U2 streams are ordered last with a penalty that grows with buffer above P_safe. Quote: "sessions whose generated tokens are far ahead of the playback progress are delayed"; the stated effect is "freeing decode capacity for U1 first-audio requests".
  - Differences from your idea: the motivation is wasted compute on barge-in plus KV pressure; it is soft deprioritisation under a per-round token/KV budget, not a hard pause; no numeric P_safe is published; underrun-risk streams rank above newcomers.
  - Numbers: P90 audio time-to-first-packet down 1.55× on average (up to 2.21×); Poisson P90 1.13 s → 0.68 s; unheard tokens cut about 75%. One example stretches generation from about 8.2 s to about 55.3 s against 65.9 s of playback.

- **VoxServe** (UW / Georgia Tech / Stanford; v1 30 Jan 2026, v2 31 Oct 2026) — https://arxiv.org/html/2602.00269v1 and https://arxiv.org/html/2602.00269 (both opened); code https://github.com/vox-serve/vox-serve (search result only)
  - v1: startup-phase requests are prioritised "until their first audio chunk is produced", with a bounded concurrency limit. Steady-state streams get "a soft deadline based on its chunk duration and the accumulated timestamp lag", and streams not within 1 s of their deadline can be delayed. This is essentially your idea, and it includes Orpheus 3B.
  - v1 Orpheus numbers: p90 TTFA under 500 ms up to 10 req/s; streaming viability degrades past 8 req/s; claimed more than 10× baseline throughput.
  - v2: a chunk is urgent if it is the first chunk or its deadline is under 100 ms away. Prefill admission is deferred, at most 100 ms in a row, while the smallest running slack is below the prefill's estimated duration — the mirror image of your "delay a start" admission control.
  - v2 explicitly does not throttle LM decode for buffered streams. Its related work cites Andes as "pausing requests whose buffered text is ahead of the reader" and LiveServe as "throttling well-buffered ones".
  - v2 numbers: Qwen3-TTS on H100, 48 req/s at 90% SLO attainment (TTFA ≤ 200 ms and no stall) versus 32 for SGLang-Omni.

- **Nari Labs, "Pushing the Speed-Cost Frontier for Qwen3-TTS"** (19 Aug 2026) — https://narilabs.com/blog/qwen3-tts-speed-cost-frontier/ (opened); third-party restatement http://0xgosu.dev/blog/qwen3-tts-sub-50ms-serving/ (opened)
  - First-audio requests get top priority. Established streams are urgent only near their playback deadline: "Producing it earlier provides no user-visible benefit." An urgent request anchors the batch and slack work fills the remaining slots.
  - No explicit pause threshold and no admission control are described.
  - Numbers: one H100, Qwen3-TTS 1.7B, p95 TTFA under 50 ms at 10 RPS and under 100 ms at 20 RPS.

- **HorizonServe** (Aug 2026) — https://www.alphaxiv.org/abs/2608.01785 (search result only, unverified). A vLLM-Omni extension for admission and GPU allocation under mixed first-response SLOs; cited by VoxServe v2.

- **M5-TTS** — https://arxiv.org/pdf/2611.10162 (search result only). Picks codec decode batch size (4/8/16 frames) from how much audio is ahead of playback; client/CPU side, not a multi-stream scheduler.

### Text-streaming ancestors (item 5)

- **Andes** (Liu, Chung et al., 2024) — https://arxiv.org/html/2404.16283v2 (opened)
  - QoE compares the actual token delivery timeline with an ideal one: a TTFT target, then the user's reading speed. Quote: "a TDS faster than the user's consumption speed does not improve user experience."
  - The scheduler is a greedy knapsack per step (QoE gain divided by context length). Requests that have built a buffer ahead of the reader get low priority and are preempted first. A client token pacer smooths delivery, and the server generates "just enough tokens so that the Token Pacer does not run out".
  - Implemented in vLLM 0.6.1. Numbers: up to 4.7× average QoE or 61% GPU saving; on BurstGPT, TTFT 10.5 s → 1.8 s while token speed only falls 11.2 → 10.9 tok/s.
  - Relation to your idea: it is the same mechanism with reading speed (about 3–5 tok/s, a distribution) in place of playback rate. For TTS the consumption rate is exact (about 83 tok/s for Orpheus), the buffer is measured rather than estimated, and underrun is a hard audible failure. Andes mentions speech speed only in passing and was triggered by KV memory pressure, not step time.

- **TokenFlow** (EuroSys 2026) — https://arxiv.org/abs/2510.02758 (search result only). Built on SGLang; described as "buffer-aware": prioritises by token-buffer occupancy and consumption rate, and pauses high-buffer requests. Reported up to 80.2% lower P99 TTFT and 82.5% higher effective throughput.

- **Scorpio** — https://arxiv.org/html/2505.23022v1 (opened). vLLM fork with credit-based batching: each request earns credit proportional to its TPOT slack and joins a decode step only when credit reaches 1.0, so loose-TPOT requests skip iterations. Admission rejects requests that would break the strictest TPOT. This is the per-step batch-exclusion mechanism you describe, driven by a static TPOT SLO rather than buffer state. Reported up to 14.4× goodput.

- **Tempo** https://arxiv.org/abs/2504.20068, **SLOs-Serve** https://arxiv.org/html/2504.08784v1, **Niyama** https://arxiv.org/pdf/2503.22562 (search results only). SLO- and deadline-aware serving on TTFT/TBT; none models audio playback.

- Not searched specifically: TimeBill, Sarathi-Serve, VTC, QLM, and the BBA video analogy. Nothing playback-aware surfaced for them in the general searches.

### Engines

- **vLLM** (item 1)
  - Priority scheduling RFC https://github.com/vllm-project/vllm/issues/6077 (opened): closed Sep 2024 via PR #5958. It is a static per-request priority with FCFS otherwise; no deadline, SLO, token-rate or TTS awareness. It cites Andes for inter-token latency.
  - Forum thread https://discuss.vllm.ai/t/is-fcfs-scheduling-holding-back-vllms-performance-in-production/1584 (search result only).
  - No per-request token-rate throttle or RTF-aware policy found in core vLLM.

- **vLLM-Omni** (item 1)
  - PR #10194, "initial burst buffering for streaming speech", merged 24 Nov 2026 — https://github.com/vllm-project/vllm-omni/pull/10194 (opened). Client-reserve only (hold the first N-1 chunks). It diagnoses that a newcomer's prefill blocks in-flight decode for about 100–500 ms, and it does not change scheduling.
  - Issue #3535 reportedly sets a p95 underrun target and says it "needs a separate scheduler RFC" — seen only via a mirror that returned 403, unverified.
  - TTS engineering blog https://vllm.ai/blog/2026-06-23-vllm-omni-tts (opened): no playback-aware scheduling. Qwen3-TTS time-to-first-packet is 70 ms at concurrency 1 and 1128 ms mean at concurrency 64.
  - PR #9519 https://github.com/vllm-project/vllm-omni/pull/9519 (opened, unmerged): throughput batching only.

- **llama.cpp server** (item 2) — https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/tools/server/README-dev.md (opened)
  - `update_slots()` iterates all active slots into one shared batch. No slot priority, pause, per-slot rate limit or deadline is documented.
  - PR #22851 "Add preemptive priority scheduling" is router/model-level and closed (search result only).
  - Nothing found on TTS pacing.

### Vendor write-ups (items 3 and 4)

- **Baseten Orpheus** — https://www.baseten.co/blog/canopy-labs-selects-baseten-as-preferred-inference-provider-for-orpheus-tts-model/ (opened)
  - Numbers: 83 tokens ≈ 1 s of audio; 7 → 16 real-time streams (24 with stable traffic) per H100 MIG with TensorRT-LLM; TTFB about 200 ms on the MIG and under 150 ms on a full H100; batch size up to 128 for bulk jobs.
  - The only scheduling insight is that once a stream hits 83 tok/s "you actually want to increase batch size rather than token speed". No pacing or newcomer priority.

- **SAIL "From 24 to 216"** — https://news.lavx.hu/article/from-24-to-216-a-systematic-performance-engineering-journey-for-llm-based-tts (opened; secondary coverage of a silares.com post). Orpheus on vLLM on an H100: 24 → 216 concurrent streams at RTF under 1, with mean TTFB 540 ms and p99 630 ms at 216. Pure engineering (pinned memory, 2-D decode batching, async scheduling); no buffer-aware policy. That TTFB is the number your idea would attack.

- **Kyutai** — https://kyutai.org/next/tts and https://github.com/kyutai-labs/delayed-streams-modeling (search results only). The Rust server batches fixed-frame-rate streams: 16 connections at more than 2× real time on an L40S, or 32 at 350 ms latency in Unmute. Nothing found on buffer-based skipping.

- **Deepgram** — https://deepgram.com/blog/why-tts-latency-grows-with-response-length (search result only). Discusses RTF above 1 draining the buffer; no scheduler detail.

- **Cartesia, ElevenLabs, Sesame, Fish Audio, Together, Fireworks, Modal, Riva/Triton, Canopy's own repo**: nothing found on pacing or playback-aware batching, from one combined search — not exhaustive.

### Item 6: exact open-source implementation

Nothing found that implements a hard "pause streams holding more than X ms, to speed newcomers" on Orpheus with vLLM or llama.cpp. VoxServe (open source) and LiveServe are the nearest.

### Verdict

1. The idea is not novel as a concept: LiveServe/OmniCast, VoxServe v1 and the Nari Labs engine all prioritise first-audio requests and defer streams with playback slack.
2. Andes (2024) and TokenFlow (2025) are the text-streaming ancestors, and both speech papers cite Andes as such; Scorpio already does per-step batch exclusion in a vLLM fork.
3. Admission control that delays starts to protect running streams exists in VoxServe v2 (prefill deferral, 100 ms cap) and Scorpio (rejection).
4. Not found published: a hard buffer-threshold pause in a stock vLLM or llama.cpp decode loop for a single-stage model like Orpheus, with a step-time-versus-batch-size analysis, a published threshold, and TTFA measured against the Baseten or SAIL operating points.
5. Mainstream engines and vendor write-ups still describe FCFS, static priority or all-slots-every-step, so an implementation and measurement contribution remains open, but it must be positioned against VoxServe, LiveServe and Andes.