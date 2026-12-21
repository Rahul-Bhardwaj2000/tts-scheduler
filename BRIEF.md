# Brief: buffer-aware scheduling for text-to-speech serving

You are building a small inference-performance experiment for Rahul, a systems engineer (about 5 years of performance/infra work, strong C++, newer to ML inference) who wants a resume project he can defend line by line in interviews. You are running on his CPU VM. Build and run everything in this directory, `~/tts-scheduler/`. Work autonomously until the milestones below are done or you hit a real blocker. Keep `STATUS.md` in this directory up to date as you go (what is done, what is running, what is blocked), because Rahul and another Claude session will read it to follow progress.

## The idea being tested

Text-to-speech models built on a language model emit audio tokens that are played at a fixed rate (Orpheus: about 83 tokens per second of speech, 7 tokens per codec frame). A stream that generates faster than playback just accumulates buffered audio. A serving engine with continuous batching gives every active stream one token per step, and step time grows with the number of streams in the step.

Hypothesis: when a new stream arrives, temporarily leaving streams that hold buffered audio out of the batch makes each step shorter, so the newcomer reaches its first audible chunk sooner, at no audible cost to the paused streams. This does NOT raise steady-state capacity (larger batches are more efficient, so pausing lowers total output). It only needs headroom: at full load nobody has a buffer to spend.

**Primary metric:** time to first audio for a newly arriving stream (p50 and p95), at fixed numbers of already-running streams, under the condition that no existing stream ever underruns (runs out of buffered audio). Compare stock scheduling against buffer-aware pausing at several load levels.
**Secondary:** underruns during a burst of arrivals, with and without admission control that delays a start instead of letting everyone stutter.

The size of the gain depends on the shape of the step-time curve: fixed cost per step versus cost per stream. So the step-time-versus-stream-count curve is the first real measurement, and it is published next to every result. If the curve is flat, say so plainly; that is a finding, not a failure to hide.

## What has NOT been verified (check before building on it)

- Which small LLM-based speech model can generate faster than playback on this VM. Orpheus is about 3.3B weights and almost certainly cannot on 4 CPU cores; confirm with arithmetic or a quick measurement and move on. Candidates recalled but not checked: NeuTTS Air (about 0.5B, GGUF, aimed at CPU), OuteTTS (0.5B to 1B, llama.cpp). Verify each one's licence, whether it is gated, its tokens-per-second-of-audio requirement, its codec, and how many tokens its streaming decoder needs before the first audio chunk (28 tokens / 4 frames was recalled for Orpheus's reference decoder, unconfirmed). Pick one and write down why.
- Prior art: check whether buffer-aware or deadline-aware scheduling for TTS serving already exists (vLLM, llama.cpp server, Baseten's Orpheus write-ups, papers). Record what you find with links in the README. Existing work does not kill the project; it gives a comparison point.
- The engine. An earlier project of his at `~/inference-bench/` runs the vLLM CPU wheel on this same VM with a load generator and report scripts. Read its README, scripts and results first and reuse its patterns (and code, by copying into this project, not by editing that one). Decide between vLLM (CPU build) and llama.cpp's server as the baseline engine, based on which serves the chosen model and which scheduler you can cleanly patch. State the reason.

## This VM is shared: be careful

- Azure, Ubuntu 24.04, 4 vCPUs (AMD EPYC 9V45), 15 GB RAM with about 11 GB available, no swap, passwordless sudo, and only about 6.5 GB of free disk. `perf`, `bpftrace`, `cmake`, `g++` are installed. A Perfetto `tracebox` binary exists under `~/hardware-benchmarking/`.
- The VM hosts his live personal-assistant service (public, behind Caddy, with a Phoenix tracing server) and several long-running `claude` sessions in tmux. Do not stop, restart, reconfigure or signal any process you did not start. Stop only your own, by PID. Do not touch `~/personal-assistant`, the other tmux sessions, or any directory outside this one except to read `~/inference-bench` and `~/hardware-benchmarking`.
- Bind every server you start to 127.0.0.1. Do not open ports, change firewall or network settings, or touch `/etc/caddy`.
- sudo is allowed only for `apt-get install` of profiling or build packages and for `perf`/`bpftrace` invocations and the sysctls they require (e.g. `perf_event_paranoid`); note any sysctl you change in the README. Nothing else system-wide.
- Watch disk: check `df -h /` before each download, keep at least 2 GB free, use a 4-bit or otherwise small model file. Do not delete files you did not create to make room; if space is the blocker, stop and write that in `STATUS.md`.
- Other sessions use CPU intermittently, so a benchmark can be disturbed. Record load average with each run, repeat runs (at least 5 per configuration), and report spread, not a single number. Pin server and client to separate cores as inference-bench does.

## Milestones, in order

1. **Prior art and model choice** written into the README.
2. **Baseline running**, with the step-time curve: step duration at 1, 2, 4, 8 (and more if it stays real-time) concurrent streams, and the real-time capacity (largest stream count where every stream stays at or above playback rate).
3. **Load generator that models a listener:** per-stream playback clock and buffer accounting, time to first audio measured to the first decodable audio chunk (run the real codec at least once to get its true cost and include it), underrun detection. A mock server mode for testing it without a model, as inference-bench has.
4. **The scheduler change:** buffer-aware pausing inside the engine. The server has to estimate each stream's buffer itself (tokens emitted versus time since that stream's first chunk at the playback rate). Policy to start from: while any stream is still before its first audio chunk, leave out streams whose estimated buffer is above a high watermark; bring a stream back when it drops to a low watermark; prefer pausing the streams with the longest context first, since they cost the most per step. Keep it behind a flag so stock behaviour is one switch away. Unit-test the policy in isolation.
5. **Results:** a table with one row per configuration (stock; pausing; pausing plus admission control), across load levels, with p50/p95 time to first audio, underrun counts and run-to-run spread. Then a short section that fits "fixed cost plus per-stream cost" to the measured curve, checks that the predicted gain matches the measured gain, and applies the same formula to GPU estimates as a clearly labelled projection, not a measurement.
6. **Observability labs.** Rahul asked for this specifically: he wants to learn the tools and see the bottlenecks himself so he can defend the work. Write `OBSERVABILITY.md` as hands-on labs against this exact project. Each lab: the question it answers, the tool, the exact command to run on this VM, and what to look at in the output. Cover at least: engine-level step tracing you add yourself (step duration, which streams were in the batch, prefill versus generation tokens) with a timeline plot; the engine's own metrics endpoint; `perf stat` (check which hardware counters this Azure VM actually exposes and say so) and `perf record` with a flame graph; a Python sampling profiler if the engine has Python in the loop; off-CPU or scheduler-latency analysis with `bpftrace` or `perf sched`; a memory-bandwidth measurement to test whether a step is memory-bound; and Perfetto if it adds something the others do not. He learns concepts first and does not want answers spoiled: put what each lab should reveal in a separate `OBSERVABILITY-ANSWERS.md`, not next to the commands. Run every command yourself first so the labs work as written.

## How to work

- Make this directory a local git repository and commit as you go, so the history shows each step. Do not add a remote and do not push anywhere.
- If you patch an engine, keep the patch as a small diff file against a pinned upstream commit, with a script that applies it, so the change is reviewable.
- Only download models and code from their official sources (the model's own Hugging Face repository, the engine's own GitHub repository). Do not send any of Rahul's personal details to outside services.
- Never present an estimated number as measured. Label estimates. If something fails or a result is negative or small, report it as it is with the output.
- Plain, direct writing in the README: what was run, on what, what was measured, what it shows.

## When you finish or block

Write `REPORT.md`: which milestones are done and verified, which are not and why; the model and engine chosen and the reasons; the step-time curve; the results table with spread; anything on the VM you installed or changed; disk left; and the open questions or decisions that need Rahul. Raw facts first, then your reading of them. Then update `STATUS.md` to say so.
