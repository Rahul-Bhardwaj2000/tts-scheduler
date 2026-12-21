# Observability labs — what each lab reveals

Spoilers for `OBSERVABILITY.md`. Numbers are from running every lab on this
VM on 2026-12-21 with the 16-stream lab load; yours will wobble with ambient
load but the shapes should match.

## Lab 1 — step tracing

- **Per-stream step cost.** Gen-only steps line up on step_ms ≈ 7.1 + 2.1·n
  through the serving stack (fit in `results/gain-model.json`), vs
  4.48 + 0.856·n for the bare engine. One extra stream ≈ 2 ms per step served.
- **What stalls everyone: prefill.** A background-stream restart prefills
  ~400 prompt tokens in one batch: a single ~300-330 ms step during which no
  stream gets a token. These are the big spikes in the bottom panel and the
  dominant cause of underruns near capacity — not decode speed.
- **Probe anatomy.** A probe's ~49-token prefill is one modest step
  (~35-60 ms); its 5th token (first decodable chunk) lands 4 decode steps
  later. At 16 background streams that is ~35 + 4×41 ≈ 200 ms stock, which is
  why pausing (which shrinks those 4-5 steps) helps, and why nothing helps
  the part that is the prefill of the probe itself.

## Lab 2 — /metrics

Over a 10 s window under the lab load: Δtokens_predicted ≈ 4500,
Δn_decode ≈ 180 → ~25 tokens per step, ~18 steps/s, ~450 tok/s aggregate.
That confirms continuous batching is working, and gives *averages only*: no
per-step duration, no batch composition, no per-stream state. You cannot get
the step-time curve or see a pause window from this endpoint; that is exactly
the gap the lab-1 tracer fills.

## Lab 3 — perf stat

- `/sys/bus/event_source/devices/` holds only `breakpoint kprobe msr software
  tracepoint uprobe` — **no `cpu` PMU at all**. Every hardware counter
  (cycles, instructions, cache-misses, ...) prints `<not supported>`. This
  Azure guest (like most) does not virtualize the PMU; the hypervisor keeps
  it. So cycles-based analysis is impossible here: no IPC, no cache-miss
  rates, no uncore bandwidth counting.
- The software set still earns its keep: `task-clock` showed 2.99 CPUs
  utilized (the three pinned cores saturated) and ~6 200 context
  switches/s — that is the OpenMP threads sleeping/waking at step boundaries,
  a real cost at 2 ms steps (see lab 6).

## Lab 4 — flame graph

From 15 s / 8 883 samples during the lab load:

- ~89% of samples are inside `ggml_graph_compute_thread`; of that, ~62% is
  `ggml_compute_forward_mul_mat`, almost all in
  `tinyBLAS_Q0_AVX<block_q8_0>::gemm4xN<4|3|2>` — the Q8_0 matmul kernels.
- The remaining ~10-11% (sampling with repetition penalty, SSE/JSON
  serialization, HTTP threads, slot bookkeeping, `update_slots` itself) plus
  OpenMP synchronization is what turns 0.86 ms/stream into 2.1 ms/stream:
  the serving overhead scales *per stream per token*, so it lands on `b`,
  not `a`. The flame graph is the direct evidence for RESULTS.md §1's claim
  that the stack, not the model, halves served capacity.

## Lab 5 — the Python client

- `pidstat` during the 16-stream load: the client uses ~**4% of its core**
  (0.6% wait). The harness is nowhere near being the bottleneck at the loads
  this project reports; linear extrapolation puts client saturation far above
  the server's capacity, so measured TTFA/underruns are server-side truth.
- The py-spy flame graph is mostly epoll idle; the busy slices are
  `aiter_lines` SSE parsing and `json.loads` per token. If you push the load
  far higher, that is where the client would saturate first — and a saturated
  client *inflates* measured TTFA and invents underruns, which is why this
  check exists.

## Lab 6 — run-queue latency

From `tools/runqlat.bt` over 10 s of load:

- The bulk of wakeups get a CPU in **2-4 µs** (scheduling is not a tax in the
  common case).
- A clear second mode at **32-128 µs** (~20k wakeups): the OpenMP worker
  handoff at each step boundary — with ~18 steps/s × 3 threads × several
  syncs per step this is the structural cost of tiny steps.
- A tail of hundreds of wakeups in the **1-4 ms+** buckets and ~5 500
  preemptions/10 s: other tenants of the shared VM do run on the pinned
  cores (the `@oncpu` map shows kworkers, rcu_sched and other workloads'
  threads alongside llama-server). This tail is what produces the step-ms
  spikes in lab 1 that have no prefill above them — and it is why every
  result table records the load average and run-to-run spread.

## Lab 7 — memory bandwidth

- readbw ceiling on cores 0-2: **~43 GB/s best (36 median) while the server
  idles**; ~45-55 GB/s on a quiet machine (membench results_raw.txt).
- Implied weight traffic from the step curve: batch 1 needs ≥ **37.3 GB/s**
  — right at the ceiling. **A batch-1 decode step is memory-bandwidth-bound**:
  step time ≈ model bytes ÷ bandwidth (85 MB ÷ ~40 GB/s ≈ 2.1 ms ≈ the
  measured 2.28 ms).
- By batch 8 the implied traffic is 7 GB/s and falling: the weight read is
  amortized across the batch and the step becomes compute-bound (the gemm
  towers of lab 4). That amortization is exactly why batching raises
  throughput — and its inverse is why *removing* streams from a step
  (pausing) shortens it by the per-stream compute share (b), not by the
  weight-read share (a).

## Lab 8 — Perfetto

- The converted step trace gives one track per slot; zooming into a probe
  arrival shows, on one screen: the probe's `prefill(49)` slice, `PAUSED`
  slices appearing simultaneously on the high-buffer slots, the `step_ms`
  counter dropping from ~41 ms to ~15-25 ms for the pause window, and the
  window ending the moment the probe's 5th token exists. That single zoomed
  screenshot is the interview answer to "show me the mechanism working."
- What Perfetto adds over the lab-1 PNG: cursor measurement of any interval,
  per-slice args (token counts, buffer estimates), and zoom without
  re-rendering. What it does not add here: the OS truth underneath — for
  that `perf sched latency` shows per-task scheduling delay (neighbor
  workloads' threads reaching multi-ms max delays during load), the same story as
  lab 6 from a different tool.
