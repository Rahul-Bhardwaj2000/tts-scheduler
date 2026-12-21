# Observability labs

Hands-on labs against this exact project on this exact VM. Each lab states the
question, the tool, the command to run here, and what to look at. What the lab
*should reveal* is deliberately not here: work through the output first, then
compare with `OBSERVABILITY-ANSWERS.md`.

Setup common to all labs:

```bash
cd ~/tts-scheduler
# a dedicated lab server with step tracing on (cores 0-2, port 8090):
NP=40 LLAMA_BA_TRACE=/tmp/lab-trace.jsonl scripts/serve.sh > /tmp/lab-serve.log 2>&1 &
# background load to observe (16 streams, runs ~3 min; core 3):
taskset -c 3 .venv/bin/python bench/ttsload.py --name lab --background 16 \
  --probes 20 --warmup-s 5 --probe-gap-s 3 \
  --first-chunk-ms 8.3 --chunk-ms 14.2 --out /tmp/lab-results &
```

Stop the server afterwards with `kill %1` (or its PID). Every lab below was run
on this VM as written; expected output shapes are in the answers file.

---

## Lab 1 — engine-level step tracing (instrumentation you add yourself)

**Question.** What does the engine do, step by step? Who is in each decode
batch, how long is a step, and what exactly happens the moment a new stream
arrives?

**Tool.** The `LLAMA_BA_TRACE` JSONL tracer this project patches into
`update_slots()` (see `patches/`): one line per server step with the step
duration, which slots got a generation token, which were prefilling (and how
many prompt tokens), which were paused or deferred.

**Run.**

```bash
# with the lab load running (above), watch steps live:
tail -f /tmp/lab-trace.jsonl | head -20
# after a minute, plot a 30 s window as a timeline:
.venv/bin/python tools/plot_trace.py /tmp/lab-trace.jsonl /tmp/lab-timeline.png 30 60
```

**Look at.** In the JSONL: `decode_ms` against the number of entries in `gen`;
what happens to `decode_ms` on lines where `prefill` is non-empty; how many
tokens a background-stream restart prefills at once. In the PNG: the blue
prefill bars against the green decode rows; the step-duration panel's spikes.

Then answer: (a) what is the per-step cost of one extra stream? (b) what stalls
*every* stream at once, and for how long? (c) find a probe arrival (a new slot
id appearing): how many steps pass between its prefill and its 5th token?

## Lab 2 — the engine's own metrics endpoint

**Question.** What does stock llama-server already tell you without any
patching, and what is missing from it?

**Tool.** The Prometheus endpoint (`--metrics` is set by `scripts/serve.sh`).

**Run.**

```bash
curl -s http://127.0.0.1:8090/metrics
# twice, 10 s apart, to turn counters into rates:
curl -s http://127.0.0.1:8090/metrics > /tmp/m1; sleep 10
curl -s http://127.0.0.1:8090/metrics > /tmp/m2
diff /tmp/m1 /tmp/m2 | grep -E "tokens|decode|busy"
```

**Look at.** `llamacpp:tokens_predicted_total` and
`llamacpp:n_decode_total` deltas over the 10 s (tokens per second, steps per
second, tokens per step); `prompt_seconds_total` vs
`tokens_predicted_seconds_total`; the slots gauges. Then answer: could you have
computed the step-time-vs-batch-size curve from this endpoint alone?

## Lab 3 — perf stat: what hardware counting is possible here

**Question.** Is a decode step bound by compute, memory, or stalls, according
to hardware counters: and can this Azure guest even measure that?

**Tool.** `perf stat`. Note `kernel.perf_event_paranoid` was set to 1 for
these labs (recorded in README).

**Run.**

```bash
# what event sources does this VM expose at all?
ls /sys/bus/event_source/devices/
# try the standard hardware set on the busy server:
perf stat -e cycles,instructions,cache-misses,branch-misses -p "$(pgrep -f 'llama-server.*8090')" -- sleep 10
# and the software set:
perf stat -e task-clock,context-switches,cpu-migrations,page-faults -p "$(pgrep -f 'llama-server.*8090')" -- sleep 10
```

**Look at.** Which counters print numbers and which print
`<not supported>`, and what is in `/sys/bus/event_source/devices/` compared to
a bare-metal machine (where you would see `cpu`, `uncore_*`, `cstate_*`...).
Then answer: why, architecturally, would a cloud guest lack these, and what
can you still get from `task-clock` and `context-switches`?

## Lab 4 — perf record + flame graph: where do the cycles go?

**Question.** Within one decode step, how much time is matmul kernels, how
much is attention, how much is sampling, HTTP, and everything else?

**Tool.** `perf record` in sampling mode. With no cycles counter (lab 3), the
sampler has to be driven by a software clock: `-e task-clock`.

**Run.**

```bash
perf record -e task-clock -F 199 -g --call-graph dwarf \
  -p "$(pgrep -f 'llama-server.*8090')" -o /tmp/lab.perf.data -- sleep 15
perf report -i /tmp/lab.perf.data --stdio --percent-limit 2 | head -40
# flame graph:
perf script -i /tmp/lab.perf.data | third_party/FlameGraph/stackcollapse-perf.pl \
  | third_party/FlameGraph/flamegraph.pl > /tmp/lab-flame.svg
```

**Look at.** The widest towers in the flame graph: find the GEMM/matvec
kernels (`ggml_compute_forward_mul_mat` and the ggml-cpu `gemm`/`gemv`
symbols), attention ops, `common_sampler_sample` (the repetition-penalty
sampler), and anything HTTP/JSON. Compare the inference-thread stacks with the
HTTP-thread stacks (`perf report --tid=...` after finding TIDs with `top -H`).
Then answer: how much of a step is NOT model math, and does that fraction
explain the gap between the engine-only curve (4.5 + 0.86n ms) and the
server-path curve (~2.5 + ~1.8n ms) measured in lab 1?

## Lab 5 — Python sampling profiler (the Python is in the client here)

**Question.** The engine has no Python in its loop (llama.cpp is C++): the
Python in this project is the load generator on core 3. Is the *client* ever
the bottleneck, which would corrupt every latency measurement?

**Tool.** `py-spy` (installed in `.venv`).

**Run.**

```bash
# while the lab load runs, find the loadgen PID and sample it:
.venv/bin/py-spy top --pid "$(pgrep -f 'bench/ttsload.py')" --duration 10
.venv/bin/py-spy record --pid "$(pgrep -f 'bench/ttsload.py')" -o /tmp/lab-pyspy.svg -d 15
# cross-check: client CPU share while 16 streams run
pidstat -p "$(pgrep -f 'bench/ttsload.py')" 5 2
```

**Look at.** `py-spy top`: the share of samples in `aiter_lines`/JSON parsing
vs idle (`select`/`epoll`). `pidstat`: %CPU of the client against the one core
it owns. Then answer: at what stream count would the client saturate its core,
and what would that do to measured TTFA and the underrun counts?

## Lab 6 — off-CPU analysis: who steals time from the inference threads?

**Question.** A step that *computes* for 25 ms can still *take* 40 ms if the
threads sit in the run queue. How long do llama-server threads wait for a CPU,
and do the other tenants of this shared VM (other workloads and sessions) preempt them?

**Tool.** `bpftrace` on scheduler tracepoints (works without a PMU).

**Run.**

```bash
# run-queue latency histogram + preemption count over 10 s of load:
sudo bpftrace tools/runqlat.bt
# who runs on the server's cores 0-2 besides llama-server? (10 s sample)
sudo bpftrace -e 'tracepoint:sched:sched_switch /cpu <= 2 && args->next_pid != 0/
  { @oncpu[str(args->next_comm)] = count(); } interval:s:10 { exit(); }'
```

**Look at.** The shape of `@runq_us`: the bucket where most wakeups land, and
the tail (how many wakeups waited >1 ms, >10 ms). `@preempted`. In the second
command, every `comm` that is not `llama-server` is a thief on the pinned
cores. Then answer: does the run-queue tail explain the step-duration spikes
in lab 1's bottom panel that have no prefill bar above them?

## Lab 7 — memory bandwidth: is a decode step memory-bound?

**Question.** One decode step must read every weight byte once, whatever the
batch size. At batch 1, is step time just weights ÷ bandwidth? At batch 32?

**Tool.** Arithmetic from the step curve, checked against the measured
bandwidth ceiling of these cores (`tools/membench/readbw`, AVX-512 read-only;
copied from ~/inference-bench). No uncore counters exist here (lab 3), so
bandwidth is measured by benchmark, not counted.

**Run.**

```bash
# bandwidth ceiling of the 3 server cores (1 GiB array, 20 passes):
OMP_NUM_THREADS=3 OMP_PLACES="{0},{1},{2}" OMP_PROC_BIND=true \
  taskset -c 0-2 tools/membench/readbw $((1<<30)) 20
# weight traffic implied by the measured step times:
python3 - <<'EOF'
import json
model_gb = 84921216 / 1e9          # Soprano Q8_0 GGUF bytes
for row in json.load(open("results/step-curve.json"))["table"]:
    n, ms = row["streams"], row["step_ms_median"]
    print(f"batch {n:3d}: step {ms:6.2f} ms -> weight traffic >= {model_gb/(ms/1e3):6.1f} GB/s")
EOF
```

**Look at.** The implied GB/s at batch 1 against readbw's ceiling; where the
implied number collapses as batch grows. Then answer: at which batch size does
the step stop being memory-bound, what takes over, and why does that make
batching (and therefore pausing's inverse) work at all? Note the readbw number
in `tools/membench/results_raw.txt` from 2026-12-11 for comparison.

## Lab 8 — Perfetto: the step trace and the OS schedule on one timeline

**Question.** Labs 1 and 6 each show half the picture (engine steps; OS
scheduling). Can one timeline show a probe arriving, the batch shrinking, and
the threads' on-CPU state at the same moment?

**Tool.** Perfetto. Two sources: (a) this project's step trace converted to
Perfetto JSON, (b) a system-wide scheduling trace from a Perfetto `tracebox` binary (set TRACEBOX to wherever yours lives).

**Run.**

```bash
# (a) convert a step trace and open it at https://ui.perfetto.dev
python3 tools/trace_to_perfetto.py /tmp/lab-trace.jsonl /tmp/lab-perfetto.json
# (b) 15 s of OS scheduling while the load runs:
"$TRACEBOX" -o /tmp/lab-sched.pftrace -t 15s sched/sched_switch sched/sched_wakeup
```

Download both files (`scp`) and open them at https://ui.perfetto.dev.

**Look at.** In (a): find a probe slot's first `prefill` slice, then the
`PAUSED` slices appearing on high-buffer slots in the same instant, and the
`step_ms` counter dropping. In (b): cores 0-2's alternation between
llama-server threads and everything else; measure one long gap in llama-server
execution with the selection tool. Then answer: what single view here would
you show in an interview to explain why the newcomer got its first chunk
faster, and what does Perfetto add that the matplotlib timeline cannot?
