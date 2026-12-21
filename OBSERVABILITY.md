# Observability labs

Hands-on labs against this exact project on this exact VM (4 vCPU Zen 5 Azure
guest). Each lab states the question, the tool, the command to run here, and
what to look at. What the lab *should reveal* is deliberately not written
here: work through the output first, then compare with
`OBSERVABILITY-ANSWERS.md`. Every command below was run on this VM as written.

Setup common to all labs:

```bash
cd ~/tts-scheduler
# a dedicated lab server with step tracing on (cores 0-2, port 8090):
NP=40 LLAMA_BA_TRACE=/tmp/lab-trace.jsonl scripts/serve.sh > /tmp/lab-serve.log 2>&1 &
# wait for {"status":"ok"}:
sleep 8; curl -s http://127.0.0.1:8090/health
# background load to observe (16 streams, ~3-4 min; client pinned to core 3):
taskset -c 3 .venv/bin/python bench/ttsload.py --name lab --background 16 \
  --probes 60 --warmup-s 5 --probe-gap-s 3 \
  --first-chunk-ms 8.3 --chunk-ms 14.2 --out /tmp/lab-results &
```

Stop both afterwards by PID (`kill <pid>`); never kill processes you did not
start on this shared VM.

---

## Lab 1 — engine-level step tracing (instrumentation you add yourself)

**Question.** What does the engine do, step by step? Who is in each decode
batch, how long is a step, and what exactly happens the moment a new stream
arrives?

**Tool.** The `LLAMA_BA_TRACE` JSONL tracer this project patches into
`update_slots()` (see `patches/`): one line per server step with the step
duration, which slots got a generation token, which were prefilling (and how
many prompt tokens), which were paused or deferred, and each stream's
estimated playback buffer.

**Run.**

```bash
# with the lab load running (above), watch steps live:
tail -f /tmp/lab-trace.jsonl | head -20
# after a minute, plot a 30 s window as a timeline:
.venv/bin/python tools/plot_trace.py /tmp/lab-trace.jsonl /tmp/lab-timeline.png 10 40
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

**Look at.** The deltas of `llamacpp:tokens_predicted_total` and
`llamacpp:n_decode_total` over the 10 s: they give tokens/s, steps/s, and
tokens per step. Also `prompt_seconds_total` vs
`tokens_predicted_seconds_total`. Then answer: could you have computed the
step-time-vs-batch-size curve from this endpoint alone?

## Lab 3 — perf stat: what hardware counting is possible here

**Question.** Is a decode step bound by compute, memory, or stalls according
to hardware counters — and can this Azure guest even measure that?

**Tool.** `perf stat`. Note: `kernel.perf_event_paranoid` was lowered 4 → 1
on this VM for these labs (recorded in the README).

**Run.**

```bash
# what event sources does this VM expose at all?
ls /sys/bus/event_source/devices/
# the standard hardware set, against the busy server:
perf stat -e cycles,instructions,cache-misses,branch-misses \
  -p "$(pgrep -f 'llama-server.*8090')" -- sleep 10
# the software set:
perf stat -e task-clock,context-switches,cpu-migrations,page-faults \
  -p "$(pgrep -f 'llama-server.*8090')" -- sleep 10
```

**Look at.** Which counters print numbers and which print `<not supported>`;
what is in `/sys/bus/event_source/devices/` compared to a bare-metal box
(`cpu`, `uncore_*`, ...). From the software set: CPUs utilized and
context-switches per second. Then answer: why would a cloud guest lack the
hardware PMU, and what can you still learn from `task-clock` and
`context-switches` here?

## Lab 4 — perf record + flame graph: where do the cycles go?

**Question.** Within one decode step, how much time is matmul kernels, how
much is attention, and how much is sampling, HTTP and everything else — does
that explain the gap between the engine-only step curve (4.5 + 0.86n ms) and
the served curve (7.1 + 2.1n ms)?

**Tool.** `perf record` in sampling mode. With no cycles counter (lab 3), the
sampler must be driven by a software clock: `-e task-clock`.

**Run.**

```bash
perf record -e task-clock -F 199 -g --call-graph dwarf \
  -p "$(pgrep -f 'llama-server.*8090')" -o /tmp/lab.perf.data -- sleep 15
perf report -i /tmp/lab.perf.data --stdio --percent-limit 2 | head -40
# flame graph (FlameGraph scripts are cloned under third_party/):
perf script -i /tmp/lab.perf.data | third_party/FlameGraph/stackcollapse-perf.pl \
  | third_party/FlameGraph/flamegraph.pl > /tmp/lab-flame.svg
```

**Look at.** The widest towers: `ggml_compute_forward_mul_mat` and the
`tinyBLAS_Q0_AVX<block_q8_0,...>::gemm4xN` kernels under it; attention ops;
`common_sampler_sample`; anything HTTP/JSON. Compare total in-kernel math
against everything else. Then answer: what fraction of a step is NOT model
math, and which curve (engine vs served) does that fraction belong to?

## Lab 5 — Python sampling profiler (the Python here is the client)

**Question.** The engine has no Python in its loop (llama.cpp is C++); the
Python in this project is the load generator on core 3. Is the *client* ever
the bottleneck — which would corrupt every latency number this project
reports?

**Tool.** `py-spy` (installed in `.venv`) plus `pidstat`. Note: attaching
py-spy to a *running* process needs ptrace privileges this project does not
use sudo for; profiling a process py-spy *starts itself* needs none.

**Run.**

```bash
# client CPU share while the 16-stream lab load runs:
pidstat -p "$(pgrep -f 'bench/ttsload.py')" 5 2
# a profiled short run (py-spy as the parent, both on core 3):
taskset -c 3 .venv/bin/py-spy record -o /tmp/lab-pyspy.svg -f flamegraph -- \
  .venv/bin/python bench/ttsload.py --name pyspy-lab --background 4 --probes 2 \
  --warmup-s 2 --probe-gap-s 1 --first-chunk-ms 8.3 --chunk-ms 14.2 --out /tmp/lab-results
```

**Look at.** `pidstat`: the client's %CPU against the one core it owns, at 16
streams. In the py-spy flame graph: time in SSE line parsing/JSON vs idle
epoll waiting. Then answer: extrapolating that %CPU, at how many streams
would the client saturate core 3, and what would that do to measured TTFA
and underrun counts? (This is lab 0 of running any benchmark: prove the
harness is not the bottleneck.)

## Lab 6 — off-CPU analysis: who steals time from the inference threads?

**Question.** A step that *computes* for 25 ms can still *take* 40 ms if the
threads sit in the run queue. How long do llama-server threads wait for a
CPU, and does anything else run on the pinned cores of this shared VM?

**Tool.** `bpftrace` on scheduler tracepoints (works without a PMU).

**Run.**

```bash
# run-queue latency histogram + preemption count over 10 s of load:
sudo bpftrace tools/runqlat.bt
# who gets scheduled onto the server's cores 0-2? (10 s sample)
sudo bpftrace -e 'tracepoint:sched:sched_switch /cpu <= 2 && args->next_pid != 0/
  { @oncpu[args->next_comm] = count(); } interval:s:10 { exit(); }'
```

**Look at.** The shape of `@runq_us`: where the bulk lands, the second mode,
and the tail (wakeups that waited >1 ms); `@preempted`. In the second map:
every comm that is not `llama-server` is competing for the pinned cores.
Then answer: do the run-queue tail and the preemption count explain the
step-duration spikes in lab 1's bottom panel that have *no* prefill bar
above them?

## Lab 7 — memory bandwidth: is a decode step memory-bound?

**Question.** A decode step must read every weight byte once, whatever the
batch size. At batch 1, is step time just weights ÷ bandwidth? At batch 32?

**Tool.** Arithmetic from the step curve, checked against the bandwidth
ceiling of these cores measured by `tools/membench/readbw` (AVX-512 read-only
benchmark, copied from the sibling inference-bench project). No uncore
counters exist here (lab 3), so bandwidth must be benchmarked, not counted.

**Run.**

```bash
# bandwidth ceiling of the 3 server cores (run it once while the VM is quiet
# and once during the lab load; both numbers mean something):
OMP_NUM_THREADS=3 OMP_PLACES="{0},{1},{2}" OMP_PROC_BIND=true \
  taskset -c 0-2 tools/membench/readbw $((1<<30)) 10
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
implied number collapses as batch grows. Then answer: at which batch size
does the step stop being memory-bound, what takes over, and why does that
make batching — and therefore pausing's inverse — work at all? For reference,
`tools/membench/results_raw.txt` holds this machine's idle numbers from an
earlier project (≈45 GB/s one core, ≈55 GB/s two cores).

## Lab 8 — Perfetto: the step trace as an interactive timeline

**Question.** Lab 1's matplotlib timeline is static. Can the same step trace
be explored interactively — zoom into one probe arrival, measure one pause
window with a cursor — and what does the OS scheduler view add on top?

**Tool.** Perfetto's UI with two inputs: (a) this project's step trace
converted to Chrome trace-event JSON, (b) a scheduling trace. Note: the
Perfetto `tracebox` binary present on this machine needs root ftrace access,
which this project's sudo rules do not cover — recording without root
produced an empty 1.3 kB trace (tried). `perf sched` (sudo-allowed here)
gives the scheduler view instead.

**Run.**

```bash
# (a) convert a step trace; download and open at https://ui.perfetto.dev
python3 tools/trace_to_perfetto.py /tmp/lab-trace.jsonl /tmp/lab-perfetto.json
# (b) the OS schedule during load, via perf sched:
sudo perf sched record -o /tmp/lab-sched.perf.data -- sleep 10
sudo perf sched latency -i /tmp/lab-sched.perf.data | head -25
```

**Look at.** In the Perfetto UI on (a): one track per slot; find a probe
slot's `prefill(...)` slice, the `PAUSED` slices appearing on high-buffer
slots at the same wall time, and the `step_ms` counter dropping; measure the
pause window with the selection cursor. In (b): per-task average and max
scheduling delay during load. Then answer: which single view here would you
show in an interview to explain why the newcomer got its first chunk faster,
and what did Perfetto add that lab 1's PNG could not?
