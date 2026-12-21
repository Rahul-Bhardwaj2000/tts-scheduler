"""Load generator that models TTS listeners against a llama-server /completion
endpoint serving Soprano-1.1-80M.

Model of a listener (constants verified against soprano/tts.py, see README):
  - every generated token is 2048 samples at 32 kHz = 64 ms of audio
  - the vocoder has a receptive field of 4 tokens: the chunk for token i is
    decodable only once token i+4 has been generated (so the FIRST decodable
    chunk needs 5 tokens), and costs a measured, fixed decode time
  - the serving experiment streams tokens only; vocoder cost is added
    analytically from a separate measurement (--first-chunk-ms, --chunk-ms).
    Results are labelled accordingly.

Scenario (--mode steady):
  N background streams speak long texts in a closed loop (restart on finish).
  After a warmup, K probe streams arrive one at a time; each probe's
  time-to-first-audio (TTFA) is the primary metric. Background streams are
  checked for underruns over the whole run: a run where any background stream
  underruns is flagged, because the scheduling policy's promise is "no audible
  cost to paused streams".

Scenario (--mode burst):
  Same steady background, then B probes arrive at once. Measures TTFA of each
  and underruns everywhere, for the admission-control experiment.

Metrics per stream:
  ttfa_ms        t(5th token) - t(request sent) + first-chunk decode cost
  stall_ms/count playback stalls after playback started (underruns)
  min_buffer_ms  minimum buffered audio while the stream was live
  itl            inter-token gaps (shows scheduler behaviour directly)
"""

import argparse
import asyncio
import json
import os
import random
import time
from pathlib import Path

import httpx

SAMPLES_PER_TOKEN = 2048
SAMPLE_RATE = 32000
TOKEN_S = SAMPLES_PER_TOKEN / SAMPLE_RATE  # 0.064 s of audio per token
RECEPTIVE_FIELD = 4  # vocoder needs token i+4 before token i's audio exists

# Soprano prompt format and sampling, from soprano/tts.py (verified).
PROMPT_FMT = "[STOP][TEXT]{text}[START]"
SAMPLING = {"temperature": 0.0, "top_p": 0.95, "repeat_penalty": 1.2}

# Filler sentences. Soprano wants normalized plain text. Background texts are
# long so one request = tens of seconds of audio; the probe is one short line.
BG_SENTENCES = [
    "The quick brown fox jumps over the lazy dog while the morning sun rises over the quiet valley.",
    "Yesterday the committee reviewed the annual budget and decided to postpone the final vote until next week.",
    "A gentle rain fell on the rooftops of the old town as the church bells rang out across the square.",
    "The engineers spent the whole afternoon measuring the latency of every request under heavy load.",
    "She walked along the river bank watching the small boats drift slowly toward the distant harbour.",
    "The library stayed open late that evening and the students filled every desk on the second floor.",
]
PROBE_TEXT = "Hello there, this is a brand new caller joining the busy system right now."


def bg_text(rng: random.Random, sentences: int) -> str:
    return " ".join(rng.choice(BG_SENTENCES) for _ in range(sentences))


class StreamResult:
    def __init__(self, kind: str, stream_id: str):
        self.kind = kind
        self.id = stream_id
        self.t_sent = None
        self.token_times = []  # monotonic arrival time of each generated token
        self.t_done = None
        self.error = None
        self.n_prompt = None
        self.timings = None
        self.stop_type = None


async def run_stream(client: httpx.AsyncClient, url: str, text: str,
                     n_predict: int, res: StreamResult) -> StreamResult:
    body = {
        "prompt": PROMPT_FMT.format(text=text),
        "stream": True,
        "n_predict": n_predict,
        "cache_prompt": False,
        "return_tokens": True,
        **SAMPLING,
    }
    res.t_sent = time.monotonic()
    try:
        async with client.stream("POST", url, json=body) as resp:
            if resp.status_code != 200:
                res.error = f"HTTP {resp.status_code}: {(await resp.aread())[:200]!r}"
                return res
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                now = time.monotonic()
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                msg = json.loads(data)
                ntok = len(msg.get("tokens") or ()) or (1 if msg.get("content") else 0)
                res.token_times.extend([now] * ntok)
                if msg.get("stop"):
                    res.timings = msg.get("timings")
                    res.stop_type = msg.get("stop_type")
                    if msg.get("tokens_evaluated") is not None:
                        res.n_prompt = msg["tokens_evaluated"]
                    break
    except asyncio.CancelledError:
        # run ended while this background utterance was mid-stream; its token
        # timeline up to now is still valid for underrun accounting
        res.error = "cancelled"
        res.t_done = time.monotonic()
        return res
    except Exception as e:  # noqa: BLE001 - a failed stream is a data point
        res.error = f"{type(e).__name__}: {e}"
        return res
    res.t_done = time.monotonic()
    return res


def playback_sim(playable: list[float], start: float) -> tuple[int, float, float]:
    """Play chunks from `start`; returns (stall_count, stall_s, min_buffer_s)."""
    cur = max(start, playable[0])
    stalls = []
    min_buffer = float("inf")
    for i in range(len(playable)):
        if playable[i] > cur:
            stalls.append(playable[i] - cur)
            cur = playable[i]
        ready = sum(1 for p in playable[i:] if p <= cur)
        min_buffer = min(min_buffer, ready * TOKEN_S)
        cur += TOKEN_S
    return len(stalls), sum(stalls), min_buffer


def simulate_listener(res: StreamResult, first_chunk_ms: float, chunk_ms: float,
                      prebuffer_ms: float = 250.0) -> dict:
    """Replay the token arrival timeline against a playback clock.

    Two accountings from the same timeline:
      raw        playback starts the instant the first chunk is decodable
      prebuffer  playback starts once `prebuffer_ms` of audio is ready (or the
                 stream ended) - a real player's jitter buffer
    """
    tt = res.token_times
    n = len(tt)
    cancelled = res.error == "cancelled"
    out = {"kind": res.kind, "id": res.id, "tokens": n,
           "error": None if cancelled else res.error, "cancelled": cancelled,
           "audio_s": round(n * TOKEN_S, 2), "stop_type": res.stop_type,
           "n_prompt": res.n_prompt}
    if (res.error and not cancelled) or n <= RECEPTIVE_FIELD:
        out["ttfa_ms"] = None
        return out
    # playable[i]: when the 64 ms of audio for token i can start playing
    playable = []
    for i in range(n):
        j = i + RECEPTIVE_FIELD
        cost = (first_chunk_ms if i == 0 else chunk_ms) / 1e3
        if j < n:
            playable.append(tt[j] + cost)
        else:
            # tail flush: decoded in one final call after the stream ends
            playable.append((res.t_done or tt[-1]) + chunk_ms / 1e3)
    out["ttfa_ms"] = (playable[0] - res.t_sent) * 1e3

    sc, ss, mb = playback_sim(playable, playable[0])
    out["stall_count"] = sc
    out["stall_ms"] = ss * 1e3
    out["min_buffer_ms"] = mb * 1e3 if mb != float("inf") else None

    # jitter-buffered player: wait for prebuffer_ms of audio before starting
    k = min(len(playable) - 1, max(0, int(prebuffer_ms / 1e3 / TOKEN_S) - 1))
    sc_pb, ss_pb, _ = playback_sim(playable, playable[k])
    out["stall_count_pb"] = sc_pb
    out["stall_ms_pb"] = ss_pb * 1e3
    itl = [(b - a) * 1e3 for a, b in zip(tt, tt[1:])]
    out["itl_p50_ms"] = pct(itl, 50)
    out["itl_max_ms"] = max(itl) if itl else None
    out["gen_tok_per_s"] = (n - 1) / (tt[-1] - tt[0]) if n > 1 else None
    out["t_sent_rel"] = res.t_sent  # rebased later
    return out


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


async def scenario(args) -> dict:
    rng = random.Random(args.seed)
    url = args.base_url.rstrip("/") + "/completion"
    results: list[StreamResult] = []
    stop_flag = asyncio.Event()

    async with httpx.AsyncClient(timeout=httpx.Timeout(args.timeout)) as client:
        # one short warmup request so the first measured stream never pays
        # one-time server init costs
        w = StreamResult("warmup", "warmup")
        await run_stream(client, url, PROBE_TEXT, 64, w)
        if w.error:
            raise SystemExit(f"warmup failed: {w.error}")

        async def background(slot: int):
            i = 0
            while not stop_flag.is_set():
                res = StreamResult("background", f"bg{slot}.{i}")
                results.append(res)
                await run_stream(client, url, bg_text(rng, args.bg_sentences),
                                 args.bg_max_tokens, res)
                if res.error and res.error != "cancelled" and not stop_flag.is_set():
                    raise SystemExit(f"background stream failed: {res.error}")
                i += 1

        bg_tasks = []
        for s in range(args.background):
            bg_tasks.append(asyncio.create_task(background(s)))
            await asyncio.sleep(args.bg_stagger_s)  # avoid one giant prefill burst

        await asyncio.sleep(args.warmup_s)

        t_probe_phase = time.monotonic()
        if args.mode == "steady":
            for k in range(args.probes):
                res = StreamResult("probe", f"probe{k}")
                results.append(res)
                await run_stream(client, url, PROBE_TEXT, args.probe_max_tokens, res)
                await asyncio.sleep(args.probe_gap_s + rng.uniform(0, args.probe_jitter_s))
        else:  # burst
            for k in range(args.probes):
                probes = []
                for b in range(args.burst):
                    res = StreamResult("probe", f"probe{k}.{b}")
                    results.append(res)
                    probes.append(asyncio.create_task(
                        run_stream(client, url, PROBE_TEXT, args.probe_max_tokens, res)))
                await asyncio.gather(*probes)
                await asyncio.sleep(args.probe_gap_s + rng.uniform(0, args.probe_jitter_s))

        stop_flag.set()
        # abort in-flight background utterances: their timelines so far stay
        # valid, and the server frees the slots on disconnect
        for t in bg_tasks:
            t.cancel()
        await asyncio.gather(*bg_tasks, return_exceptions=True)
        t_end = time.monotonic()

    sims = [simulate_listener(r, args.first_chunk_ms, args.chunk_ms, args.prebuffer_ms)
            for r in results]
    for s in sims:  # rebase stream start times to the probe phase start
        if "t_sent_rel" in s:
            s["t_sent_rel"] = round(s["t_sent_rel"] - t_probe_phase, 3)

    probes = [s for s in sims if s["kind"] == "probe" and s["ttfa_ms"] is not None]
    bgs = [s for s in sims if s["kind"] == "background" and s.get("tokens", 0) > RECEPTIVE_FIELD]
    # Only count background stalls as underruns; a probe stalling mid-utterance
    # is also a failure but reported separately.
    summary = {
        "probes_ok": len(probes),
        "probes_err": sum(1 for s in sims if s["kind"] == "probe" and s["ttfa_ms"] is None),
        "ttfa_ms": {p: pct([s["ttfa_ms"] for s in probes], q) for p, q in
                    (("p50", 50), ("p90", 90), ("p95", 95))},
        "probe_stalls": sum(s.get("stall_count", 0) for s in probes),
        "probe_stalls_pb": sum(s.get("stall_count_pb", 0) for s in probes),
        "bg_streams": len(bgs),
        "bg_underrun_count": sum(s.get("stall_count", 0) for s in bgs),
        "bg_underrun_ms": sum(s.get("stall_ms", 0) for s in bgs),
        "bg_underrun_count_pb": sum(s.get("stall_count_pb", 0) for s in bgs),
        "bg_underrun_ms_pb": sum(s.get("stall_ms_pb", 0) for s in bgs),
        "bg_min_buffer_ms": min((s["min_buffer_ms"] for s in bgs
                                 if s.get("min_buffer_ms") is not None), default=None),
        "bg_gen_tok_per_s_p50": pct([s["gen_tok_per_s"] for s in bgs
                                     if s.get("gen_tok_per_s")], 50),
        "wall_s": round(t_end - t_probe_phase, 1),
    }
    return {"summary": summary, "streams": sims}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default="http://127.0.0.1:8090")
    p.add_argument("--name", required=True)
    p.add_argument("--mode", choices=["steady", "burst"], default="steady")
    p.add_argument("--background", type=int, default=4, help="steady background streams")
    p.add_argument("--probes", type=int, default=10)
    p.add_argument("--burst", type=int, default=4, help="probes per burst (mode=burst)")
    p.add_argument("--probe-gap-s", type=float, default=2.0)
    p.add_argument("--probe-jitter-s", type=float, default=1.0)
    p.add_argument("--warmup-s", type=float, default=8.0)
    p.add_argument("--bg-stagger-s", type=float, default=0.75)
    p.add_argument("--bg-sentences", type=int, default=6)
    p.add_argument("--bg-max-tokens", type=int, default=900)
    p.add_argument("--probe-max-tokens", type=int, default=120)
    p.add_argument("--prebuffer-ms", type=float, default=250.0,
                   help="jitter buffer for the _pb underrun accounting")
    # measured vocoder costs; defaults are placeholders and must be overridden
    # by scripts once scripts/measure_decoder.sh has produced real numbers
    p.add_argument("--first-chunk-ms", type=float, required=True,
                   help="measured decode cost of the first (5-token) chunk")
    p.add_argument("--chunk-ms", type=float, required=True,
                   help="measured decode cost of one steady-state chunk")
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results")
    p.add_argument("--note", default="")
    args = p.parse_args()

    load_before = os.getloadavg()
    result = asyncio.run(scenario(args))
    result["config"] = {k: v for k, v in vars(args).items() if k != "out"}
    result["loadavg_before"] = load_before
    result["loadavg_after"] = os.getloadavg()

    s = result["summary"]
    print(f"\n{args.name}: mode={args.mode} background={args.background}")
    print(f"  probes {s['probes_ok']} ok / {s['probes_err']} err; "
          f"TTFA p50={s['ttfa_ms']['p50']:.0f}ms p95={s['ttfa_ms']['p95']:.0f}ms"
          if s["probes_ok"] else "  no successful probes")
    print(f"  probe stalls: {s['probe_stalls']} raw / {s['probe_stalls_pb']} with {args.prebuffer_ms:.0f}ms prebuffer")
    print(f"  background: {s['bg_streams']} utterances, underruns={s['bg_underrun_count']} "
          f"({s['bg_underrun_ms']:.0f}ms) raw, {s['bg_underrun_count_pb']} ({s['bg_underrun_ms_pb']:.0f}ms) prebuffered, "
          f"min buffer={s['bg_min_buffer_ms'] and round(s['bg_min_buffer_ms'])}ms, "
          f"gen p50={s['bg_gen_tok_per_s_p50'] and round(s['bg_gen_tok_per_s_p50'],1)} tok/s "
          f"(playback needs {1/TOKEN_S:.3f})")
    print(f"  loadavg before={load_before} after={result['loadavg_after']}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.name}.json"
    path.write_text(json.dumps(result, indent=1))
    print(f"  saved {path}")


if __name__ == "__main__":
    main()
