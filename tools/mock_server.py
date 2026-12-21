"""Mock llama-server /completion endpoint for testing bench/ttsload.py without
a model. Simulates a continuous-batching engine with a step-time curve:

    step_ms = BASE + PER_STREAM * active_streams

Every step, each active stream gets one token (like llama-server decode with
one slot per stream). "Generation" length is derived from the prompt length so
longer texts speak longer, mimicking greedy TTS.

    python3 tools/mock_server.py [port] [base_ms] [per_stream_ms] [prefill_ms]

A global stepper task ticks the simulated engine; streams register as slots.
"""

import asyncio
import json
import sys

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
BASE_MS = float(sys.argv[2]) if len(sys.argv) > 2 else 8.0
PER_STREAM_MS = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0
PREFILL_MS = float(sys.argv[4]) if len(sys.argv) > 4 else 60.0

slots: list["Slot"] = []


class Slot:
    def __init__(self, n_tokens: int):
        self.remaining = n_tokens
        self.queue: asyncio.Queue = asyncio.Queue()
        self.prefill_left = PREFILL_MS  # ms of prefill work before first token


async def stepper():
    while True:
        active = [s for s in slots if s.remaining > 0 or s.prefill_left > 0]
        step_s = (BASE_MS + PER_STREAM_MS * len(active)) / 1e3 if active else 0.004
        await asyncio.sleep(step_s)
        for s in list(active):
            if s.prefill_left > 0:
                s.prefill_left -= step_s * 1e3  # prefill amortized over steps
                continue
            s.remaining -= 1
            s.queue.put_nowait("tok")
            if s.remaining == 0:
                s.queue.put_nowait(None)
                slots.remove(s)


async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
    try:
        while True:
            head = await reader.readuntil(b"\r\n\r\n")
            request_line, *header_lines = head.decode().split("\r\n")
            headers = {k.lower(): v.strip() for k, v in
                       (h.split(":", 1) for h in header_lines if ":" in h)}
            body = await reader.readexactly(int(headers.get("content-length", 0)))
            if request_line.startswith("GET"):
                payload = b'{"status":"ok"}'
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                             b"Content-Length: %d\r\n\r\n" % len(payload) + payload)
                await writer.drain()
                continue

            req = json.loads(body)
            # ~2.2 generated audio tokens per prompt word, mimicking speech length
            n_words = len(req.get("prompt", "").split())
            n = min(int(n_words * 2.2) + 20, req.get("n_predict", 10**9))
            slot = Slot(n)
            slots.append(slot)

            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                         b"Transfer-Encoding: chunked\r\n\r\n")

            async def send(obj):
                data = b"data: " + json.dumps(obj).encode() + b"\n\n"
                writer.write(b"%x\r\n" % len(data) + data + b"\r\n")
                await writer.drain()

            sent = 0
            while True:
                tok = await slot.queue.get()
                if tok is None:
                    break
                sent += 1
                last = sent == n
                msg = {"index": 0, "content": "<tok>", "tokens": [1234], "stop": last}
                if last:
                    msg["tokens_evaluated"] = n_words
                    msg["stop_type"] = "eos"
                    msg["timings"] = {}
                await send(msg)
            writer.write(b"0\r\n\r\n")
            await writer.drain()
    except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError):
        pass
    finally:
        writer.close()


async def main():
    asyncio.get_event_loop()
    srv = await asyncio.start_server(handle, "127.0.0.1", PORT)
    asyncio.create_task(stepper())
    print(f"mock llama-server on 127.0.0.1:{PORT} step={BASE_MS}+{PER_STREAM_MS}*n ms "
          f"prefill={PREFILL_MS}ms", flush=True)
    async with srv:
        await srv.serve_forever()


asyncio.run(main())
