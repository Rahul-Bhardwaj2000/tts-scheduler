#!/usr/bin/env bash
# Start the pinned llama.cpp server with Soprano-1.1-80M on 127.0.0.1.
# Server runs on cores 0-2; core 3 is left for the load generator (same
# discipline as ~/inference-bench). Every knob is an env var.
#
#   NP=8 scripts/serve.sh                 # 8 parallel slots
#   MMPROJ=1 scripts/serve.sh             # also load the vocoder (for /tts)
#   EXTRA="--verbose" scripts/serve.sh
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=${BIN:-third_party/llama.cpp/build/bin/llama-server}
MODEL=${MODEL:-models/Soprano-1.1-80M-Q8_0.gguf}
PORT=${PORT:-8090}   # 8080 is taken by the VM's personal-assistant service
NP=${NP:-8}                       # parallel slots = max concurrent streams
CTX_PER_SLOT=${CTX_PER_SLOT:-1024}  # the model's trained max_position_embeddings
THREADS=${THREADS:-3}
CORES=${CORES:-0-2}

ARGS=(
  -m "$MODEL"
  --host 127.0.0.1 --port "$PORT"
  -t "$THREADS"
  -np "$NP"
  -c $((NP * CTX_PER_SLOT))
  --metrics
)
if [ "${MMPROJ:-0}" = "1" ]; then
  ARGS+=(--mmproj models/mmproj-Soprano-1.1-80M-F16.gguf)
fi

set -x
exec taskset -c "$CORES" "$BIN" "${ARGS[@]}" ${EXTRA:-}
