#!/usr/bin/env bash
# Full results matrix (milestone 5).
#   steady: config x load x REPS, 10 probes per run  -> probe TTFA
#   burst:  at BG_BURST background, BURST probes at once -> underruns + TTFA
# Configs: stock | pause | pause_admit (see README for watermarks).
# Server is restarted per (config, load); traces in results/traces/.
set -euo pipefail
cd "$(dirname "$0")/.."

REPS=${REPS:-5}
LOADS=${LOADS:-"8 16 24 32"}
BG_BURST=${BG_BURST:-16}
BURST=${BURST:-6}
FIRST_CHUNK_MS=8.3   # from results/decoder-cost.json
CHUNK_MS=14.2
OUT=results/matrix
mkdir -p "$OUT" results/traces

PY=.venv/bin/python
SERVE_PID=""

start_server() { # $1 = config name
  local cfg=$1 trace=$2
  local env_vars=()
  case "$cfg" in
    stock)       env_vars=() ;;
    pause)       env_vars=(LLAMA_BA_ENABLE=1 LLAMA_BA_HIGH_MS=3000 LLAMA_BA_LOW_MS=1500) ;;
    pause_admit) env_vars=(LLAMA_BA_ENABLE=1 LLAMA_BA_HIGH_MS=3000 LLAMA_BA_LOW_MS=1500
                           LLAMA_BA_ADMIT_NEWCOMERS=1 LLAMA_BA_ADMIT_MIN_MS=300) ;;
    *) echo "unknown config $cfg"; exit 1 ;;
  esac
  env "${env_vars[@]}" LLAMA_BA_TRACE="$trace" NP=40 scripts/serve.sh \
      > "results/traces/serve-$(basename "$trace" .jsonl).log" 2>&1 &
  SERVE_PID=$!
  for _ in $(seq 1 40); do
    sleep 2
    curl -sf http://127.0.0.1:8090/health > /dev/null && return 0
  done
  echo "server failed to start for $cfg"; exit 1
}

stop_server() {
  if [ -n "$SERVE_PID" ]; then kill "$SERVE_PID" 2>/dev/null || true; wait "$SERVE_PID" 2>/dev/null || true; SERVE_PID=""; sleep 1; fi
}
trap stop_server EXIT

run() { # name, extra args...
  local name=$1; shift
  taskset -c 3 $PY bench/ttsload.py --name "$name" --out "$OUT" \
    --first-chunk-ms $FIRST_CHUNK_MS --chunk-ms $CHUNK_MS "$@" 2>&1 | grep -E "probes|TTFA|background:|saved" || true
}

for cfg in stock pause pause_admit; do
  for bg in $LOADS; do
    echo "=== steady $cfg bg=$bg ==="
    stop_server
    start_server "$cfg" "results/traces/$cfg-bg$bg.jsonl"
    for r in $(seq 1 "$REPS"); do
      run "$cfg-bg$bg-r$r" --background "$bg" --probes 10 --warmup-s 10 \
          --probe-gap-s 1.5 --probe-jitter-s 1.0 --seed "$r"
    done
  done
done

for cfg in stock pause pause_admit; do
  echo "=== burst $cfg bg=$BG_BURST ==="
  stop_server
  start_server "$cfg" "results/traces/burst-$cfg.jsonl"
  for r in $(seq 1 "$REPS"); do
    run "burst-$cfg-r$r" --mode burst --background "$BG_BURST" --burst "$BURST" \
        --probes 4 --warmup-s 10 --probe-gap-s 4 --probe-jitter-s 1.0 --seed "$((100 + r))"
  done
done
stop_server
echo "matrix done"
