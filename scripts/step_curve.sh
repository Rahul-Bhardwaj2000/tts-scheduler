#!/usr/bin/env bash
# Step-time-vs-stream-count curve via llama-batched-bench, repeated REPS times.
# Writes raw output to results/step-curve-rep<i>.txt plus loadavg lines.
#   scripts/step_curve.sh [tag]
set -euo pipefail
cd "$(dirname "$0")/.."
TAG=${1:-step-curve}
REPS=${REPS:-5}
NPL=${NPL:-1,2,4,8,16,24,32,48,64}
NPP=${NPP:-160}   # realistic Soprano text prompt: ~100 words ≈ 160 tokens
NTG=${NTG:-128}
BIN=third_party/llama.cpp/build/bin/llama-batched-bench
MODEL=models/Soprano-1.1-80M-Q8_0.gguf

mkdir -p results
for i in $(seq 1 "$REPS"); do
  out="results/$TAG-rep$i.txt"
  { echo "# date: $(date -u +%FT%TZ)  loadavg_before: $(cut -d' ' -f1-3 /proc/loadavg)";
    taskset -c 0-2 "$BIN" -m "$MODEL" -c 65536 -t 3 \
      -npp "$NPP" -ntg "$NTG" -npl "$NPL" 2>&1;
    echo "# loadavg_after: $(cut -d' ' -f1-3 /proc/loadavg)"; } > "$out"
  echo "rep $i done"
done
python3 scripts/step_curve_report.py results/"$TAG"-rep*.txt
