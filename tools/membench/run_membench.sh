#!/bin/bash
# Runs STREAM and readbw under 5 pinned thread layouts, REPS rounds (configs interleaved per round).
cd "$(dirname "$0")"
REPS=${REPS:-3}
names=(1t_cpu0 2t_cores_0_2 2t_smt_0_1 3t_0_1_2 4t_0_3)
places=("{0}" "{0},{2}" "{0},{1}" "{0},{1},{2}" "{0},{1},{2},{3}")
cpus=("0" "0,2" "0,1" "0,1,2" "0-3")
nts=(1 2 2 3 4)
echo "=== start $(date -u +%FT%TZ) ==="; uptime
for r in $(seq 1 $REPS); do
  for i in 0 1 2 3 4; do
    export OMP_NUM_THREADS=${nts[$i]} OMP_PLACES="${places[$i]}" OMP_PROC_BIND=true
    echo; echo "##### round=$r config=${names[$i]} threads=${nts[$i]} places=${places[$i]} taskset=${cpus[$i]} load=$(cut -d' ' -f1 /proc/loadavg)"
    echo "--- READ"
    taskset -c ${cpus[$i]} ./readbw 1073741824 20
    echo "--- STREAM"
    OMP_DISPLAY_AFFINITY=TRUE OMP_AFFINITY_FORMAT="stream thread %n of %N bound to cpu(s) %A" \
      taskset -c ${cpus[$i]} ./stream 2>&1 | grep -E "bound to|Array size|Memory per array|Total memory|Threads counted|Copy:|Scale:|Add:|Triad:|Function|Solution|Failed|error"
  done
done
echo; echo "=== end $(date -u +%FT%TZ) ==="; uptime
