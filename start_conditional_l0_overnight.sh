#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs/conditional_l0_overnight
exec 9>logs/conditional_l0_overnight/launcher.lock
flock -n 9 || { echo 'Launcher is already running.'; exit 1; }
python -u conditional_l0_preflight.py 2>&1 | tee logs/conditional_l0_overnight/preflight.log
# Children close the launcher lock; each queue holds its own lock across restarts.
nohup bash -c 'exec 8>logs/conditional_l0_overnight/PURE.lock; flock -n 8 || exit 1; export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4; exec python -u conditional_l0_overnight.py PURE' >logs/conditional_l0_overnight/PURE.log 2>&1 < /dev/null 9>&- &
pure_pid=$!
nohup bash -c 'exec 8>logs/conditional_l0_overnight/UBFC.lock; flock -n 8 || exit 1; export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4; exec python -u conditional_l0_overnight.py UBFC' >logs/conditional_l0_overnight/UBFC.log 2>&1 < /dev/null 9>&- &
ubfc_pid=$!
printf 'PURE queue PID: %s\nUBFC queue PID: %s\n' "$pure_pid" "$ubfc_pid" | tee logs/conditional_l0_overnight/pids.txt
