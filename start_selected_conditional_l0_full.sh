#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs/conditional_l0_selected_full
stamp=$(date +%Y%m%d_%H%M%S)
log="logs/conditional_l0_selected_full/supervisor_${stamp}.log"
nohup python -u evaluate_selected_conditional_l0_full.py --orchestrate >"$log" 2>&1 < /dev/null &
pid=$!
printf 'Supervisor PID: %s\nSupervisor log: %s\n' "$pid" "$log"
printf 'Watch: tail -f %s\n' "$log"
