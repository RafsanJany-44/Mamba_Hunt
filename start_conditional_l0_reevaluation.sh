#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs/conditional_l0_reevaluation
stamp=$(date +%Y%m%d_%H%M%S)
log="logs/conditional_l0_reevaluation/supervisor_${stamp}.log"
nohup python -u reevaluate_conditional_l0_all_protocols.py --orchestrate >"$log" 2>&1 < /dev/null &
pid=$!
printf 'Supervisor PID: %s\nSupervisor log: %s\n' "$pid" "$log"
printf 'Watch: tail -f %s\n' "$log"
