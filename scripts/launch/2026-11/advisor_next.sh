#!/bin/bash
# The advisor for the new site (18xx.revys, rl18xx-next) as the systemd user service rl18xx-advisor-next,
# port 5012: the site's analysis of finished games (/api/analysis*, rl18xx/agent/advisor/analysis.py),
# its "think longer" and eval graph. Same models as the 5002 service (advisor_service.sh):
# - verdicts and think longer: gen4 searched with lr1's value v4; in the private auction gen4 + its critic;
# - the eval graph and win estimates: value_v2 (the best measured on human games);
# - 1867 and 1822 (titled_analysis.py, docs/advisor_analysis.md "1867 and 1822"): the bots' policies (1867 u2000,
#   1822 u300) with their runs' critics' win heads (1867 u2000, 1822 u480) for the graph, the screen and the
#   200-readout verifying searches (the 1867 bots' settings: c_puct 0.05, FPU 0.2, dedupe, 8 leaves, priors at T 0.5);
#   TITLES=none leaves them out (1830 only, as before 2026-11-30);
# - the site's server authenticates with X-Advisor-Token (the token file below; the site's .env
#   RL18XX_ADVISOR_TOKEN holds the same token), on every /api route (--require-token): this instance
#   serves the site's server only, no browser extension, and no --web-site-port: pages never ask it.
# Finished analyses are kept in ~/.cache/rl18xx-advisor/analysis (a restart keeps them).
#   scripts/launch/2026-11/advisor_next.sh           # (re)start it as a transient unit (a reboot forgets it)
#   scripts/launch/2026-11/advisor_next.sh --persist # install ~/.config/systemd/user/$UNIT.service, enabled
#                                                    # (WantedBy=default.target, linger on: back after a reboot)
#   journalctl --user -u rl18xx-advisor-next
#   UNIT=rl18xx-advisor-dev PORT=5022 CACHE_DIR=~/.cache/rl18xx-advisor/analysis-dev scripts/launch/2026-11/advisor_next.sh
#                                                    # the dev site's instance (:9301 asks :5022), a transient unit
# Runs this checkout's code. No Rust changes on this branch, so without a .venv here it borrows the
# engine build of the autoplay worktree's venv (PYTHON=... to choose another interpreter).
set -euo pipefail
cd "$(dirname "$0")/../../.."  # the repository root
UNIT=${UNIT:-rl18xx-advisor-next}
PORT=${PORT:-5012}
TOKEN_FILE=${TOKEN_FILE:-$HOME/.config/18xx/next_advisor_token}
CACHE_DIR=${CACHE_DIR:-$HOME/.cache/rl18xx-advisor/analysis}
CPUS=${CPUS:-24-31,56-63}
# Torch threads, waiting passively between parallel regions (2026-11-30): inside a systemd unit on the shared side
# cores, OpenMP's default spin-waiting threads starved each other -- a 200-readout 1822 search took 93 s at 4 threads
# against 12 s at 2 passive ones (5.7 s outside a unit), and the 1830 end-game fixture's analysis 194 s against 137 s.
THREADS=${THREADS:-2}
if [ -z "${PYTHON:-}" ]; then
  if [ -x "$PWD/.venv/bin/python" ]; then PYTHON=$PWD/.venv/bin/python
  else PYTHON=/home/revys/workspace/RL_18xx/.claude/worktrees/autoplay/.venv/bin/python; fi
fi
LR1=/home/revys/longrun/work/lr1
# the bots' model (the user, 2026-11-14: "switch everything to just the single bot, gen6 2400"): the same checkpoints
# as the bot driver on :5004 (longrun/experiments/gen6_20261110/swap_bots.sh)
GEN4=$LR1/model_checkpoints_pg/gen6_20261110/learner/2400.pth
CRITIC=$LR1/model_checkpoints_pg/gen6_20261110/critic/2400.pth
V4=$LR1/model_checkpoints_value/lr1/promoted/4.pth
SL10=$LR1/model_checkpoints/AlphaZeroTransformer/20261004_134558_804974562/10.pth
# value_v2 exists only in this worktree's checkout.
VALUE_V2=/home/revys/workspace/RL_18xx/.claude/worktrees/gpu-experiments-training-93d287/model_checkpoints_value/AlphaZeroTransformer/20261004_134558_804974562/26.pth
BOTS=/home/revys/longrun/work/bots
G1867=$BOTS/gpg1867_a4_20261122
G1822=$BOTS/gpg1822_a4_20261127
TITLE_ARGS=()
if [ "${TITLES:-1867,1822}" != none ]; then
  TITLE_ARGS=(--title-policy "1867=$G1867/learner/2000.pth"
    --title-search "1867=generic:$G1867/critic/2000.pth#win@200/0.05:mean=0.2,dedupe,par=8,ptemp=0.5"
    --title-policy "1822=$G1822/learner/300.pth"
    --title-search "1822=generic:$G1822/critic/480.pth#win@200/0.05:mean=0.2,dedupe,par=8,ptemp=0.5")
fi
[ -s "$TOKEN_FILE" ] || { echo "no token in $TOKEN_FILE" >&2; exit 1; }
# CPU pinning: taskset, not AllowedCPUs= (this machine's user manager delegates only the cpu, memory and
# pids controllers, so systemd silently ignores AllowedCPUs= in a user unit). taskset execs python, so the
# unit's main process is the advisor itself, on the side-work cores at nice 19 (the spec's rule).
CMD=(/usr/bin/taskset -c "$CPUS" "$PYTHON" main.py advisor --device cpu --cpu-threads "$THREADS" --host 0.0.0.0 --port "$PORT"
  --policy "$GEN4" --auction-policy "$SL10" --value "$VALUE_V2" --search-value "$CRITIC"
  --play-policy "$GEN4" --play-value "$CRITIC" --play-auction-policy "$GEN4" --play-auction-value "$CRITIC"
  --api-token-file "$TOKEN_FILE" --require-token --analysis-cache-dir "$CACHE_DIR" "${TITLE_ARGS[@]}")
if [ "${1:-}" = --persist ]; then
  # A unit file (not a transient unit, which lives in /run and is gone after a reboot): enabled for
  # default.target, which the user manager starts at boot (linger is on), and restarted if it fails.
  DIR=$HOME/.config/systemd/user
  mkdir -p "$DIR"
  systemctl --user stop "$UNIT" 2>/dev/null || true
  systemctl --user reset-failed "$UNIT" 2>/dev/null || true
  {
    echo "[Unit]"
    echo "Description=RL advisor for the new 18xx site (port $PORT; scripts/launch/2026-11/advisor_next.sh)"
    echo
    echo "[Service]"
    echo "WorkingDirectory=$PWD"
    echo "Environment=CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=$THREADS OMP_WAIT_POLICY=PASSIVE PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD"
    echo "Nice=19"
    echo "MemoryMax=12G"
    echo "ExecStart=${CMD[*]}" # (no spaces or quotes in these paths)
    echo "Restart=on-failure"
    echo "RestartSec=15"
    echo
    echo "[Install]"
    echo "WantedBy=default.target"
  } > "$DIR/$UNIT.service"
  systemctl --user daemon-reload
  systemctl --user enable "$UNIT"
  systemctl --user restart "$UNIT"
else
  systemctl --user stop "$UNIT" 2>/dev/null || true
  systemctl --user reset-failed "$UNIT" 2>/dev/null || true
  systemd-run --user --unit="$UNIT" -p MemoryMax=12G -p WorkingDirectory="$PWD" -p Nice=19 \
    -E CUDA_VISIBLE_DEVICES= -E OMP_NUM_THREADS="$THREADS" -E OMP_WAIT_POLICY=PASSIVE -E PYTHONDONTWRITEBYTECODE=1 \
    -E PYTHONPATH="$PWD" \
    "${CMD[@]}"
fi
# Check the pinning took: the main process's allowed CPUs and nice value.
sleep 2
MAIN_PID=$(systemctl --user show "$UNIT" -p MainPID --value)
if [ -z "$MAIN_PID" ] || [ "$MAIN_PID" = 0 ] || [ ! -r "/proc/$MAIN_PID/status" ]; then
  echo "$UNIT did not start: journalctl --user -u $UNIT" >&2; exit 1
fi
ALLOWED=$(awk '/^Cpus_allowed_list:/ {print $2}' "/proc/$MAIN_PID/status")
NICE=$(ps -o ni= -p "$MAIN_PID" | tr -d ' ')
if [ "$ALLOWED" != "$CPUS" ] || [ "$NICE" != 19 ]; then
  echo "$UNIT (pid $MAIN_PID) runs on CPUs $ALLOWED at nice $NICE, not $CPUS at 19: stopping it" >&2
  systemctl --user stop "$UNIT"; exit 1
fi
echo "$UNIT on 0.0.0.0:$PORT, pid $MAIN_PID on CPUs $ALLOWED at nice $NICE (journalctl --user -u $UNIT)"
