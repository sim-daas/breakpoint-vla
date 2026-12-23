#!/usr/bin/env bash
# Phase 1 exec_steps sweep upwards (5 hurt, see research_progress.md): 20 and the full chunk
# (SmolVLA 50, ACT 100) on SmolVLA 60k-run 050000 and ACT 012000; 50 val + 100 test episodes each.
set -euo pipefail
cd "$(dirname "$0")/.."

ARENA_PY="$HOME/miniconda3/envs/env_arena/bin/python"
LEROBOT_PY="$HOME/miniconda3/envs/env_lerobot/bin/python"
export OMNI_KIT_ACCEPT_EULA=YES

notify() { [ -z "${NTFY_URL:-}" ] || curl -s -d "$1" "$NTFY_URL" >/dev/null || true; }  # optional: NTFY_URL=https://ntfy.sh/<topic>
trap 'notify "$(hostname) phase1_exec_sweep.sh failed at line $LINENO"' ERR

for spec in smolvla:smolvla_piper_stack_1000_60k_s0:050000:20 smolvla:smolvla_piper_stack_1000_60k_s0:050000:50 \
            act:act_piper_stack_1000_s0:012000:20 act:act_piper_stack_1000_s0:012000:100; do
  IFS=: read -r policy run ckpt exec <<< "$spec"
  label="phase1_1000_exec$exec"
  log="outputs/eval/server_$label.log"
  "$LEROBOT_PY" scripts/serve_policy.py "outputs/train/$run/checkpoints/$ckpt/pretrained_model" --port 8000 > "$log" 2>&1 &
  server=$!
  until grep -q serving "$log"; do sleep 5; kill -0 $server; done
  for seeds in val test; do
    csv="outputs/eval/${label}_${policy}_${seeds}.csv"
    eps=$([ $seeds = val ] && echo 50 || echo 100)
    [ -e "$csv" ] || "$ARENA_PY" scripts/eval_sim.py --policy "$policy" --ckpt "$ckpt" --run "$label" \
      --seeds "$seeds" --episodes "$eps" --exec_steps "$exec" --out "$csv"
  done
  kill $server
done

python3 scripts/report.py outputs/eval/phase1_1000_exec{20,50,100}_*_test.csv | tee outputs/eval/phase1_1000_exec_sweep.md
notify "$(hostname) phase1_exec_sweep.sh finished: $(tail -n +3 outputs/eval/phase1_1000_exec_sweep.md | cut -d'|' -f2,3,6 | tr '\n' ' ')"
