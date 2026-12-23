#!/usr/bin/env bash
# Phase 1 follow-ups on the N=1000 dataset, after scripts/phase1.sh:
#  1. the val-picked checkpoints re-evaluated with 5 instead of 10 actions executed per chunk;
#  2. SmolVLA trained 60k steps (cosine decay over all 60k), picked on val, 100 test episodes.
set -euo pipefail
cd "$(dirname "$0")/.."

ARENA_PY="$HOME/miniconda3/envs/env_arena/bin/python"
LEROBOT_PY="$HOME/miniconda3/envs/env_lerobot/bin/python"
DS=datasets/lerobot/piper_stack_1000
export OMNI_KIT_ACCEPT_EULA=YES

notify() { [ -z "${NTFY_URL:-}" ] || curl -s -d "$1" "$NTFY_URL" >/dev/null || true; }  # optional: NTFY_URL=https://ntfy.sh/<topic>
trap 'notify "$(hostname) phase1_followup.sh failed at line $LINENO"' ERR

evaluate() {  # run_dir ckpt policy run seeds episodes exec_steps csv
  local log="outputs/eval/server_$4.log"
  "$LEROBOT_PY" scripts/serve_policy.py "outputs/train/$1/checkpoints/$2/pretrained_model" --port 8000 > "$log" 2>&1 &
  local server=$!
  until grep -q serving "$log"; do sleep 5; kill -0 $server; done
  "$ARENA_PY" scripts/eval_sim.py --policy "$3" --ckpt "$2" --run "$4" --seeds "$5" --episodes "$6" \
    --exec_steps "$7" --out "$8"
  kill $server
}

best() { python3 -c "
import csv, collections, sys
s = collections.Counter(); [s.update({r['ckpt']: int(r['success'])}) for r in csv.DictReader(open(sys.argv[1]))]
print(max(sorted(s), key=s.get))" "$1"; }

# 1. exec_steps 5 on the Phase 1 picks (SmolVLA 020000, ACT 012000).
for pc in smolvla:020000 act:012000; do
  policy=${pc%:*} ckpt=${pc#*:}
  for seeds in val test; do
    csv="outputs/eval/phase1_1000_exec5_${policy}_${seeds}.csv"
    eps=$([ $seeds = val ] && echo 50 || echo 100)
    [ -e "$csv" ] || evaluate "${policy}_piper_stack_1000_s0" "$ckpt" "$policy" phase1_1000_exec5 "$seeds" "$eps" 5 "$csv"
  done
done
notify "$(hostname) exec_steps=5 eval done: $(python3 scripts/report.py outputs/eval/phase1_1000_exec5_*_test.csv | tail -n +3 | cut -d'|' -f3,6 | tr '\n' ' ')"

# 2. SmolVLA 60k steps.
run=smolvla_piper_stack_1000_60k_s0
[ -e "outputs/train/$run/checkpoints/last" ] ||
  bash scripts/train.sh smolvla "$DS" 0 --steps=60000 --policy.scheduler_decay_steps=60000 --save_freq=10000 \
    --output_dir="outputs/train/$run" --job_name="$run"
val=outputs/eval/phase1_1000_60k_smolvla_val.csv
for ckpt in 040000 050000 060000; do
  grep -q ",$ckpt," "$val" 2>/dev/null || evaluate "$run" "$ckpt" smolvla phase1_1000_60k val 50 10 "$val"
done
test=outputs/eval/phase1_1000_60k_smolvla_test.csv
[ -e "$test" ] || evaluate "$run" "$(best "$val")" smolvla phase1_1000_60k test 100 10 "$test"

python3 scripts/report.py outputs/eval/phase1_1000_*test.csv | tee outputs/eval/phase1_1000_followup.md
notify "$(hostname) phase1_followup.sh finished: $(tail -n +3 outputs/eval/phase1_1000_followup.md | cut -d'|' -f1,2,3,6 | tr '\n' ' ')"
