#!/usr/bin/env bash
# Phase 1 end to end: PiPER twin -> scripted source demos -> Mimic -> LeRobot v3 -> SmolVLA + ACT
# -> checkpoint chosen on val seeds -> 100 test episodes. Each stage is skipped when its output
# exists, so a rerun resumes. Envs come from scripts/setup_envs.sh. N=<demos> overrides 1000.
set -euo pipefail
cd "$(dirname "$0")/.."

N="${N:-1000}"
IL="$HOME/IsaacLab-Arena/submodules/IsaacLab"
ARENA_PY="$HOME/miniconda3/envs/env_arena/bin/python"
LEROBOT_PY="$HOME/miniconda3/envs/env_lerobot/bin/python"
MIMIC=Isaac-Stack-Cube-Piper-IK-Rel-Visuomotor-Mimic-v0
DS="datasets/lerobot/piper_stack_$N"
export OMNI_KIT_ACCEPT_EULA=YES

notify() { [ -z "${NTFY_URL:-}" ] || curl -s -d "$1" "$NTFY_URL" >/dev/null || true; }  # optional: NTFY_URL=https://ntfy.sh/<topic>
trap 'notify "$(hostname) phase1.sh failed at line $LINENO"' ERR
mkdir -p datasets outputs/eval

[ -e piper_twin/assets/piper/piper.usd ] || bash piper_twin/build_asset.sh
[ -e datasets/piper_src.hdf5 ] ||
  "$ARENA_PY" scripts/record_scripted.py --num_demos 10 --dataset_file datasets/piper_src.hdf5
[ -e datasets/piper_annotated.hdf5 ] ||
  "$ARENA_PY" "$IL/scripts/imitation_learning/isaaclab_mimic/annotate_demos.py" --task "$MIMIC" \
    --external_callback piper_twin.register --auto \
    --input_file datasets/piper_src.hdf5 --output_file datasets/piper_annotated.hdf5 \
    --experience "$IL/apps/isaaclab.python.headless.rendering.kit"
[ -e "datasets/piper_gen$N.hdf5" ] ||
  "$ARENA_PY" "$IL/scripts/imitation_learning/isaaclab_mimic/generate_dataset.py" --task "$MIMIC" \
    --external_callback piper_twin.register --num_envs 32 --generation_num_trials "$N" \
    --input_file datasets/piper_annotated.hdf5 --output_file "datasets/piper_gen$N.hdf5"
[ -e "$DS" ] || "$LEROBOT_PY" scripts/hdf5_to_lerobot.py "datasets/piper_gen$N.hdf5" "$DS"

evaluate() {  # policy ckpt seeds episodes csv [gif]
  local model="outputs/train/$1_piper_stack_${N}_s0/checkpoints/$2/pretrained_model"
  "$LEROBOT_PY" scripts/serve_policy.py "$model" --port 8000 > "outputs/eval/server_$1.log" 2>&1 &
  local server=$!
  until grep -q serving "outputs/eval/server_$1.log"; do sleep 5; kill -0 $server; done
  "$ARENA_PY" scripts/eval_sim.py --policy "$1" --ckpt "$2" --run "phase1_$N" --seeds "$3" \
    --episodes "$4" --out "$5" ${6:+--gif "$6"}
  kill $server
}

for policy in smolvla act; do
  [ -e "outputs/train/${policy}_piper_stack_${N}_s0/checkpoints/last" ] || bash scripts/train.sh "$policy" "$DS" 0
  val="outputs/eval/phase1_${N}_${policy}_val.csv"
  for ckpt in 012000 016000 020000; do
    grep -q ",$ckpt," "$val" 2>/dev/null || evaluate "$policy" "$ckpt" val 50 "$val"
  done
  best=$(python3 -c "
import csv, collections, sys
s = collections.Counter(); [s.update({r['ckpt']: int(r['success'])}) for r in csv.DictReader(open(sys.argv[1]))]
print(max(sorted(s), key=s.get))" "$val")
  test="outputs/eval/phase1_${N}_${policy}_test.csv"
  [ -e "$test" ] || evaluate "$policy" "$best" test 100 "$test" "docs/phase1_${policy}.gif"
done

python3 scripts/report.py outputs/eval/phase1_"$N"_*_test.csv | tee "outputs/eval/phase1_$N.md"
notify "$(hostname) phase1.sh finished: $(tail -n +3 "outputs/eval/phase1_$N.md" | cut -d'|' -f3,6 | tr '\n' ' ')"
