#!/usr/bin/env bash
# SO-101 twin, camera-robustness experiment, end to end (as scripts/phase1.sh for the PiPER):
#   scripted source demos -> Mimic twice (fixed front camera / front camera re-posed every episode, AnyViewDex-style)
#   -> LeRobot v3 (front + wrist) -> ACT and SmolVLA on each -> checkpoint picked on val at the nominal view
#   -> test episodes at every eval viewpoint (VIEWS: "azimuth_deg,height_m" of the front camera).
# Each stage is skipped when its output exists, so a rerun resumes. Envs from scripts/setup_envs.sh.
# Smoke: N=20 STEPS=200 SAVE=100 CKPTS=000200 VAL=10 TEST=10 NUM_ENVS=8 VIEWS="0,0 30,0" bash scripts/so101_sim.sh
set -euo pipefail
cd "$(dirname "$0")/.."

N="${N:-1000}"                  # Mimic demos per dataset
STEPS="${STEPS:-50000}"         # Phase 1: SmolVLA needs >= 50k; ACT peaked early
SAVE="${SAVE:-10000}"
CKPTS="${CKPTS:-030000 040000 050000}"
VAL="${VAL:-50}" TEST="${TEST:-100}" NUM_ENVS="${NUM_ENVS:-32}"
VIEWS="${VIEWS:-0,0 20,0 -20,0 40,0 -40,0 0,0.12}"
EXEC=20                         # Phase 1 decision, fixed before any run
POLICIES="${POLICIES:-act smolvla}"
DATA="${DATA:-fixed camdr}"     # datasets to build/train; a converted dataset skips generation
IL="$HOME/IsaacLab-Arena/submodules/IsaacLab"
ARENA_PY="$HOME/miniconda3/envs/env_arena/bin/python"
LEROBOT_PY="$HOME/miniconda3/envs/env_lerobot/bin/python"
MIMIC=SO101-Stack-IK-Abs-Visuomotor-Mimic-v0
KIT=(--experience "$IL/apps/isaaclab.python.headless.rendering.kit")
export OMNI_KIT_ACCEPT_EULA=YES

notify() { curl -s -d "$1" https://ntfy.sh/vla_rtxA4000_16gb >/dev/null || true; }
trap 'notify "$(hostname) so101_sim.sh failed at line $LINENO"' ERR
mkdir -p datasets/lerobot outputs/eval

[ -e datasets/so101_src.hdf5 ] ||
  "$ARENA_PY" scripts/so101_record_scripted.py --num_demos 10 --dataset_file datasets/so101_src.hdf5
[ -e datasets/so101_annotated.hdf5 ] ||
  "$ARENA_PY" "$IL/scripts/imitation_learning/isaaclab_mimic/annotate_demos.py" --task "$MIMIC" \
    --external_callback so101_twin.register --auto "${KIT[@]}" \
    --input_file datasets/so101_src.hdf5 --output_file datasets/so101_annotated.hdf5

for data in $DATA; do
  task=$MIMIC; [ $data = camdr ] && task=SO101-Stack-IK-Abs-Visuomotor-CamDR-Mimic-v0
  # Commands inside the groups below are joined with ";" not "&&": bash ignores set -e for a failing "&&" operand.
  gen="datasets/so101_${data}_gen$N.hdf5" lr="datasets/lerobot/so101_${data}_$N"
  # Outputs land under a temporary name first, so a crash never leaves a file that looks finished.
  [ -e "$gen" ] || [ -e "$lr" ] || { "$ARENA_PY" "$IL/scripts/imitation_learning/isaaclab_mimic/generate_dataset.py" --task "$task" \
      --external_callback so101_twin.register --num_envs "$NUM_ENVS" --generation_num_trials "$N" \
      --input_file datasets/so101_annotated.hdf5 --output_file "${gen%.hdf5}_tmp.hdf5" ; mv "${gen%.hdf5}_tmp.hdf5" "$gen"; }
  [ -e "$lr" ] || { rm -rf "$lr.tmp" ; "$LEROBOT_PY" scripts/hdf5_to_lerobot.py --robot so101 "$gen" "$lr.tmp" ; mv "$lr.tmp" "$lr"; }
done
notify "$(hostname) so101_sim.sh: data ready (N=$N)"

evaluate() {  # run ckpt seeds episodes csv view [gif]
  local model="outputs/train/$1/checkpoints/$2/pretrained_model" log="outputs/eval/server_$1.log"
  "$LEROBOT_PY" scripts/serve_policy.py "$model" --port 8000 > "$log" 2>&1 &
  local server=$!
  until grep -q serving "$log"; do sleep 5; kill -0 $server; done
  "$ARENA_PY" scripts/eval_sim.py --robot so101 --cam_view="$6" --policy "${1%%_*}" --ckpt "$2" --run "$1" \
    --seeds "$3" --episodes "$4" --num_envs "$(( $4 < 10 ? $4 : 10 ))" --exec_steps $EXEC --out "$5" ${7:+--gif "$7"} \
    "${KIT[@]}" || { kill $server; return 1; }  # never leave a server holding the port
  kill $server; wait $server 2>/dev/null || true
}

for data in $DATA; do
  for policy in $POLICIES; do
    run="${policy}_so101_${data}_${N}_s0"
    [ -e "outputs/train/$run/checkpoints/last" ] ||
      bash scripts/train.sh "$policy" "datasets/lerobot/so101_${data}_$N" 0 --steps="$STEPS" --save_freq="$SAVE"
    val="outputs/eval/so101_${run}_val.csv"
    for ckpt in $CKPTS; do
      grep -q ",$ckpt," "$val" 2>/dev/null || evaluate "$run" "$ckpt" val "$VAL" "$val" 0,0
    done
    best=$(python3 -c "
import csv, collections, sys
s = collections.Counter(); [s.update({r['ckpt']: int(r['success'])}) for r in csv.DictReader(open(sys.argv[1]))]
print(max(sorted(s), key=s.get))" "$val")
    test="outputs/eval/so101_${run}_test.csv"
    for view in $VIEWS; do
      grep -q ",cam_az${view%,*}_dz${view#*,}," "$test" 2>/dev/null ||
        evaluate "$run" "$best" test "$TEST" "$test" "$view" "outputs/eval/so101_${run}_${view/,/_}.gif"
    done
    notify "$(hostname) so101_sim.sh: $run evaluated"
  done
done

python3 scripts/report.py outputs/eval/so101_*_"$N"_s0_test.csv | tee "outputs/eval/so101_$N.md"
notify "$(hostname) so101_sim.sh finished (N=$N)"
