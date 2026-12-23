#!/usr/bin/env bash
# VLA-JEPA (trained on so101_camdr_300) in the SO-101 twin: 100 test episodes at 0° and 30°, compared with
# ACT N=300 (outputs/eval/so101_300.md). Last checkpoint of each run; exec_steps 7 = the full chunk.
set -euo pipefail
cd "$(dirname "$0")/.."
KIT=(--experience "$HOME/IsaacLab-Arena/submodules/IsaacLab/apps/isaaclab.python.headless.rendering.kit")
export OMNI_KIT_ACCEPT_EULA=YES
notify() { [ -z "${NTFY_URL:-}" ] || curl -s -d "$1" "$NTFY_URL" >/dev/null || true; }  # optional: NTFY_URL=https://ntfy.sh/<topic>
trap 'notify "$(hostname) so101_vla_jepa_eval.sh failed at line $LINENO"' ERR
OUT=outputs/eval/vla_jepa; mkdir -p $OUT
for spec in lora:050000 frozen:020000; do
  run=vla_jepa_${spec%:*}_so101_camdr_300 ckpt=${spec#*:} log=$OUT/server_$run.log csv=$OUT/so101_${run}_test.csv
  ~/miniconda3/envs/env_lerobot/bin/python scripts/serve_policy.py "outputs/train/$run/checkpoints/$ckpt/pretrained_model" --port 8001 > "$log" 2>&1 &
  server=$!
  until grep -q serving "$log"; do sleep 5; kill -0 $server; done
  for view in 0,0 30,0; do
    grep -q ",cam_az${view%,*}_dz${view#*,}," "$csv" 2>/dev/null ||
      ~/miniconda3/envs/env_arena/bin/python scripts/eval_sim.py --robot so101 --cam_view="$view" --policy vla_jepa \
        --ckpt "$ckpt" --run "$run" --seeds test --episodes 100 --num_envs 10 --exec_steps 7 --port 8001 --out "$csv" \
        --gif "$OUT/so101_${run}_${view/,/_}.gif" "${KIT[@]}" || { kill $server; exit 1; }
  done
  kill $server; wait $server 2>/dev/null || true
  notify "$(hostname) VLA-JEPA $run evaluated"
done
python3 scripts/report.py $OUT/so101_*_test.csv | tee $OUT/so101_vla_jepa.md
