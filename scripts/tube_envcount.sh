#!/usr/bin/env bash
# Does success depend on how many envs run in parallel? Repeats two 100-try test cells with 4 envs instead of 10
# (ACT tube, ckpt 150000). Output: outputs/eval/tube_envcount4.csv (condition = <policy>_<view>). Resumes per cell.
set -uo pipefail
cd "$(dirname "$0")/.."
export OMNI_KIT_ACCEPT_EULA=YES SO101_FRONT_EYE=0.406,0.245,0.42
PORT=8003 CSV=outputs/eval/tube_envcount4.csv
cell() {  # policy view
  local tag="$1_$2" log=outputs/envcount_server_$1.log
  [ "$(grep -c ",$tag," $CSV 2>/dev/null)" = 100 ] && return 0
  [ -f $CSV ] && sed -i "/,$tag,/d" $CSV
  "$HOME/miniconda3/envs/env_lerobot/bin/python" scripts/serve_policy.py "outputs/train/act_so101_tube_$1_1000_s0/checkpoints/150000/pretrained_model" --port $PORT > "$log" 2>&1 &
  local server=$!
  until grep -q serving "$log"; do sleep 3; kill -0 $server || return 1; done
  "$HOME/miniconda3/envs/env_arena/bin/python" scripts/eval_sim.py --robot so101 --task tube --cam_view="${2/_/,}" --policy act --ckpt 150000 \
    --run "act_so101_tube_$1_1000_s0" --condition "$tag" --seeds test --episodes 100 --num_envs 4 --exec_steps 20 --port $PORT --out $CSV || echo "FAILED $tag"
  kill $server; wait $server 2>/dev/null
}
cell fixed 0_0.12
cell camdr 0_0
