#!/usr/bin/env bash
# Mid-task perturbation videos (ACT N=1000, ckpt 150000), then their success rates. Resumes: skips finished outputs.
#   outputs/videos/tube/<name>_<policy>/     clips; the fixed policy runs the same seed + env as the camdr success
#   outputs/eval/tube_motion_<policy>.csv    100 test episodes per condition (condition = name)
# Usage: bash scripts/tube_motion.sh [record|eval]   (default: both)
set -euo pipefail
cd "$(dirname "$0")/.."
ARENA_PY="$HOME/miniconda3/envs/env_arena/bin/python"
LEROBOT_PY="$HOME/miniconda3/envs/env_lerobot/bin/python"
export OMNI_KIT_ACCEPT_EULA=YES SO101_FRONT_EYE=0.406,0.245,0.42
CKPT=150000 PORT=8001 OUT=outputs/videos/tube WHAT="${1:-record eval}"
declare -A ARGS=(
  [orbit]="--move=100:0:0,160:30:0"                                              # 0 -> +30 deg in 3 s, around the grasp
  [sweep]="--move=0:0:0,50:40:0,130:-40:0,210:40:0,290:-40:0,370:40:0,450:0:0"   # never stops moving
  [rack]="--rack_shift=130,20,0.04"                                              # target rack slides 4 cm mid-carry
)
mkdir -p $OUT
done_in() { [ -n "$(ls "$1"/*_wide.mp4 2>/dev/null)" ]; }
npz() { "$ARENA_PY" -c "import numpy as np; d=np.load('$1'); print(int(d['seed']), int(d['env']))"; }
serve() {
  "$LEROBOT_PY" scripts/serve_policy.py "outputs/train/act_so101_tube_$1_1000_s0/checkpoints/$CKPT/pretrained_model" --port $PORT > $OUT/server_$1.log 2>&1 &
  server=$!
  until grep -q serving $OUT/server_$1.log; do sleep 3; kill -0 $server; done
}
unserve() { kill $server; wait $server 2>/dev/null || true; }
rec() { "$ARENA_PY" scripts/record_video.py --task tube --port $PORT --num_envs 4 --wide front --hide_sash "$@"; }

if [[ $WHAT == *record* ]]; then
  serve camdr
  for m in orbit sweep rack; do
    d=$OUT/${m}_camdr
    done_in $d || rec ${ARGS[$m]} --want 1 --max_rounds 6 --actions $d/ep.npz --out_dir $d || echo "FAILED $d"
  done
  unserve; serve fixed
  for m in orbit sweep; do
    c=$OUT/${m}_camdr/ep.npz d=$OUT/${m}_fixed
    [ -f $c ] || continue
    read -r seed env < <(npz $c)
    done_in $d || rec ${ARGS[$m]} --seed $seed --max_rounds 1 --keep all --env $env --out_dir $d || echo "FAILED $d"
  done
  unserve
fi
if [[ $WHAT == *eval* ]]; then
  for p in camdr fixed; do
    csv=outputs/eval/tube_motion_$p.csv
    serve $p
    for m in orbit sweep rack; do
      [ $(grep -c ",$m," $csv 2>/dev/null || true) = 100 ] && continue
      [ -f $csv ] && sed -i "/,$m,/d" $csv   # drop a partial condition
      "$ARENA_PY" scripts/eval_sim.py --robot so101 --task tube ${ARGS[$m]} --policy act --ckpt $CKPT --run act_so101_tube_${p}_1000_s0 \
        --condition $m --seeds test --episodes 100 --num_envs 10 --exec_steps 20 --port $PORT --out $csv || echo "FAILED eval $p $m"
    done
    unserve
  done
fi
