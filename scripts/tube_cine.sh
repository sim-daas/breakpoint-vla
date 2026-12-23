#!/usr/bin/env bash
# 100 fps cinematic footage of the moving-camera scene (sweep, test seed 0 env 0) with the cube camera visible.
# Replays saved actions, so the prop never influences a policy. Output: outputs/videos/tube/cine_*/  (resumes)
set -euo pipefail
cd "$(dirname "$0")/.."
export OMNI_KIT_ACCEPT_EULA=YES SO101_FRONT_EYE=0.406,0.245,0.42
P="$HOME/miniconda3/envs/env_arena/bin/python" OUT=outputs/videos/tube PORT=8003
MOVE=--move=0:0:0,50:40:0,130:-40:0,210:40:0,290:-40:0,370:40:0,450:0:0
HERO=1.02,-0.08,0.58:0.22,0.07,0.19 CLOSE=0.46,-0.20,0.17:0.15,0.01,0.06
have() { [ -n "$(ls $OUT/$1/*_wide.mp4 2>/dev/null)" ] && [ -f $OUT/$1/ok ]; }
film() {  # name actions pose
  have $1 && return 0
  rm -rf $OUT/$1
  "$P" scripts/record_video.py --task tube --hd "" --wide=$3 --hide_sash --cam_prop --slowmo $MOVE --actions $2 --out_dir $OUT/$1 && touch $OUT/$1/ok || echo "FAILED $1"
}
film cine_hero_camdr $OUT/sweep_camdr/ep.npz $HERO
if [ ! -f $OUT/cine_fixed_actions/ep.npz ]; then  # the fixed policy's actions were not saved the first time
  "$HOME/miniconda3/envs/env_lerobot/bin/python" scripts/serve_policy.py outputs/train/act_so101_tube_fixed_1000_s0/checkpoints/150000/pretrained_model --port $PORT > $OUT/server_cine.log 2>&1 &
  server=$!
  until grep -q serving $OUT/server_cine.log; do sleep 3; kill -0 $server; done
  "$P" scripts/record_video.py --task tube --port $PORT --num_envs 4 --hd "" --wide front --hide_sash $MOVE --seed 0 --max_rounds 1 --keep all --env 0 \
    --actions $OUT/cine_fixed_actions/ep.npz --out_dir $OUT/cine_fixed_actions || echo "FAILED fixed actions"
  kill $server; wait $server 2>/dev/null || true
fi
"$P" - <<PY
import numpy as np
d = np.load("$OUT/cine_fixed_actions/ep.npz"); np.savez("$OUT/cine_fixed_actions/ep340.npz", seed=d["seed"], env=d["env"], actions=d["actions"][:340])
PY
film cine_hero_fixed $OUT/cine_fixed_actions/ep340.npz $HERO
film cine_close_camdr $OUT/sweep_camdr/ep.npz $CLOSE
# the front-left angle of the first brag video (record_video.py WIDE["front"]); its crop there: 330,190,1530,665
film cine_front_camdr $OUT/sweep_camdr/ep.npz front
film cine_front_fixed $OUT/cine_fixed_actions/ep340.npz front
