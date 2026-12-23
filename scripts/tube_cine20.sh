#!/usr/bin/env bash
# Hero-angle footage (100 fps, cube camera visible) with the camera parked at +20 deg: fixed vs randomised ACT, same scene
# (test seed 0 env 0). Both: 1,000 demos, 150k steps. Output: outputs/videos/tube/cine20_*/  (resumes)
set -euo pipefail
cd "$(dirname "$0")/.."
export OMNI_KIT_ACCEPT_EULA=YES SO101_FRONT_EYE=0.406,0.245,0.42
P="$HOME/miniconda3/envs/env_arena/bin/python" OUT=outputs/videos/tube PORT=8003 VIEW=--cam_view=20,0
HERO=1.02,-0.08,0.58:0.22,0.07,0.19
read -r seed env < <("$P" -c "import numpy as np; d=np.load('$OUT/camdr_20_0/ep.npz'); print(int(d['seed']), int(d['env']))")
if [ ! -f $OUT/cine20_fixed_actions/ep.npz ]; then
  "$HOME/miniconda3/envs/env_lerobot/bin/python" scripts/serve_policy.py outputs/train/act_so101_tube_fixed_1000_s0/checkpoints/150000/pretrained_model --port $PORT > $OUT/server_cine.log 2>&1 &
  server=$!
  until grep -q serving $OUT/server_cine.log; do sleep 3; kill -0 $server; done
  "$P" scripts/record_video.py --task tube --port $PORT --num_envs 4 --hd "" --wide front --hide_sash $VIEW --seed $seed --max_rounds 1 --keep all --env $env \
    --actions $OUT/cine20_fixed_actions/ep.npz --out_dir $OUT/cine20_fixed_actions || echo "FAILED fixed actions"
  kill $server; wait $server 2>/dev/null || true
fi
"$P" -c "
import numpy as np
d = np.load('$OUT/cine20_fixed_actions/ep.npz'); np.savez('$OUT/cine20_fixed_actions/ep340.npz', seed=d['seed'], env=d['env'], actions=d['actions'][:340])"
for m in "fixed $OUT/cine20_fixed_actions/ep340.npz" "camdr $OUT/camdr_20_0/ep.npz"; do
  set -- $m; d=$OUT/cine20_hero_$1
  [ -f $d/ok ] && continue
  rm -rf $d
  "$P" scripts/record_video.py --task tube --hd "" --wide=$HERO --hide_sash --cam_prop --slowmo $VIEW --actions $2 --out_dir $d && touch $d/ok || echo "FAILED $d"
done
