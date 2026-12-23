#!/usr/bin/env bash
# FHD presentation videos of the tube task (ACT N=1000, ckpt 150000, RealTimePathTracing), into outputs/videos/tube/:
#   camdr_<view>/   one camdr success per test view (front FHD moves with the policy camera) + wide "front" shot
#   fixed_<view>/   fixed-camera ACT on the same seed + env as camdr_<view> (split-screen partner), views in PAIRED
#   hero_<wide>/    the nominal camdr success replayed open-loop from other wide shots (no policy server)
# Selected episodes, not success rates. Usage: bash scripts/tube_videos.sh   (resumes: skips folders with a _wide.mp4)
set -euo pipefail
cd "$(dirname "$0")/.."
ARENA_PY="$HOME/miniconda3/envs/env_arena/bin/python"
LEROBOT_PY="$HOME/miniconda3/envs/env_lerobot/bin/python"
export OMNI_KIT_ACCEPT_EULA=YES SO101_FRONT_EYE=0.406,0.245,0.42
VIEWS="${VIEWS:-0,0 20,0 -20,0 40,0 -40,0 0,0.12}" PAIRED="${PAIRED:-20,0 0,0.12}" CKPT=150000 PORT=8001
OUT=outputs/videos/tube
REC=("$ARENA_PY" scripts/record_video.py --task tube --port $PORT --num_envs 4 --wide front --hide_sash)
mkdir -p $OUT
done_in() { [ -n "$(ls "$1"/*_wide.mp4 2>/dev/null)" ]; }
npz() { "$ARENA_PY" -c "import numpy as np; d=np.load('$1'); print(int(d['seed']), int(d['env']))"; }

serve() {  # data
  local log=$OUT/server_$1.log
  "$LEROBOT_PY" scripts/serve_policy.py "outputs/train/act_so101_tube_$1_1000_s0/checkpoints/$CKPT/pretrained_model" --port $PORT > "$log" 2>&1 &
  server=$!
  until grep -q serving "$log"; do sleep 3; kill -0 $server; done
}

serve camdr
for v in $VIEWS; do
  d=$OUT/camdr_${v/,/_}
  done_in $d || "${REC[@]}" --cam_view="$v" --seed "${SEED:-0}" --want 1 --max_rounds 8 --actions $d/ep.npz --out_dir $d || true
done
kill $server; wait $server 2>/dev/null || true

serve fixed
for v in $PAIRED; do
  c=$OUT/camdr_${v/,/_} d=$OUT/fixed_${v/,/_}
  [ -f $c/ep.npz ] || continue
  read -r seed env < <(npz $c/ep.npz)
  done_in $d || "${REC[@]}" --cam_view="$v" --seed $seed --max_rounds 1 --keep all --env $env --out_dir $d || true
done
kill $server; wait $server 2>/dev/null || true

for w in inside top; do
  d=$OUT/hero_$w
  done_in $d || "$ARENA_PY" scripts/record_video.py --task tube --hd front --wide $w $([ $w = top ] && echo --hide_sash) \
    --actions $OUT/camdr_0_0/ep.npz --out_dir $d || true
done
ls -la $OUT/*/
