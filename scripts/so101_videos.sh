#!/usr/bin/env bash
# 1080p videos from the trained SO-101 runs of scripts/so101_sim.sh (val-picked checkpoint), into outputs/videos/:
#   <run>_az0_success    3 successes at the nominal camera, front + wrist POV + picture-in-picture
#   <run>_az30_success   3 successes with the front camera moved 30 deg
#   <run>_az30_failure   2 failures at 30 deg (the baseline side of the camera-shift comparison)
# Selected episodes, not success rates (those come from the test CSVs). Usage: N=300 POLICY=act bash scripts/so101_videos.sh
set -euo pipefail
cd "$(dirname "$0")/.."
N="${N:-300}" POLICY="${POLICY:-act}"
ARENA_PY="$HOME/miniconda3/envs/env_arena/bin/python"
LEROBOT_PY="$HOME/miniconda3/envs/env_lerobot/bin/python"
export OMNI_KIT_ACCEPT_EULA=YES

record() {  # run view keep want
  local out="outputs/videos/${1}_az${2%,*}_$3"
  [ -n "$(ls "$out"/*_pip.mp4 2>/dev/null)" ] && return
  "$ARENA_PY" scripts/record_video.py --port 8001 --cam_view "$2" --keep "$3" --want "$4" --out_dir "$out"
}

for data in fixed camdr; do
  run="${POLICY}_so101_${data}_${N}_s0"
  ckpt=$(python3 -c "
import csv, collections, sys
s = collections.Counter(); [s.update({r['ckpt']: int(r['success'])}) for r in csv.DictReader(open(sys.argv[1]))]
print(max(sorted(s), key=s.get))" "outputs/eval/so101_${run}_val.csv")
  log="outputs/videos/server_$run.log"
  mkdir -p outputs/videos
  "$LEROBOT_PY" scripts/serve_policy.py "outputs/train/$run/checkpoints/$ckpt/pretrained_model" --port 8001 > "$log" 2>&1 &
  server=$!
  until grep -q serving "$log"; do sleep 5; kill -0 $server; done
  record "$run" 0,0 success 3 || true   # a run with too few successes just keeps what it found
  record "$run" 30,0 success 3 || true
  [ $data = fixed ] && { record "$run" 30,0 failure 2 || true; }
  kill $server; wait $server 2>/dev/null || true
done
ls -la outputs/videos/*/
curl -s -d "$(hostname) SO-101 1080p videos recorded: $(ls outputs/videos/*/*_pip.mp4 | wc -l) clips" https://ntfy.sh/vla_rtxA4000_16gb >/dev/null || true
