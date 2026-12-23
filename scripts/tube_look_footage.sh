#!/usr/bin/env bash
# Footage of brag_cinematic.mp4 again with the realistic tubes (so101_twin/tube_look.py): the saved actions of
# tube_cine.sh / tube_cine20.sh / tube_videos.sh replayed, only the tubes' look differs. Filler holes were picked from the
# measured arm and tube clearance over the frames the video shows. Output: outputs/videos/tube/look_*/  (resumes)
# Usage: tube_look_footage.sh [slow|fast] [names...]      TRY=n: only the first n steps, into look_try_*/
set -uo pipefail
cd "$(dirname "$0")/.."
export OMNI_KIT_ACCEPT_EULA=YES SO101_FRONT_EYE=0.406,0.245,0.42
P="$HOME/miniconda3/envs/env_arena/bin/python" OUT=outputs/videos/tube
MOVE=--move=0:0:0,50:40:0,130:-40:0,210:40:0,290:-40:0,370:40:0,450:0:0
HERO=1.02,-0.08,0.58:0.22,0.07,0.19 CLOSE=0.46,-0.20,0.17:0.15,0.01,0.06
WHAT=" ${*:-slow fast} "
rec() {  # kind name look fill actions steps args...
  local kind=$1 name=$2 look=$3 fill=$4 act=$OUT/$5 steps=${TRY:-$6} d=$OUT/look_${TRY:+try_}$2; shift 6
  [[ $WHAT == *" $kind "* || $WHAT == *" $name "* ]] || return 0
  [ -f $d/ok ] && return 0
  rm -rf $d; mkdir -p $d
  "$P" -c "
import numpy as np
d = np.load('$act'); np.savez('$d/ep.npz', seed=d['seed'], env=d['env'], actions=d['actions'][:$steps])"
  SO101_TUBE_LOOK=$look SO101_TUBE_FILL=$fill "$P" scripts/record_video.py --task tube --actions $d/ep.npz --out_dir $d "$@" > $d/log 2>&1 && touch $d/ok || echo "FAILED $d"
  echo "$name: $(grep -E 'steps,|replay env' $d/log | tr '\n' ' ')"
}
S1="dst:0,2" S2="src:4;dst:0,3"  # moving-camera scene; +20 deg scene
slow() { rec slow "$1" "$2" "$3" "$4" "$5" --hd "" --wide=$6 --hide_sash --cam_prop --slowmo "$7"; }
slow hero_camdr blood "$S1" sweep_camdr/ep.npz 100 $HERO $MOVE                      # opening: steps 0-90
slow close_camdr blood "$S1" sweep_camdr/ep.npz 600 $CLOSE $MOVE                    # tube seated
slow hero20_camdr glass "$S2" camdr_20_0/ep.npz 600 $HERO --cam_view=20,0           # split screen
slow front_camdr blood "$S1" sweep_camdr/ep.npz 180 front $MOVE                     # carry: steps 112-175
slow hero_fixed blood "$S1" cine_fixed_actions/ep340.npz 320 $HERO $MOVE            # moving camera, drop
slow hero20_fixed glass "$S2" cine20_fixed_actions/ep340.npz 320 $HERO --cam_view=20,0
rec fast feed20_camdr glass "$S2" camdr_20_0/ep.npz 600 --hd "" --cam_view=20,0     # the policy's two cameras
rec fast feed20_fixed glass "$S2" cine20_fixed_actions/ep340.npz 320 --hd "" --cam_view=20,0
n=0
for t in "-40_0 blood dst:0,3" "-20_0 glass dst:0,3,4" "0_0 blood src:0;dst:0,4" "20_0 glass src:4;dst:0,3" "40_0 blood src:0;dst:0,3" "0_0.12 glass dst:0,3,4"; do
  set -- $t
  rec fast "end_$1" $2 "$3" camdr_$1/ep.npz 600 --hd front "--cam_view=${1/_/,}"
done
