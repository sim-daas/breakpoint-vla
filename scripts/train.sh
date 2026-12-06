#!/usr/bin/env bash
# Train SmolVLA (fine-tune smolvla_base) or ACT on a converted twin dataset with stock lerobot-train.
# Runs env_lerobot. Checkpoints every 2k steps; pick one by val rollouts (eval_sim.py), not by loss.
# Usage: bash scripts/train.sh smolvla|act <dataset_root> <seed> [extra lerobot-train args]
set -euo pipefail
cd "$(dirname "$0")/.."

policy=$1 root=$2 seed=$3
shift 3
name="${policy}_$(basename "$root")_s${seed}"
# smolvla_base declares camera1..3; mapping our cameras onto them passes LeRobot's subset check.
case "$root" in
  *so101*) cams='{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' ;;
  *) cams='{"observation.images.table_cam": "observation.images.camera1"}' ;;
esac
case "$policy" in
  smolvla) args=(--policy.path=lerobot/smolvla_base --rename_map="$cams") ;;
  act) args=(--policy.type=act) ;;
  *) echo "policy must be smolvla or act" >&2; exit 1 ;;
esac

"$HOME/miniconda3/envs/env_lerobot/bin/lerobot-train" "${args[@]}" \
  --policy.device=cuda --policy.push_to_hub=false \
  --dataset.repo_id="local/$(basename "$root")" --dataset.root="$root" \
  --batch_size=32 --steps=20000 --save_freq=2000 --log_freq=200 \
  --seed="$seed" --output_dir="outputs/train/$name" --job_name="$name" \
  --wandb.enable=false "$@"
