#!/usr/bin/env bash
# VLA-JEPA on one 16 GB A4000, in env_lerobot (lerobot[vla_jepa,peft]==0.6.1).
#   eval [suites] [episodes]  LIBERO reproduction of lerobot/VLA-JEPA-LIBERO (paper: 96.5% avg), as Phase 0
#   fit                       what fine-tunes in 16 GB: from lerobot/VLA-JEPA-Pretrain on the real SO-101
#                             pen-transfer data of arXiv 2606.08881, 10 steps per (variant, batch), peak memory
#   train <variant> <batch> <steps> [dataset_root] [extra lerobot-train args]   a real run with one variant
# Variants: frozen = freeze_qwen (155M trainable; also switches the world-model loss off),
#           lora   = LoRA r16 on Qwen's language layers + full action head and world-model predictor (334M),
#           full   = everything (2.75B trainable; expected not to fit).
set -euo pipefail
cd "$(dirname "$0")/.."
BIN="$HOME/miniconda3/envs/env_lerobot/bin"
OUT=outputs/vla_jepa
mkdir -p "$OUT"
notify() { [ -z "${NTFY_URL:-}" ] || curl -s -d "$1" "$NTFY_URL" >/dev/null || true; }  # optional: NTFY_URL=https://ntfy.sh/<topic>
PEN=$(echo ~/.cache/huggingface/hub/datasets--Qiu-Xinchuan--so-101_pen-transfer/snapshots/*)

variant_args() {
  case "$1" in
    frozen) printf '%s\n' --policy.freeze_qwen=true ;;
    lora) printf '%s\n' --peft.r=16 '--peft.full_training_modules=["action_model","video_predictor"]' \
      '--peft.target_modules=model\.qwen\.model\.model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)' ;;
    full) ;;
    *) echo "variant must be frozen, lora or full" >&2; exit 1 ;;
  esac
}

train() {  # variant batch steps root name [extra]
  local variant=$1 batch=$2 steps=$3 root=$4 name=$5
  shift 5
  local IFS=$'\n'  # variant_args prints one argument per line
  # SO-101: 6-D joint action/state (checkpoint: 7/8), continuous gripper, two of the three cameras.
  # shellcheck disable=SC2046
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$BIN/lerobot-train" \
    --policy.path=lerobot/VLA-JEPA-Pretrain --policy.device=cuda --policy.push_to_hub=false \
    '--policy.reinit_modules=["model.action_model.action_encoder.layer1","model.action_model.action_decoder.layer2","model.action_model.state_encoder.layer1"]' \
    --policy.binarize_gripper_action=false --policy.pre_snap_gripper_action=false --policy.gripper_dim=5 \
    $(variant_args "$variant") \
    --dataset.repo_id="local/$(basename "$root")" --dataset.root="$root" \
    --batch_size="$batch" --steps="$steps" "$@" \
    --output_dir="outputs/train/$name" --job_name="$name" --wandb.enable=false
}

case "${1:-}" in
  eval)
    suites=${2:-libero_spatial,libero_object,libero_goal,libero_10}
    MUJOCO_GL=egl "$BIN/lerobot-eval" <<< N \
      --policy.path=lerobot/VLA-JEPA-LIBERO --env.type=libero --env.task="$suites" \
      --eval.batch_size="${3:-10}" --eval.n_episodes="${3:-10}" --env.max_parallel_tasks=1 \
      --output_dir="$OUT/libero_$(date +%m%d_%H%M)"
    notify "$(hostname) VLA-JEPA LIBERO eval finished ($suites)"
    ;;
  fit)
    pen_cams='{"observation.images.front": "observation.images.exterior_1_left", "observation.images.top": "observation.images.exterior_2_left"}'
    echo "variant,batch,result,mem_gb,updt_s" > "$OUT/fit.csv"
    for variant in frozen lora full; do
      for batch in 2 4 8 16; do
        log="$OUT/fit_${variant}_b$batch.log"
        if train "$variant" "$batch" 10 "$PEN" "fit_${variant}_b$batch" --rename_map="$pen_cams" \
          --log_freq=1 --save_checkpoint=false --num_workers=4 > "$log" 2>&1; then
          last=$(grep "step:10 " "$log" | tail -1)
          echo "$variant,$batch,ok,$(grep -o 'mem_gb:[0-9.]*' <<< "$last" | cut -d: -f2),$(grep -o 'updt_s:[0-9.]*' <<< "$last" | cut -d: -f2)" >> "$OUT/fit.csv"
        else
          echo "$variant,$batch,$(grep -q OutOfMemoryError "$log" && echo OOM || echo error),," >> "$OUT/fit.csv"
          break  # larger batches will not fit either
        fi
        rm -rf "outputs/train/fit_${variant}_b$batch"
      done
    done
    column -s, -t "$OUT/fit.csv"
    notify "$(hostname) VLA-JEPA fit test finished: $(tr '\n' ' ' < "$OUT/fit.csv")"
    ;;
  train)
    shift
    variant=$1 batch=$2 steps=$3 root=${4:-$PEN}
    shift 4 || shift 3
    train "$variant" "$batch" "$steps" "$root" "vla_jepa_${variant}_$(basename "$root")" --save_freq=5000 --log_freq=100 "$@"
    notify "$(hostname) VLA-JEPA $variant training finished"
    ;;
  *) sed -n 2,10p "$0"; exit 1 ;;
esac
