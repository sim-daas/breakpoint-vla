# Breakpoint VLA

Where small robot policies break, and what twin-generated data fixes. This is the Cyberwave Builders SO-101 track. Everything runs on one RTX A4000 (16 GB).

## Result: camera randomisation fixes viewpoint collapse (SO-101 twin, sim)

Task: pick up the red cube and place it on the blue cube; green is a distractor. The setup:
- 1,000 Isaac Lab Mimic demos per dataset, from 10 scripted source demos.
- Front and wrist cameras.
- "camdr" re-poses the front camera every episode: ±45° azimuth, ±0.15 m height.
- 100 held-out test episodes per cell, one seed.

| policy, training data | 0° | +20° | −20° | +40° | −40° | 0°, +12 cm |
|---|---|---|---|---|---|---|
| **ACT, camdr** | **65%** | **68%** | **67%** | **48%** | **57%** | **65%** |
| ACT, fixed camera | 64% | 20% | 7% | 6% | 0% | 47% |
| SmolVLA, camdr | 52% | 48% | 48% | 45% | 47% | 45% |
| SmolVLA, fixed camera | 38% | 41% | 37% | 19% | 23% | 43% |

![ACT fixed vs camdr at +40°](docs/so101_fixed_vs_camdr_40.gif)

*The same scene viewed from +40°. Top: ACT trained on fixed-camera data never grasps. Bottom: ACT trained on camdr data stacks the cube.*

- **ACT on camdr data is the policy for the real arm.** It matches the fixed-camera policy at the training view and keeps 48–68% where the fixed one drops to 0–20%.
- SmolVLA camdr is the flattest across views (45–52%) but sits below ACT camdr at every view.
- VLA-JEPA (LoRA or frozen Qwen, 300 demos, fits in 16 GB) reached 16% at 0°; ACT camdr reached 46% on the same data.
- Most failures happen at the first grasp.

Earlier: PiPER twin cube stacking, SmolVLA 52/100 vs ACT 41/100 (Phase 1). SmolVLA on LIBERO reached 258/400 (Phase 0).

## Next (real SO-101)
1. Red cube into a bowl, in the twin and then on the real arm.
2. Move the front camera mid-task.
3. Split screen: fixed vs camdr policy from the same moved camera.
4. Disturbances: move the cube or bowl, or knock the cube out of the jaw, mid-task.
5. Later: a planner head on top of the base policy for language-chosen targets.

## Run it
Two conda envs: `env_arena` (Isaac Sim 6.1, Isaac Lab 3, Arena) and `env_lerobot` (LeRobot 0.6.1). Set them up with `scripts/setup_envs.sh`; the env lock is `envs/env_lerobot.txt`.

```bash
bash scripts/so101_sim.sh   # scripted demos → Mimic (fixed + camdr) → LeRobot → ACT/SmolVLA → val pick → 6-view test
DATA=camdr POLICIES=act bash scripts/so101_sim.sh   # one cell; resumes by output existence
python3 scripts/report.py outputs/eval/so101_*_1000_s0_test.csv   # table with Wilson CIs
```

| path | what |
|---|---|
| `so101_twin/` | SO-101 Isaac Lab task with front + wrist cameras: IK-Abs env for demos and Mimic, camdr Mimic env, joint-position eval env |
| `piper_twin/` | the PiPER twin from Phase 1 |
| `scripts/so101_record_scripted.py` | scripted source demos |
| `scripts/hdf5_to_lerobot.py` | converts Mimic HDF5 to a LeRobot dataset |
| `scripts/train.sh` | trains ACT or SmolVLA |
| `scripts/serve_policy.py` | websocket policy server (ACT, SmolVLA, VLA-JEPA incl. LoRA) |
| `scripts/eval_sim.py` | closed-loop eval at a `--cam_view azimuth,height`, writes a CSV |
| `scripts/report.py` | turns eval CSVs into a results table |
| `scripts/vla_jepa.sh` | VLA-JEPA training |
| `scripts/so101_vla_jepa_eval.sh` | VLA-JEPA eval |
| `docs/eval_protocol.md` | success rule, seeds, perturbation axes, failure labels |
