# Breakpoint VLA (Cyberwave Builders project)

Source of truth for code and results is the private working repo `~/gitrepos/VLA` (remote `public` → this repo). This repo is the public snapshot; `README.md` here lags behind (Phase 0 only). When the two disagree, `~/gitrepos/VLA/README.md` and `research_progress.md` win.

## What this is

One AgileX PiPER tabletop setup, one small VLA (SmolVLA 450M), measured honestly: where it breaks and what twin-generated data fixes. Two goals: (1) get selected for Cyberwave Builders cohort 3 (free PiPER, kept; prizes secondary), (2) a robot-learning portfolio for Indian robotics / physical-AI roles. Value = reproducible pipeline + trustworthy eval + clear numbers, not a novel model. Pitch: `PROPOSAL.md`. Plan: `README.md`. Log: `research_progress.md`.

## Hardware and constraints

- **GPU:** RTX A4000 16GB (Isaac Sim needs RT cores; A100/H100 are training-only). Phases 0–3 must fit in 16GB; bigger models (π0.5, GR00T, 27B-class VLMs) need a rented 24–80GB card for training.
- **Robot:** AgileX PiPER (6-DOF, parallel gripper, 1.5 kg payload), one fixed RGB-D camera, no wrist camera yet. Demos don't transfer across robots, so sim and real use the same arm. xArm 7 is a possible second embodiment.
- **Time:** whole project is about a couple of months; Cyberwave cohort is 4 weeks.

## Layout (working repo)

- `piper_twin/`: PiPER Isaac Lab asset (`build_asset.sh`), `robot.py`, `stack_env_cfg.py`. Tasks: `IsaacContrib-Stack-Cube-Piper-IK-Rel-Visuomotor` (record), `Isaac-Stack-Cube-Piper-IK-Rel-Visuomotor-Mimic-v0` (generate), `IsaacContrib-Stack-Cube-Piper-Joint-Pos-Visuomotor` (eval). Load with `--external_callback piper_twin.register`.
- `scripts/`: `phase0.sh`, `phase1.sh` (whole pipeline, resumable), `record_scripted.py`, `hdf5_to_lerobot.py`, `train.sh smolvla|act <ds> <seed>`, `serve_policy.py` (openpi websocket), `eval_sim.py` → CSV → `report.py`, `setup_envs.sh`.
- `docs/eval_protocol.md`: fixed task, success rule, seeds, perturbation axes, stage/failure labels. Read it before touching any eval.
- `research_notes/`, `reports/`: literature surveys (hierarchical LLM control, India hiring market, sim-to-real). Large; grep, don't read whole.

## Environments

Two conda envs because LeRobot needs `numpy<2.3` and Isaac Sim 6.1 pins `numpy==2.3.1`: `env_arena` (Isaac Sim 6.1, Isaac Lab 3.0, Arena 0.3.1) runs sim; `env_lerobot` (LeRobot 0.6.1) runs training and the policy server. `bash scripts/setup_envs.sh` rebuilds both. Sim eval talks to the served policy over websocket.

## Rules

- **Reuse before writing.** Use Isaac Lab / LeRobot / Arena scripts as shipped. New code is only glue they lack.
- **Report raw k/n with a Wilson 95% CI.** Compare policies only on shared initial conditions (same `num_envs`, same seeds). 44/50 vs 40/50 is not a difference.
- **Pick checkpoints by val rollouts (seed base 1000), report on test (base 0).** Never by loss, never by test.
- **State a decision before the run** (e.g. `exec_steps=20` for Phase 2 was fixed up front).
- **One change per comparison**, with a same-budget control.
- Sim eval success reads the `success` term, not `terminated`.
- Real runs: 50 episodes for baseline/final, 20 per perturbation; say plainly that 20 eps is about ±20 points.
- Every phase ends with a number in the README status table plus a GIF.
- Long jobs (training, Mimic, evals) take hours; run in tmux and notify when done.

## Current state (2026-11-05, from the working repo)

| Phase | State | Result |
|---|---|---|
| 0 | done | SmolVLA LIBERO 258/400 (64.5%); Franka Mimic yield 35–46% |
| 1 | done | PiPER twin, 1,000 Mimic demos, SmolVLA 50k steps, `exec_steps=20`: 52/100 (42–62%); ACT 41/100 (32–51%) |
| 2 | next | Data scaling 10/100/1,000 demos × SmolVLA/ACT, ≥50k steps for SmolVLA |
| 3 | not started | Failure analysis (perception / grounding / control) + one targeted fix |
| B | applied 2026-10-18 | Cyberwave Builders "Breakpoint" on the real PiPER |

Main Phase 1 failure: first cube grasped but not placed on the stack; placement error is along the camera depth axis.

## Gotchas

- Isaac Lab 3 has no `--headless` / `--enable_cameras`; `annotate_demos.py` and `replay_demos.py` need `--experience <IsaacLab>/apps/isaaclab.python.headless.rendering.kit`.
- `smolvla_base` declares `camera1..3`; training needs `--rename_map` from `table_cam` to `camera1`.
- A Mimic config inheriting both the robot env and Franka's Mimic config must redeclare `observations`.
- First Isaac Sim launch asks for the Omniverse EULA (`OMNI_KIT_ACCEPT_EULA=YES`).
- `exec_steps`: 5 hurts badly, 20 is best for SmolVLA and ACT, full chunk is worse.

## Decision 2026-11-05: Track B stretch 2 is an agent-harness contender

Replaces the F2G-Pose + IK modular contender. One SAM 3 + depth + validated-IK stack (tools after Luma AI's ZAP, `2610.35817v3.pdf` in this repo: `move_to`, `set_gripper`, `change_query`, `done`) with three decision-makers: scripted, frontier VLM agent, small local VLM. Same protocol and perturbation sweep as SmolVLA. Sim first, one-week time-box. F2G-Pose is now only an optional perception backend for everyday objects. ZAP's RL training is out of scope (does not fit 16GB; small-VLM RL is a Phase 4 item on a rented card). Analysis: `docs/zap_vlm_agent_research.md`; edits live in `~/gitrepos/VLA` (`README.md`, `PROPOSAL.md`, `research_progress.md`).
