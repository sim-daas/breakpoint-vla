# VLM-as-agent for manipulation (ZAP, GPT-6 Astra): does it fit this project?

Written 2026-11-05. Primary source: `2610.35817v3.pdf` in the repo root (Luma AI, "Pretraining Knows What, Simulation Teaches How", CoRL 2026 LBR, posted 2026-11-03). Everything marked *(agent-reported)* comes from web-search subagents reading project pages and abstracts; treat it as unverified until the page is read directly.

## Verdict

1. **Do not replace the SmolVLA/ACT pipeline.** Add a VLM-agent contender next to it, in the slot that Track B stretch 2 (F2G-Pose + IK) already holds. Same protocol, same perturbation sweep, one more row per table.
2. **Do not try to reproduce ZAP's training.** 27B GRPO with 127k-token multi-image contexts is not feasible on an RTX A4000, no code or weights are released, and a 9B LoRA already needs ~22 GB.
3. **The inference-side harness is feasible and cheap**: SAM 3.x + depth + IK + a validating controller, driven by a frontier API model, then by a small local VLM. It reuses things we already planned (RGB-D camera, IK in the twin, eval CSV and stage labels).
4. **Angle quality is mixed, and the honest framing matters.** For Cyberwave, a measured "VLA vs modular vs VLM-agent, where does each break" is distinctive; "an LLM drives the arm" alone is not (about 15 of 53 Discord intros were LLM assistants). For hiring, evidence in India is VLA-centric, so the agent track is an add-on, not a pivot.

## What ZAP actually is (verified in the PDF)

It is not a VLM emitting joint actions like a VLA. It is a **multi-turn tool-calling agent** on top of a perception + controller stack, identical in sim and on hardware.

**Tools (five):** `move_to`, `set_gripper`, `change_query`, `update_todo`, `done`. No grasp macros or primitives; the authors say macros "raise the floor but also cap the ceiling" (App. A).

**Action output, verbatim from the real-robot episode (App. B, "pick up both blocks", 9 turns, 72.8 s, 4 robot actions, 118,985 input / 1,920 output tokens):**

```
change_query(queries=["plain wooden block", "white block with letter A"])
update_todo(items=["Pick both blocks: plain at ~<0.412,0.200>, top_z0.011; A at ~<0.394,-0.237>, top_z0.025.", "Use left for plain, right for A. ..."])
move_to(left: x=0.412, y=0.2, z=0.12, slot_yaw=180, tilt=0; right: x=0.394, y=-0.237, z=0.12, slot_yaw=180, tilt=0)
move_to(left: x=0.412, y=0.2, z=0.003, slot_yaw=180, tilt=0; right: x=0.394, y=-0.237, z=0.01, slot_yaw=180, tilt=0)
set_gripper(left: opening=0; right: opening=0)
done(outcome="success", summary="Both blocks have been picked up. ...")
```

- `move_to`: absolute tool-centre-point position in metres in one world frame shared by both arms and by perception, so a measured centroid is used directly as a target. Naming both arms gives one synchronised motion.
- Orientation is three angles, not Euler or quaternion: slot yaw ψ (jaw-slot heading), tilt τ (0° top-down, 90° horizontal), tilt direction φ (compass direction of the fingertips). Chosen because they map to what decides a grasp and avoid the Euler singularity on horizontal tools.
- `set_gripper`: jaw opening 0 (closed) to 1 (open).

**Observation each turn:** one downscaled RGB image per camera (overhead + one per wrist), overlaid with SAM 3.1 masks and numbered boxes; per-object 3D centroid, height and principal axes from calibrated depth; measured tool pose and jaw opening per arm; remaining step budget. Perception runs asynchronously in the background and the model steers it with `change_query`. Detections are not fused across cameras; the model decides which refer to the same object.

**Execution:** each `move_to` is validated against robot limits (tilt range, workspace bounds). An invalid call is refused with a reason, not clipped. A valid call becomes a straight-line Cartesian path with dense IK; the controller refuses it if the joint path cannot be validated. Result per arm: `reached`, `short`, `incomplete`, `not attempted` or `unknown`, plus position and orientation error (e.g. "position error ≤1 mm, orientation error <0.2°, inter-arm skew 15 ms"). Gripper stall width is reported ("jaws stopped at 50.0 mm"), which the model uses to verify a grasp. Embodiment-specific data (joint limits, cameras, workspace) is a declarative description, so swapping robot means swapping that file and the low-level backend.

**Training:** 40 simple sim tasks in Isaac Sim (pick/place, stacking, reorientation). GRPO warm-up and prefix-tree search to find successes, SFT on 3.9k self-generated traces, then long GRPO. 2 groups × 8 rollouts × 40 tasks = 640 episodes per batch, LoRA rank 64, up to 50 turns, max sequence 127k tokens, asynchronous prime-rl-style. Dense reward ladder (approach ≤0.2, grasp 0.2, lift ≤0.55, transport ≤0.9, success 5.0, minus a length penalty); penalties for turns with no tool call or an invalid motion (error rates 4% and 34% fell to 0% and 3%).

**What training changed:** motion calls correct 36% → 85% (base Qwen 3.6 27B: 32% physically impossible, 15% misdirected, 16% pointless). Task understanding was already fine (95% correct plan). Base model RoboLab-120 8.3%, ZAP 74.0%.

## What the GPT-6 Astra tests used

The headline "Astra 96.7%" is **Astra run inside ZAP's own harness**, at reasoning level max. In the Robocurve harness the same model scored 36.7% (11/30) on the same real tasks. Astra tests elsewhere used much barer interfaces and scored far lower:

| Test | Observation | Action output | Result |
|---|---|---|---|
| **ZAP paper** (verified) | RGB per camera + SAM masks + 3D centroids/axes from depth + tool pose + jaw width | `move_to` absolute EEF pose (x,y,z,ψ,τ,φ) + `set_gripper`; validated; straight-line IK; outcome report | 29/30 real (96.7%, CI 83–99); 397 s, 19.4 turns, $4.87 per task; RoboLab-120 bimanual 72.2% |
| **ZAP-trained Qwen 27B** (verified) | same | same | 29/30 real; 146 s, 21.9 turns, 6.2 s/turn, $0.29 (one B300 at $7.10/h, inference only); 74.0% sim |
| **NVIDIA "Astranomy"** *(agent-reported, report 2026-10-14, 40% of text unread)* | 3 RGB views at 384×216 + proprioception; **no depth, no segmentation** | Direct: one call `emit_eef_actions` with 3–15 absolute 8-D EEF actions `[x,y,z,qw,qx,qy,qz,gripper]`; Agentic: persistent Codex session, `execute_eef_target` | RoboLab-120 (Franka, sim): Direct 66.3%, Agentic 74.8%, π0.5 28.0%; ~13–19 s per call, 15 Hz control with sim paused during inference; Direct ≈ $1.96, Agentic ≈ $36 per episode (page ambiguous) |
| **RoboDojo** (arXiv 2609.24170, abstract only) *(agent-reported)* | not read | not read | 22.5% over 42 tasks, 2,100 trials; good on semantic tasks, poor on precision, dynamic control, bimanual |
| **cookiegg pilot** *(agent-reported)* | 3 RGB views, task text, robot state; no depth | per decision: arm, target EE location, wrist orientation, gripper closure, duration; pixel→3D by ray intersecting an estimated contact-height plane; CuRobo IK | 11/60 (18.3%); plans were sensible, failures at contact and far grasps |
| **Hybrid with π0.5** *(agent-reported, 36kr)* | | Astra accepts the first 1–15 steps of π0.5's 50 candidates or issues 1–5 end-pose corrections (modified 14.4% of steps) | RoboDojo 10 tasks: Astra alone 13/50, hybrid 24/50 |

**Reading across them:** the same frontier model ranges from ~20% to ~97% depending on the interface. The gap tracks how much geometry the harness hands the model (3D centroids from depth, a grasp-oriented orientation parametrisation, validation with reasons, outcome reports) far more than model size. ZAP's own base model goes 16.7% → 96.7% real once trained, but the harness is held constant.

## What the evidence does and does not support

- **n is small.** Real results are 10 tasks × 3 trials per model. 29/30 vs 29/30 is a tie at a ceiling; the 95% CI is 83–99%.
- **The tweet drops qualifiers:** "97% on par with Astra" is "in our harness"; the "3×/17×" figures exclude training cost (GRPO on a 27B model) and compare local B300 serving with an API at max reasoning.
- **The "does things nothing like training" results are single qualitative episodes** (test tube, mid-air handoff, tic-tac-toe X, chess mate-in-one). No success rates are given for them.
- **Sim eval is the same simulator family and harness as training.** The 40 training tasks do not overlap RoboLab-120, but the robot, cameras, controller and perception are shared. The real tasks were recreated from the RoboLab-120 list.
- **All tasks are quasi-static, slow (~6 s per turn) and not contact-rich.** Astra's own failure reports (Astranomy, RoboDojo) say the same weaknesses: precision, reactivity, dynamic control.
- **Single lab, two days old, no code, no weights, no independent replication found.** Project page links only third-party tools.
- **Pretrained-knows-what is partly the harness's SAM + depth.** "Understanding" is easier when perception tools return metric object positions.

## Feasibility on our hardware (RTX A4000 16 GB, PiPER, one fixed RGB-D camera)

| Piece | Verdict | Notes |
|---|---|---|
| Reproduce ZAP training (27B) | **No** | Unsloth LoRA bf16 figures *(agent-reported)*: 27B ≈ 56 GB, 9B ≈ 22 GB, 4B ≈ 10 GB. Plus 127k-token contexts, 640 episodes per batch, async trainer. Rollouts need Isaac Sim, which needs RT cores (not A100/H100), so trainer and simulator would sit on different machines. Unsloth GRPO for Qwen3.5 reportedly works only without vLLM *(agent-reported, may be outdated)*. |
| Small-model sim RL | **Post-cohort, stretch** | Qwen3.5 4B/2B are the only sizes that fit locally; no evidence yet that they work in this harness. World Action Agent (2609.29964) fine-tuned Qwen3.5-9B on harness traces, 1.7% → 43.3% OOD in sim *(agent-reported)*. Guava-Agent-4B distilled from a frontier teacher *(agent-reported)*. |
| Harness with a frontier API model | **Yes** | No training. Cost: ZAP-style episodes are ~120k input tokens per 9 turns, so ~1–3 episodes' worth of tokens per dollar at current API prices (check pricing). 50 real episodes at 2–6 min each is a few hours of robot time. |
| Harness with a local small VLM | **Yes for inference** | 9B 4-bit ≈ 6 GB, SAM 3 is 848M parameters; both fit together. Expect the base-model result (ZAP: 8–17%) unless fine-tuned. |
| Perception: SAM 3.x + depth | **Yes** | SAM licence is gated, not Apache. D435-class depth is already in the proposal's hardware ask. Needs hand-eye calibration and a depth channel in the twin camera (currently 240×320 RGB only). |
| Controller: validate + straight-line IK + outcome report | **Yes** | Isaac Lab IK already works in the twin (~1 mm tracking); PiPER real driver goes through Cyberwave. Real work is the validation rules and outcome reports. |
| Grasp verification without wrist cameras | **Gap** | ZAP's episodes verify grasps with wrist views and jaw stall width. We have one fixed camera. Gripper width feedback from the PiPER driver is unconfirmed; a cheap USB wrist camera is a possible addition (hardware ask). |
| 6-DOF PiPER vs YAM/Franka | **OK** | Same DOF as YAM; top-down grasps fine; limited reach (≈0.6 m) and orientation workspace need workspace validation. ZAP also transferred to a 7-DOF Franka in sim. |

## Fit with the current plan

- **Phase 1 failure is a precision/depth problem** (first cube grasped, not placed; error along the camera depth axis). A depth-fed harness attacks exactly that; the scripted waypoint controller already gets 10/10 in sim with privileged state, so the interesting row is the harness with *perceived* poses.
- **Phase 3's language-conditioned multi-object variant is where VLAs are weakest and agents strongest.** ZAP reports MolmoAct2 fails "behind the bowl" and "exactly three" while ZAP's language understanding comes from pretraining. This makes the swapped-instruction axis the sharpest comparison.
- **Stretch 2 (F2G-Pose + IK) and the harness share a stack.** Put `perception → pose → IK controller` behind a tool interface and the decision-maker becomes pluggable: scripted, frontier API, small VLM, or (separately) SmolVLA.

## Recommendation

1. Keep Breakpoint as the core. Do not renegotiate with Cyberwave before selection; the proposal can change afterwards.
2. Redefine stretch 2 as a "harness contender" with three decision-makers over one perception+IK stack: (a) scripted from perceived poses, (b) frontier API agent, (c) optional local 9B. Report them in the same k/n + Wilson tables, and predict failures before the runs (as the proposal already does for F2G-Pose).
3. Sim first: add depth to the twin camera, build the five-tool interface (copy ZAP's names and orientation parametrisation), run the cube-stacking and the language-conditioned variants in the twin through the existing eval CSV and stage labels. A week of work if SAM 3 runs; abort if not.
4. Park small-VLM RL as a Phase 4 menu item, on a rented GPU, only after Phase 3 ships.
5. Do not describe the work as a ZAP reproduction. Describe it as "VLA vs modular vs VLM-agent under one protocol".

## Unverified / open

- Whether ZAP code or weights will appear (none on the project page 2026-11-05).
- Cyberwave judging criteria (unpublished), cohort 3 dates and deadline, whether hardware is kept. Cohort 2 featured projects: Pickerbot Advanced (SO-101 + VLA), Rocky (conversational rover), Imperfect Form; no MCP-agent-drives-arm project found. Cyberwave docs mention Python SDK, CLI, REST, MQTT, MCP and a built-in agent; "AI agents plan; your models and controllers decide".
- PiPER gripper width feedback and wrist-camera availability.
- Astranomy failure-mode section (offset 100,000) and the RoboDojo full text were not read. Robocurve's own pipeline was not found (the URL cited in the ZAP paper did not resolve).
- India hiring evidence is from search snippets (Noetix, NeoCambrian, iHub): VLA-centric, no listing confirmed open.
