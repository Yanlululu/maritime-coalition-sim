# v1.2 continuous-control interfaces

`FusionController.act(world)` returns bounded twin-thruster commands for every real vessel. Only `World.step` advances physical state. All methods share the environment's short reactive safety projection; the controller must handle longer-range approaches and crossing traffic.

`Boids`, `SAC`, `ARBoids`, and `ArrivalCost+Fusion` are distinct named methods. A learned controller requires a real checkpoint, except the explicit `training=True, actor=...` path. Pure SAC requires its separately trained role; a fusion actor cannot be relabeled as SAC.

## Physical-only SAC

`observe(world, mode="sac")` (alias `"pure"`) uses the independent `marine-physical-sac-v1` contract. It does not import/call the Boids field routine, read reference slots or role assignments, or expose desired forces, desired headings, teacher actions, separation/alignment/cohesion forces. Its 67 packed values contain:

- 19 measured ego/task values: target relative position and velocity, own surge/sway/yaw rate, observed target velocity, actual range/bearing, coverage, hold, participation, nearest obstacle ranges, crew size and remaining time fraction.
- 8 measured nearest-obstacle context values: relative position and velocity of the nearest other hull and nearest still-active target.
- Five padded 7-value teammate relative-state rows and their five validity masks.

The full MOE topology remains 256 ego + 256 physical context + 128 mean-neighbor features. Decision remains 640→512→512 with two squashed Gaussian actuator outputs. Each full critic remains 768→512→512→1, with a 128-value embedding of the two physical actions. Adapter layers are retained but bypassed and receive no pure-SAC update. No rule action is computed to manufacture a logging placeholder: `action_details()["boids"]` is `None` for SAC. The executed raw action is exactly Decision output; mathematical actuator saturation and the common safety projection still apply.

Pure SAC requires `imitation_steps=imitation_updates=bc_updates=0`. Nonzero teacher collection or supervised updates are rejected. Initial validation is the random-initialized policy before its first RL update. No BC or teacher loss is used during pure-SAC training. The task reward is shared geometric coverage/hold/safety feedback, with no unobserved assigned-slot error.

## Adaptive fusion and roles

New fusion training uses `marine-fusion-external-context-v5`: 27 ego/guidance values, two Boids actuator values, eight observed external-obstacle position/velocity values, five 7-value teammate rows and five masks, totaling 77. The external context selects the nearest hull outside the current coalition and the nearest unfinished target other than its assigned target; an absent entity contributes zeros. It supplies no future target model, and does not represent all secondary external threats. The full MOE/Decision/action-conditioned Adapter/joint-action twin-Q structure is retained. The conditional Gaussian Adapter uses `lambda=(tanh(z)+1)/2` with the exact half-range Jacobian and a separate entropy temperature. Behavior samples, Actor optimization and Bellman backups share the same joint distribution. Deterministic execution transforms the conditional latent mean. There is no acceptance-band clamp or fixed learned lambda.

Explicit legacy contracts remain readable: `marine-fusion-role-v3` has 69 values; `marine-fusion-physical-context-v4` has 77 but may select its own teammates or assigned target again. No checkpoint is silently padded or assigned the newer semantics. The pure-SAC 67-value contract remains unchanged.

Role 0 is in front of the target along its instantaneous observed velocity; near zero speed uses observed target heading. Roles proceed clockwise. `pi[k]` maps the kth member in the current coalition-member order to a role. Input `lambdas[k]` belongs to that member, not the role. `None` selects the autonomous Adapter. Boids and pure SAC remain their zero/one endpoints.

`controller.coalition_config(world, target_id)` and `action_details()["role_maps"]` expose `member_ids`, `pi`, `role_to_member_index`, `role_to_member_id`, `lambdas_member`, and `lambdas_role`. The latter uses actual executed pre-safety fusion weights. Configuration changes never move physical state or time. Confirmed targets leave every control obstacle/observation set.

ArrivalCost+Fusion uses the declared ETA/Hungarian assignment once per configuration period. It does not substitute ETA for real elapsed time. `top_k_matchings` ranks true permutations by geometric ETA and crossing count, retaining the previous assignment and, when K≥2, a prior pair-swap neighbor. Every candidate contains explicit role maps. These candidate rankings are neither physical forecasts nor a future learned optimizer.

## Frozen-library training and evidence

Main training requires already frozen train/dev/eval manifests. `--train-library` supplies immutable initial cases. The ordinary collector uses the 400 single-target scenes; explicitly configured `mission_training=true` adds real event-driven multi-target worlds, with separate single/multi World-step and Replay-insertion counts. Only active assigned vessels enter the learned-policy Replay; IDLE safety control is not mislabeled as the actor's action. `--dev-library` supplies a fixed size-interleaved development subset selected before training. Only the eval manifest identity/time is read by training; no eval scenes or outcomes are used. File hashes are verified and logged. Natural scene deadlines/horizons are retained; only the explicitly recorded training `L_agi` curriculum varies, ending exactly at 1. Validation always uses 1. Generated cases require `experiment_role="pilot"` and separate calibration seeds.

```bash
# Three independent seeds for each role; schedule resources before launching.
python -X utf8 scripts/train_foundation.py \
  --train-library data/benchmarks_v12/train --dev-library data/benchmarks_v12/dev \
  --out results/v12/main_training --device cpu --workers 4 --threads 2

# Optional bounded GPU allocation, after checking other jobs' headroom.
python -X utf8 scripts/train_foundation.py \
  --train-library data/benchmarks_v12/train --dev-library data/benchmarks_v12/dev \
  --out results/v12/main_training --device cuda:0 --cuda-memory-fraction .12 \
  --workers 4 --threads 1
```

The driver runs one learner at a time. Worker counts and threads are explicit. The CUDA allocator cap is applied before model/optimizer allocation; it does not reserve memory or guarantee that other processes will leave sufficient capacity.

Every log distinguishes BC interactions/updates from real RL environment steps and SAC updates. The fusion role may use explicitly recorded Decision-only BC before RL; the pure role may not. `initial_validation.initialization_phase` records whether step zero is random or after BC. `rl_phase_start` records the transition. Active-vessel lambda samples produce both joint episode standard deviation and per-member temporal standard deviations, preventing between-member differences from being mislabeled temporal adaptation.

`best.pt` and `stable_best.pt` selection uses development evidence only. The fixed five-point empirical plateau checks success/collision levels, variation of success, return and successful completion time, and minimum real RL steps/updates. It never enforces a desired eval ranking or clips a policy into a performance band. Budget exhaustion and empirical stability are separate outcomes; neither is mathematical convergence.

An explicitly preregistered observer run may instead select its **final** five-Actor parameter mean. It preserves raw SAC curves and adds genuine closed-loop measurements of each derived policy. The release path verifies the original completed budget, unchanged plateau thresholds, all measured development episodes, five consecutive source tensors, exact float64-mean-to-float32 arithmetic and unchanged non-Actor metadata. It never renames this policy `stable_best.pt`, smooths outcome curves, falls back to a better intermediate window, or converts a raw-policy plateau failure into a raw-policy PASS. The selected path is recorded in `main_checkpoint_manifest.json`. A direct observer launcher may attach a separately dated driver receipt with `scripts/register_observer_run.py`; this requires an already preserved initial checkpoint, immutable origin, earlier protocol and exact request bytes, and states explicitly that the supplementary receipt was not written at launch.

## Checkpoints, counterfactual rollout and checks

`marine-foundation-sac-v3` records role-specific observation dimensions, semantic schema, target-motion role frame and Actor constructor metadata. `lower.pt` contains the full learner/optimizer/temperature/RNG state and configured replay. Validation/selection snapshots are marked `inference_only` and cannot resume training. Historical v1/v2 weights are rejected; their original tagged checkout remains the honest historical execution environment. No shape padding or implicit conversion is provided.

`controller.frozen_configuration(target_id=j)` freezes only the main coalition's selected configuration during a counterfactual rollout. Other coalitions continue the same frozen controller's normal feedback and periodic configuration updates. Calling it without a target retains the explicit all-coalition freeze behavior. World/controller snapshots restore both physical and configuration state. No Transformer, CEM, Set Transformer or future custom ALNS model is implemented here.

```bash
python -X utf8 -m pytest tests/test_v12_control.py -q
```

These ten tests cover runtime feature purity, BC rejection and real pure-SAC updates, exited targets, unconstrained Adapter learning, role/frame/inverse maps and candidate retention, scoped freezing, temporal lambda statistics, frozen-library use, real short training/checkpoint reload, and legacy/cross-role rejection. They are contract checks, not performance or convergence experiments.
