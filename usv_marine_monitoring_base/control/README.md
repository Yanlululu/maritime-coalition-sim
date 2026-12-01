# Continuous fusion-control interfaces

`FusionController.act(world)` returns one normalized port/starboard command for every vessel, including idle vessels. Only `World.step` changes physical state. The environment applies its common safety filter to all baseline methods.

```python
from control.controller import FusionController

controller = FusionController(checkpoint="runs/fusion-seed41/lower.pt", baseline="ARBoids")
while not world.done:
    world.step(controller.act(world))
```

Supported names are `Boids`, `SAC`, `ARBoids`, and `ArrivalCost+Fusion`. Boids sets the mixture to zero. The named SAC baseline requires an independently trained `policy_mode=sac` checkpoint and fixes the mixture to one; ARBoids uses a `policy_mode=fusion` checkpoint and the learned Adapter. Loading a fusion checkpoint as the named SAC baseline is rejected. Every learned baseline requires a checkpoint. `training=True, actor=...` is the explicit exception for an in-memory network being trained or tested.

`world.set_coalition_config(pi, lambdas, target_id)` assigns slots and fusion weights. `pi[k]` is the slot assigned to the kth vessel in the sorted coalition; `lambdas[k]` is that same vessel's mixture weight. `None` uses the Adapter. A fixed vector overrides the Adapter for fusion baselines. Boids and SAC retain their named zero/one endpoints. Configuration changes never modify position, heading, velocity or physical time.

The Boids field contains separate inverse-square separation, velocity alignment, centroid cohesion, and moving-ring guidance. Radial and tangential feedback approach an assigned target-relative slot without prescribing a chord through the target. The dynamics-aware surge/yaw servo uses the standard foundation Fossen coefficients; large heading errors reduce forward speed. This is a declared task-specific thrust mapping, not a claim that the original ARBoids unit-vector thrust mapping was unchanged.

`ArrivalCost+Fusion` solves the geometric ETA assignment with Hungarian matching once per configuration period. A small improvement threshold avoids assignment chatter. ETA is used only for ranking slots, never for moving the physical clock. Previous matching and its update time are kept in the World snapshot.

## Networks and learning

`sac.py` retains the complete MOE/Decision/Adapter/twin-Q backbone: independent self/Boids branches, masked mean neighbor embedding, a 640→512→512 Decision network, two-dimensional squashed Gaussian actions, an action-conditioned Adapter mean head, and independent critics with 768→512→512→1 layers and joint `(a_DRL_left,a_DRL_right,theta)` encoding. New observation dimensions are 27 ego/features, up to five 7-dimensional neighbors, five mask entries, and two Boids actions: 69 packed values per vessel.

Version 1.1 repairs the Adapter's sampling and entropy objective. Its existing mean head is augmented by one learned scalar `adapter_log_std`: `theta=(tanh(z_A)+1)/2`, with `z_A` Gaussian conditional on the state and sampled Decision action. Each vessel receives an independent reparameterized sample. Behavior, Actor optimization and Bellman targets use the same distribution. Its exact log density includes `log[0.5*(1-tanh(z_A)^2)]`; the joint log density is the Decision term plus the conditional Adapter term. Separate learned temperatures regulate the two components, with default entropy targets −2.0 and −0.5. Deterministic evaluation transforms the latent means. There is no fixed mixture or clamp to an acceptance interval.

The original deterministic Adapter plus externally added, batch-shared noise is retained only for explicit legacy checkpoint loading. The `theta_noise` key selects that legacy noise behavior; it does not switch v2 away from its conditional Gaussian. This is a documented training-consistency repair of the preserved architecture, not a claim of unchanged original-paper numerical behavior. See `docs/LOWER_MAPPING.md` for the full module mapping and audit boundaries.

```bash
# Small real learning/serialization diagnostic, not a performance experiment.
python -m control.train --out runs/control-smoke --steps 48 --warmup 8 \
  --batch-size 16 --capacity 256 --threads 1 --workers 1 --validation-every 0

# Stored v1.1 experiment configurations; schedule resources before launching.
python -m control.train --config configs/foundation_v11_fusion.json \
  --out runs/fusion-seed41 --seed 41
python -m control.train --config configs/foundation_v11_sac.json \
  --out runs/sac-seed41 --seed 41

# Resume a full v2 training checkpoint, retaining its recorded curriculum.
python -m control.train --out runs/fusion-seed41 \
  --resume runs/fusion-seed41/lower.pt --steps 200000
```

The trainer cycles 3–6-vessel single coalitions and six-vessel/two-target episodes with idle vessels and real post-completion reassignment. Target modes cover linear, circle, sine, APF and bearing response. Training difficulty randomly includes low, medium and high by default. A four-stage curriculum changes the environment's `L_agi`; target dynamics combine it with each scene's `agility` without repeatedly modifying the stored capability parameters. Training excludes both reserved dev and eval seeds. The default 60-case validation grid covers all five motion modes, four coalition sizes and three difficulty levels on separate dev seeds. Repeat the stored configurations with independent seeds 41, 73 and 109 for the three-seed comparison.

By default eight persistent worker processes own their physics worlds. Each uses one numerical thread; the parent batches every worker's observations for one GPU Actor inference and performs all SAC updates on that device. `steps` counts actual World.step calls summed across workers, not process rounds or vessel rows. `update_every` retains that same unit. `--workers 1` uses the sequential collector. The worker count and learner threads are explicit so the caller can stay within its measured CPU/memory allocation.

`policy_mode=sac` fixes theta to one in behavior, replay generation, target-Q actions and Actor-Q actions. The Adapter layers are retained but receive no update from this ablation, and no Adapter entropy or temperature enters its objective. Optional Boids imitation trains the Decision branch before genuine SAC in either mode; imitation interactions and updates remain separately labelled. The stored configuration records the actual initialization and learning settings. Adapter-specific settings (`initial_adapter_log_std`, `initial_adapter_alpha`, `adapter_target_entropy`) and `decision_target_entropy` are supplied through the JSON/YAML configuration.

Current checkpoints use `marine-foundation-sac-v2` and record `conditional-squashed-gaussian-v2` plus the Actor constructor metadata. `lower.pt` contains the full networks, optimizers, both temperature states for fusion, RNG states and optionally replay. Validation checkpoints, `best.pt` and `stable_best.pt` are marked `inference_only` and cannot be used to resume training. `load_actor` also accepts foundation-v1 checkpoints through an explicit `legacy-deterministic-v1` path for historical comparison; training refuses silent v1→v2 continuation, policy-mode mismatches or changed entropy objectives. Original upstream weights require their original interface or an explicit diagnostic mapping.

Each validation preserves `checkpoints/validation_<step>.pt`. `best.pt` selects only final-curriculum candidates, ranked by success rate, fewer collisions, then shorter successful completion time. `stable_best.pt` is created only from a window satisfying the empirical plateau criterion; `selection.json` records that evidence. The criterion uses the configured window of final-curriculum points, a success floor, collision ceiling, success-rate span, relative mean-return span and relative completion-time span. These thresholds are empirical stability checks, not mathematical convergence claims. Budget termination is explicitly `budget_exhausted`; `--early-stop-plateau` stops only when the criterion passes and records `empirical_plateau_criterion` instead.

`train.jsonl`, `validation.jsonl`, `config.json` and `summary.json` record actual execution, including `policy_mode`, physical workers and updates. Training diagnostics include both entropies and temperatures, Adapter/Decision gradient norms, sampled mixture variation and deterministic state-dependent mixture variation. Resuming a full checkpoint restores saved replay/optimizers/RNGs, preserves the recorded curriculum schedule and starts fresh physical episodes; it is not bitwise continuation of an interrupted active world.

The execution kernel in `env/dynamics.py` is the corrected Fossen model described in `docs/LOWER_MAPPING.md`. Its mass/drag/thruster parameters derive from ARBoids WAMV, but its Coriolis, velocity-frame and current semantics are explicitly revised. The historical `source_check.py` imports `marine.*`; its old equal-weight and dynamics results do not establish equivalence for the current physical kernel or v2 policy distribution. Current safety prediction uses the same hull and target integrators, including batched reactive targets, and remains an empirical filter rather than a formal safety guarantee.

## Candidate rollouts and future extensions

```python
from control.matching import top_k_matchings
from control.rollout import RolloutCost

snapshot = world.save_state()
candidates = top_k_matchings(world, target_id=0, k=6)
result = RolloutCost(world, controller).rollout_cost(
    snapshot, candidates[0]["pi"], [0.3] * len(world._crews[0]),
    horizon_H=15.0, target_id=0,
)
```

Candidate ranking combines geometric ETA and segment-crossing features, includes the previous assignment, and includes the two-opt neighborhood. Hypothetical segments are ranking features only; actual candidates are executed through the controller and full World physics. `RolloutCost` freezes configuration updates for the requested horizon and restores the caller's complete World/controller state even on errors. Its labels contain measured elapsed time, physical steps, final state, feasibility and costs for approach, coverage, hold and safety. The scalar cost is a declared weighted training label, not an estimated completion time or success probability.

`AbstractFutureCostEstimator` and `CEMPlanner` are unimplemented extension points. Neither is called by the delivered baselines.

Current controller and distribution checks:

```bash
python -m pytest tests/test_control_contract.py tests/test_v11_fusion.py \
  tests/test_v11_predictive_safety.py tests/test_v11_batched_targets.py
```
