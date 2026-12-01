# Continuous fusion-control interfaces

`FusionController.act(world)` returns one normalized port/starboard command for every vessel, including idle vessels. Only `World.step` changes physical state. The environment applies its common safety filter to all baseline methods.

```python
from control.controller import FusionController

controller = FusionController(checkpoint="runs/seed41/lower.pt", baseline="ARBoids")
while not world.done:
    world.step(controller.act(world))
```

Supported names are `Boids`, `SAC`, `ARBoids`, and `ArrivalCost+Fusion`. Boids sets the mixture to zero. The named SAC baseline requires an independently trained `policy_mode=sac` checkpoint and fixes the mixture to one; ARBoids uses a `policy_mode=fusion` checkpoint and the learned Adapter. Loading a fusion checkpoint as the named SAC baseline is rejected. Every learned baseline requires a checkpoint. `training=True, actor=...` is the explicit exception for an in-memory network being trained or tested.

`world.set_coalition_config(pi, lambdas, target_id)` assigns slots and fusion weights. `pi[k]` is the slot assigned to the kth vessel in the sorted coalition; `lambdas[k]` is that same vessel's mixture weight. `None` uses the Adapter. A fixed vector overrides the Adapter for fusion baselines. Boids and SAC retain their named zero/one endpoints. Configuration changes never modify position, heading, velocity or physical time.

The Boids field contains separate inverse-square separation, velocity alignment, centroid cohesion, and moving-ring guidance. Radial and tangential feedback approach an assigned target-relative slot without prescribing a chord through the target. The dynamics-aware surge/yaw servo uses the standard foundation Fossen coefficients; large heading errors reduce forward speed. This is a declared task-specific thrust mapping, not a claim that the original ARBoids unit-vector thrust mapping was unchanged.

`ArrivalCost+Fusion` solves the geometric ETA assignment with Hungarian matching once per configuration period. A small improvement threshold avoids assignment chatter. ETA is used only for ranking slots, never for moving the physical clock. Previous matching and its update time are kept in the World snapshot.

## Networks and learning

`sac.py` retains ARBoids' complete architecture: masked mean neighbor embedding, independent self/Boids branches, 640→512→512 Decision backbone, two-dimensional squashed Gaussian, action-conditioned Adapter, and independent twin critics with 768→512→512→1 layers and joint `(a_DRL_left,a_DRL_right,theta)` encoding. SAC uses real replay, reparameterization, corrected tanh log density, entropy adaptation and target-network updates. New observation dimensions are 27 ego/features, up to five 7-dimensional neighbors, five mask entries, and two Boids actions: 69 packed values per vessel.

```bash
# Small real learning/serialization diagnostic, not a performance experiment.
python -m control.train --out runs/control-smoke --steps 48 --warmup 8 \
  --batch-size 16 --capacity 256 --threads 1 --workers 1 --validation-every 0

# Example long run; compute resources must be scheduled by the caller.
python -m control.train --out runs/seed41 --seed 41 --steps 200000 \
  --device cuda:0 --threads 2 --workers 8 --worlds 8 --batch-size 256 --validation-every 10000

# Optional explicitly labelled Boids imitation before genuine SAC.
python -m control.train --out runs/seed42 --seed 42 --steps 200000 \
  --device cuda:0 --imitation-steps 2000 --imitation-updates 1000

# Independently optimize the pure SAC baseline, with the same full network.
python -m control.train --out runs/sac-seed41 --seed 41 --steps 200000 \
  --device cuda:0 --policy-mode sac --workers 8 --worlds 8 \
  --initial-alpha 0.1 --initial-log-std -1.5

python -m control.train --out runs/seed41 --resume runs/seed41/lower.pt --steps 300000
```

The trainer cycles 3–6-vessel single coalitions and six-vessel/two-target episodes with idle vessels and real post-completion reassignment. Target modes cover linear, circle, sine, APF and bearing response. Training difficulty randomly includes low, medium and high by default. A four-stage curriculum changes the environment's `L_agi` only; target capability fields are not scaled twice. Reserved evaluation seeds are excluded. The default 60-case validation grid covers all five motion modes, four coalition sizes and three difficulty levels on separate validation seeds.

By default eight persistent worker processes own their physics worlds. Each uses one numerical thread; the parent batches every worker's observations for one GPU Actor inference and performs all SAC updates on that device. `steps` counts actual World.step calls summed across workers, not process rounds or vessel rows. `update_every` retains that same unit. `--workers 1` uses the sequential collector. The worker count and learner threads are explicit so the caller can stay within its measured CPU/memory allocation.

`policy_mode=sac` fixes theta to one in behavior, replay generation, target-Q actions and Actor-Q actions. The Adapter layers are retained but do not affect this ablation. Its temperature target is −2 for the two stochastic controls; fusion retains the original −3 target. Optional imitation initializes the Decision branch in either mode and is still followed by independent genuine SAC training. Initial temperature and log standard deviation are explicit hyperparameters; defaults remain 1 and 0. The conservative pure-SAC example above changes them and records the values in its configuration.

`lower.pt` contains networks, optimizer states, temperature, RNG states and optionally replay. Each validation preserves `checkpoints/validation_<step>.pt`. `best.pt` selects only final-curriculum candidates, ranked by success rate, fewer collisions, then shorter successful completion time. `stable_best.pt` is created only from a window satisfying the empirical plateau criterion; `selection.json` records that evidence. The criterion uses the last five final-curriculum points, a success floor, collision ceiling, success-rate span, relative mean-return span and relative completion-time span. These thresholds are configurable and are not mathematical convergence claims. Budget termination is explicitly `budget_exhausted`; optional `--early-stop-plateau` stops only when the criterion passes and records `empirical_plateau_criterion` instead.

`train.jsonl`, `validation.jsonl`, `config.json` and `summary.json` record actual execution, including `policy_mode`, physical workers and updates. Imitation interactions and updates are counted separately from SAC updates. Resuming restores replay/optimizers/RNGs, preserves the original curriculum schedule and starts fresh physical episodes; it is not bitwise continuation of an interrupted active world.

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

Requested controller checks:

```bash
python -m unittest discover -s tests -p 'test_control*.py' -v
```
