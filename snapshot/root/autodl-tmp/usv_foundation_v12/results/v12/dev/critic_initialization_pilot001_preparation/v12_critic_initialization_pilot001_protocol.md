# Critic-only initialization diagnostic — prepared, not launched

This is a single-seed development experiment. Preparing these files does not authorize model construction, a physical check, or training. Root must review the source diff, explicitly authorize the initial-state check, then authorize launch after the AR actor-LR comparison has completed and its process group has exited. No full-network-gain preparation was written or executed; the first written protocol is the critic-only revision.

## Question and evidence boundary

The frozen pure-SAC implementation has no identified tuple-alignment, terminal-mask, action-scale or scalar Bellman-target bug. Its critic conditions on a vessel's local observation and its own action, not the fleet joint action: evolving teammate policies, partial observability and team credit remain algorithmic limitations. This experiment does not change those limitations.

ARBoids commit `67bfd8577c94b1e3a52deca4e77006eba1739c82`, `train/policy/networks.py:10–15,45,113,171`, applies orthogonal gain 0.1 to all actor and critic Linear layers. The local gain therefore reproduces the upstream scale; it is not classified as an implementation bug. In the initial critic, the action-to-Q path crosses four Linear maps of spectral norm 0.1 and LeakyReLU derivatives at most one, giving an initial action-Jacobian norm bound of 1e-4. Whether this early scale impedes later learning is unproven. No claim is made that trained 400k critics retain that bound.

The main uses `initial_log_std=-0.5`, `trim_action=-1/3`, `initial_alpha=0.1`, not the bare constructor's zero biases. Those main values remain unchanged. Holding is already rewarded: with tau=8 s, a full 0.2 s valid-hold increment contributes +0.1125 per member before the -0.004 time term and changes in other geometry; the full hold increment totals +4.5, with +12 on actual completion. Thus this diagnostic is not justified by a claim that hold credit is absent.

## Single scientific change

Only `TwinCritic.q1` and `q2`'s `ActionValue` Linear weights change orthogonal gain from 0.1 to 1.0, including their observation embedding, action embedding, two hidden layers and scalar output. Both branches still have seven Linear layers (14 total), 665,729 parameters each, full width 512. Biases remain zero. The target critic is the unchanged deepcopy of this newly initialized online critic.

The private patch adds an explicit optional gain to the existing initializer, with its default still 0.1, and changes only `ActionValue.apply` to pass 1.0. Each existing Linear receives exactly one orthogonal draw in the same traversal and construction order. There is no extra reinitialization call. Actor/MOE/Decision/unused pure adapter, alpha, optimizers, full network dimensions and all forward/loss code are unchanged. `reference_code` and `code` preserve both complete source-only copies; only `code/control/sac.py` may differ.

This isolates critic initialization from initial actor behavior. It still changes both critic state representation and action sensitivity, and hence initial Q/TD targets; it does not isolate only the action embedding or prove that a particular gradient pathway caused failure.

## Fixed execution and comparison

- Main reference: `results/v12/main_training_attempt002/sac_seed_41`, same exact 20k,40k,...,200k validation points, plus initial validation. No best/neighboring point substitution.
- Seed 41, from random initialization; no resume, checkpoint or Replay loading, no BC or teacher. Original 67-dimensional physical observation and original reward, dynamics, safety and natural deadlines.
- Full immutable train/dev JSON libraries, original 80k monotone curriculum (.4/.6/.8/1 with existing .03 jitter), pure policy, exploration, entropy, optimizer rates, gamma=.995, 200k-vessel uniform Replay and update schedule unchanged.
- 200,000 real World steps; warmup 4,000, one update per two steps including step 4,000 gives 98,001 RL updates. Checkpoint and validation every 20,000; initial validation retained; early stopping disabled. No automatic extension.
- Administrative changes only: `experiment_role=pilot`, `steps=200000`, `validation_every=checkpoint_every=20000`, `early_stop_plateau=false`. The gain change is in the independent source snapshot, never the main project.
- Each validation uses the original fixed 100 dev cases, with natural terminal outcomes and full L_agi=1. Read neither eval scene values/results nor holdout. The unchanged trainer can record an eval manifest digest; that is not an untouched-by-all-tools claim.
- Preserve every validation point, every training terminal and unfinished-at-budget record, all failures, losses, and private checkpoints. Raw returns share the same reward but are secondary to safe completion. Training cases may diverge after behavior/episode-length changes; same seed does not make this strictly paired causal exposure or an independent replication.

The fixed screen requires **both 180k and 200k** to have at least 5/100 safe completions, covering at least 3 distinct target `scenario_seed` values at each point, and no more collisions than main SAC41 at the same point. A reduction in collisions or loss alone, stationary failure, or only a selected intermediate peak is insufficient. Missing/incomplete points never pass. The screen is a development signal, not convergence or release eligibility. A pass warrants separately approved replication; a failure does not prove that all critic initialization scales are ineffective. Neither outcome automatically changes main training.

## Preparation and preflight evidence

`static` performs only stdlib AST/source analysis: exact inverse patch, unchanged layer constructors/order, Actor/SharedSAC AST identity, 14 critic Linear layers and 1,331,458 critic parameters by shape arithmetic. It imports no torch, constructs/loads no model, and takes zero World steps/optimizer updates.

Future `prepare` requires the exact immutable main source and requested-config provenance, archives all copied-source SHA256s, the exact source diff, local harness/protocol SHA256s, frozen train/dev manifests and the full raw main validation records for all planned points. It writes only a previously nonexistent private directory. No result is inferred from missing input; it refuses source drift, missing exact reference points, duplicate cases and evidence overwrite.

Only after root's `preflight` authorization and the predecessor's true completion/exit, `check` may instantiate the two fresh learners in separate processes on CPUs 197/199. It will verify:

1. Identical actor parameter bytes, alpha, initially empty optimizer states/parameter groups and torch RNG after initialization.
2. Identical critic shapes and orthogonal orientations (pilot weights multiplied by 0.1 reproduce reference weights), all biases identical; target copying follows unchanged code.
3. The same four actual warmup World transitions per source via the existing ProcessCollector, bitwise hashes of state/action/reward/successor and terminal identity; same NumPy/torch RNG afterward, deterministic and stochastic actor actions on the same actual first state. This executes eight diagnostic World steps in total, zero updates, and no checkpoint/replay load. It is not training progress and does not claim that four steps empirically exhaust the whole warmup.
4. Initial `dQ/da` norms on that actual first observation/action batch are recorded, without optimizer steps. There is no pass condition on a desired gradient magnitude or model performance.

The initial 100-case validation at actual training is also retained and physically compared against main initial outcomes. Preflight is never reported as executed by static preparation.

## Resource and predecessor gates

Previous diagnostic: `results/v12/dev/fusion_actor_lr_stability_diagnostic001`. Both arms must have complete 20,000-step/10,000-update summaries, a complete comparison with matching summary SHAs, and no members of its recorded process group. No job is stopped, re-affinitized or otherwise modified.

CPU only; one learner, two physics workers/two learner threads, inherited affinity limited to 197/199; no overlap with the original main guard's maximum pool or CPUs 200–207. The registered `candidate_budget_cores=2`, `total_target_cores=18`, and `quota_reserve_cores=2` require **measured_used + 2 <= min(18, quota_cores - 2)** before admission. With a 20-core quota this admits only measured use <=16 cores, leaving the two-core reserve after adding the candidate; two currently free quota cores alone are insufficient. Fresh 3-second host-CPU and cgroup readings also require effective memory headroom >=4 GiB and each selected CPU busy <=50%. Every reading records the measured use, candidate budget, projected use and effective total limit; rejected readings remain in `resource_checks.jsonl`. Wait 30 seconds then recheck. Resource waiting changes no training budget and never adjusts another job. Interrupting a resource wait before launch creates no run/launch-intent artifact, so it does not consume this attempt.

Preparation v3 changes only this resource-admission boundary and its evidence fields. The v2 harness, protocol and static receipt are retained locally; scientific source patch, configuration, physical/update budgets and fixed screen are unchanged. No remote preparation, preflight or launch has occurred during this revision.

## Future commands (not executed during preparation)

Upload this harness and protocol to a new staging folder outside the eventual private result directory. Keep their original names there; `prepare` archives them as `harness.py` and `protocol.md`. Interpreter: `/root/autodl-tmp/usv_marine_monitoring/usv_marine_monitoring_base/.venv/bin/python`.

```text
python v12_critic_initialization_pilot001.py prepare --draft v12_critic_initialization_pilot001_protocol.md
python /root/autodl-tmp/usv_foundation_v12/results/v12/dev/critic_initialization_pilot001/harness.py check --authorization <root-preflight-authorization.json>
python /root/autodl-tmp/usv_foundation_v12/results/v12/dev/critic_initialization_pilot001/harness.py launch --authorization <root-launch-authorization.json>
python /root/autodl-tmp/usv_foundation_v12/results/v12/dev/critic_initialization_pilot001/harness.py compare
```

Each authorization must contain `approved:true`, `approved_by:"root"`, the exact action (`preflight` or `launch`), prepared `protocol_sha256`, and completed `predecessor_comparison_sha256`. Launch authorization additionally binds the actual `preflight_receipt_sha256`. No authorization file is generated by this preparation. The existing trainer's origin/resume protections remain unchanged and no `--resume` option is supplied.

The result directory is `results/v12/dev/critic_initialization_pilot001`; genuine training writes `run/train.jsonl`, `run/validation.jsonl`, `run/initial_validation.json`, `run/summary.json` and normal private-pilot checkpoints. `comparison.json` preserves all ten planned paired points, the fixed two-point screen and output hashes. It is never a main-registry promotion instruction.
