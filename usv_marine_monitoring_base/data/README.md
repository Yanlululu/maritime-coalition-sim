# v1.2 measured data and acceptance

Frozen benchmarks_v12/{train,dev,eval} each contain six 100-scene groups. Their identities and generator hashes are separate; single-target scales share a target seed only within one split. Final holdout is configuration and reserved seeds only. Neither collector accepts eval/holdout.

## Ch4: natural-nearby-coalitions-v12

Actual states are sampled at predetermined 0/3/6/9/12 seconds. Alternating balanced four-size blocks contain an additional active three-vessel coalition and second target: 50% of proposed states have an external coalition. Actual proximity is measured, never inferred from allocation. At least 25% of final records must have main/external minimum hull distance <=40m. Main coalition pi/lambda remain fixed per future; other coalitions continue feedback and normal configuration updates. Records contain member IDs, member-to-role pi, inverse role maps and both lambda orders. Role0 follows instantaneous target motion, clockwise onward.

Top-K, previous/2-opt and unfiltered permutations plus heterogeneous lambda vectors do not use future J. Early terminal or confirmed main targets make a requested landmark unavailable; exact terminal snapshot/reason/time/steps remain. No terminal-to-C-dt fallback. Gate: >=15,000 physical futures, every same-state group with distinct pi and lambda and STD(J)>0.001*max(1,mean|J|); feasible and risky examples both exist. Safety-cost threshold remains 0.01 and never selects rows for deletion.

Before any collection, `manifest.definition.attempt_contract.version=2` binds the entire prospective state-ID set. Before a state's first candidate future, `plans/state-N.json` binds its snapshot hash and complete `(pi, lambdas, horizon_H_s)` grid. Every resulting row carries `candidate_plan` and `candidate_plan_sha256`. Resume compares the existing plan without rewriting it. Complete acceptance reconciles all state IDs, every planned candidate and the aggregate bytes; recomputing summary counts after deleting a group cannot repair a missing attempt. `attempt_accounting.complete=false` explicitly identifies partial shards. Historical outputs without this contract remain historical and cannot acquire retrospective plans.

## Ch5: natural-landmarks-v12

Reference population: uniform over 100 frozen train/6_1 source cases, four final sizes and ten contexts per size. Default 4,000 attempts enumerate the population once, P=Q and sampling_weight=1. This is a controlled experiment with natural deadlines, not real deployment prevalence.

Size3 contexts: early0/2/4/6/8s and holding fractions .15/.30/.45/.60/.75 with caps12/16/20/24/28s. Sizes4-6: early0/5/10s and holding .25/.50 with caps20/30s, each with no augmentation or planned real midtask reinforcement. Augmentation initial sizes are3,3,5 for final4,5,6; all six hulls remain physically simulated. This gives 1,500 prospective augmentation arms (37.5%); actual reinforcement is counted only when a positive-time dispatch occurs through shared validation.

Holding caps choose an actual snapshot, never truncate labels. If a task ended before its landmark, retain unavailable_landmarks.jsonl and original trajectory/reason; no rewind, substitution or replacement. Risk labels condition on observable landmarks; unavailable attempts are separately accounted. Source dynamics, deadlines and physical initial states never change; only initial membership may change. Futures run until actual confirmation, collision or natural deadline. Window censoring is forbidden. Gate: >=3,000 labels, >=25% actual midtask reinforcement, 12-45% observed failures, all sizes/tiers and observed approach/holding states. A failed distribution remains FAIL.

Optional --tier-proposal LOW MEDIUM HIGH declares outcome-blind sampling without replacement. Actual allocated stratum quotas define Q. Records retain reference/proposal stratum probabilities, conditional case probabilities, joint probabilities and exact sampling_weight=P/Q; source-case marginals remain explicit. Weights target the declared conditional experimental population, not an assumed real-world risk prior. Analytic planner calibration uses only dev records and unchanged deadlines.

The 12-45% gate uses `raw_label_failure_fraction`. Separately, `weighted_reference_conditional_failure_fraction = sum(weight * failure) / sum(weight)` estimates risk in the declared reference experiment conditional on an observable landmark. Unavailable attempts are not zero-risk labels. Reports include weight masses and `unique_source_case_count`; multiple landmark/reinforcement contexts from one source are not independent initial tasks.

## Evaluation terminal evidence

New evaluation episodes copy `terminal_collision` directly from `World.last_collision` and final `hold_reset_counts` directly from `World.hold_resets`. The NPZ keeps the same collision object (or null) as a scalar JSON string readable with `allow_pickle=False`, plus per-target cumulative `hold_reset_counts` at every saved control frame. The counters include geometric interruptions detected between control frames; they are not reconstructed by counting plotted drops.

Collision `time` is the right endpoint of the physical integration substep that detected the swept collision, not an interpolated first-contact time. `distance` is that substep's swept minimum, so the saved terminal endpoint may already lie outside `r_safe`. The audit checks category, timestamp, IDs, distance bounds, simultaneous-pair count and consistency between JSON and NPZ. Counter checks cover integer/nonnegative range, monotonicity, final-value agreement and visible zero-reset lower bounds. The separate collision branch clears outstanding holds without incrementing `World.hold_resets`; that terminal clearing is explicitly excluded from the geometric-reset lower bound.

Trajectories remain control-frame samples, not complete physical-substep trajectories. The JSON Schema and standalone `audit_trajectory` retain legacy compatibility; `audit_terminal_evidence` reports missing fields with `complete=false`. The full release audit requires both fields in every episode and NPZ and fails if either is missing. Historical records are never backfilled, and new-source fingerprints require a separate evaluation run.

## Reproduction

```sh
python -X utf8 scripts/collect_ch4_rollout_data.py --checkpoint TRAIN/fusion_seed_41/stable_best.pt --states 240 --horizon 20 --out RESULTS/ch4
python -X utf8 scripts/collect_ch5_efficacy_data.py --checkpoint TRAIN/fusion_seed_41/stable_best.pt --scenario-dataset data/benchmarks_v12/train --split train --states 4000 --out RESULTS/ch5
python -X utf8 scripts/full_foundation.py --skip-training --training-root TRAIN --sadcher-source-root EXTERNAL_SADCHER --out RESULTS
```

Collectors support workers, shard-index/shard-count and merge-only. Source/configuration/checkpoint fingerprints reject mixed-run reuse. Each actual attempt is atomic and retained. Schema identifiers remain usv-ch4-rollout-v1/usv-ch5-efficacy-v1 with required foundation_version=v1.2-foundation. Semantic checks enforce roles, probabilities, physical clocks and labels.

Seven mandatory groups are specified in docs/V1_2_ACCEPTANCE.md. Missing evidence never passes. Report independently reads trajectories/events/snapshots, then package preflight requires six complete training states, 7,200 measured episodes, data and interface audits, 40-60 actual passing tests with zero skips, current-source check receipts and credential scan. Assets stream into bounded-size archives without duplicating evidence directories; final inventory is atomic and source/evidence SHA-bound.
