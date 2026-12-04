# Frozen scenarios and measured labels

The historical `benchmarks/manifest.json` fixes 100 initial conditions for each of `3_1`,
`4_1`, `5_1`, `6_1`, `6_3`, `9_4`. It records the byte SHA256 of every JSON
and the generator version. Do not overwrite it when tuning a controller.
Training/validation use other seeds; these foundation benchmarks are engineering
regressions, not an untouched final test split for future innovations.

The v1.1 protocol uses separate `benchmarks_v11/dev` and
`benchmarks_v11/eval` manifests. Target/geometry/control calibration uses train
or dev only. Evaluation records bind the frozen eval SHA and the original
evaluation start UTC. `scripts/audit_scenario_parameters.py` measures target
parameter sensitivity and verifies seed/hash separation and freeze chronology.
Chronology alone does not establish that no evaluation feedback was used;
the research plan records that process claim separately.

Collection commands and completed sample counts are in `FOUNDATION_REPORT.md`.
Each collection directory contains a manifest, `dataset.jsonl`, per-state
records, exact snapshots and `collection_summary.json`. Labels reference the
controller SHA256. If termination precedes the requested sampling phase, the
last *real nonterminal* snapshot is retained and the unreached phase is recorded.
Neither physical states nor holding timers are edited to reach a desired phase.
Outcomes are never discarded/resampled to force the acceptance proportions.

## Chapter 4: whole-coalition rollout cost

Schema: `ch4_rollout.schema.json`; semantic validator:
`records.validate_cost_record`.

| Fields | Meaning / units |
|---|---|
| `state_id`, `snapshot`, `state_hash_before/after` | Exact common starting state and caller restoration identity; hashes must agree. |
| `m`, `pi`, `lambdas` | Coalition size 3–6, permutation of `0..m-1`, learning weights in `[0,1]`. |
| `horizon_H_s`, `future_elapsed_s`, `physics_steps` | Requested horizon, actually integrated duration and substeps. |
| `components` | Approach, angular coverage, incomplete-hold and safety costs. |
| `integrated_components`, `terminal_components` | Time integrals and final instantaneous values. |
| `J`, `penalty`, `feasible` | Measured scalar cost, collision/timeout penalty and observed finite/collision-free rollout status. |
| `final_state`, `final_target_pos`, `future_reason` | Actual integrated future state and termination. |

With default weights `(1,2,1,10)`, each component is its integral divided by
requested `H` plus `0.25` times its terminal value. `J` is their weighted sum
plus 1000 for infeasible/collision or 100 for timeout. `feasible` is an observed
finite-horizon flag, not a proof about all future trajectories. Slot screening
cost and hypothetical chord crossings are ranking features only, not labels.
Candidates sharing `state_id` must stay in the same future train/validation
split to avoid leakage between counterfactuals.

The collector includes both screened Top-K permutations and unfiltered random
ones. `quality.cost_information` requires at least 10,000 distinct real futures,
sizes 3–6, and at least 90% of common-state groups to have J standard deviation
greater than `0.001 * max(1, mean(abs(J)))`. Feasible and infeasible or high
safety-cost examples must both exist; high safety cost is declared as
`components.safety >= 0.01`, not selected from the observed data quantiles.

## Chapter 5: coalition execution efficacy

Schema: `ch5_efficacy.schema.json`; semantic validator:
`records.validate_efficacy_record`.

| Fields | Meaning / units |
|---|---|
| `member_features[]` | Variable set, one row per actual member, IDs included for traceability. |
| `relative_position`, `relative_ground_velocity` | Target-relative world-frame `(x,y)` in m and m/s. |
| `relative_heading_sincos`, `body_velocity` | Heading relative to target as sin/cos; `(u,v,r)` in m/s, m/s, rad/s. |
| `effective`, `in_reinforcement_approach`, `status` | Effective ring participation and actual lifecycle/reinforcement flags. |
| `task_features` | Max gap (rad), hold and deadlines (s), target velocity/heading/mode/capability, valid member count and ring geometry. |
| `member_ids_before`, `added_member_ids` | Actual accepted initial membership and immediate reinforcement; no member withdrawal. |
| `hold_phase_requested/reached`, `hold_fraction` | Requested collection phase and phase physically reached. |
| `safe_target_confirmation`, `remaining_confirmation_time_s` | Actual safe confirmation and remaining physical duration; duration is null when unconfirmed. |
| `censored`, `stopped_on`, `future_reason` | Explicit truncation/terminal classification; a horizon-censored case is not a measured eventual failure. |
| `planning_global_state`, `members` | Actual post-dispatch planner input and IDs, usable for dev-only analytic estimator calibration. |
| `trajectory`, `warmup_trajectory` and their SHA256 | Compressed arrays of actual times, 6D hull states, target states, assignments, statuses, gaps, hold and applied actions before/after sampling. |
| `terminal_before_requested_phase` | The observed reason that a requested phase could not be reached, or null. |

The collector reaches hold phases by executing the controller, never by
editing a timer. Each alternative reinforcement restores the identical state.
Future learned probability models should distinguish collisions, deadlines and
right-censoring rather than treat all null durations as zero.

The default protocol draws one future per scene with equal final-size counts
and 37.5% *planned* reinforcements; actual reinforcement frequency is measured.
Each experiment contains one target and six physical vessels: members plus
idle obstacles. This avoids unrelated unscheduled target deadlines censoring
the task label. `--all-reinforcement-alternatives` instead measures all permitted
addition counts from each shared snapshot. `--split dev` produces calibration
data with the same explicit physical provenance. The quality gate requires at
least 2,000 distinct futures, each final size at least 10%, all three difficulty
tiers, both approach and observed holding phases, >=20% actual mid-task
reinforcement, and 10–45% failed/censored outcomes. The script reports FAIL
when observed data miss these criteria; it never changes labels to pass.

Both collectors accept `--shard-index K --shard-count N`; all shards must use
the same remaining arguments, source and controller. They own disjoint state
IDs and atomically save completed sample markers. Run the same command with
`--merge-only` after all shards finish to merge *all* completed samples and
recompute information checks. Interrupted states rerun from their fixed seeds;
completed sample contents are checksum-verified and reused.

## Exact snapshot format

`records.encode_snapshot/decode_snapshot` preserves array dtype/shape, mapping
keys, tuples, RNG state, FSM, clocks, coalition configurations and safety-filter
state. Internal uncompleted timestamps use explicit tagged nonfinite values;
measured numeric labels must be finite or an explicitly allowed JSON null.
This format is local project data, without arbitrary pickle execution. Exact
repeat rollout is asserted within one runtime; cross-platform floating-point
bit identity is not claimed.
