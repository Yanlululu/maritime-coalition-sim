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
controller SHA256. The current Ch4 and Ch5 pressure protocols retain an
unavailable-attempt record when termination precedes a registered landmark;
they never move a scheduled sample to the final pre-confirmation step. The
historical natural Ch5 collector remains separately available for its declared
calibration protocol. Neither physical states nor holding timers are edited
to reach a desired phase. Outcomes are never discarded/resampled to force the
acceptance proportions.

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

Ch4 `fixed-early-times-v2` preregisters physical sampling times `[0,3,6,9,12]`
seconds. A task terminal before its landmark produces an unavailable marker
with the real terminal snapshot, reason, time and physical step count. It does
not produce a counterfactual future starting at `C-dt`. This fixes the observed
near-completion sampling loss of configuration influence without changing
H=20, the cost formula or the 0.001 information threshold.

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
| `label_status`, `right_censored`, `observed_task_failure` | Separately identify safe confirmation, observed collision, deadline failure, episode-horizon truncation and label-window truncation. The legacy `censored` flag only means confirmation duration is unobserved. |
| `planning_global_state`, `members` | Actual post-dispatch planner input and IDs, usable for dev-only analytic estimator calibration. |
| `trajectory`, `warmup_trajectory` and their SHA256 | Compressed arrays of actual times, 6D hull states, target states, assignments, statuses, gaps, hold and applied actions before/after sampling. |
| `terminal_before_requested_phase` | The observed reason that a requested phase could not be reached, or null. |
| `sampling_protocol`, `sampling_design` | Declared natural or pressure design; pressure stores absolute deadline, requested stage, reinforcement arm and design-cell probability. |
| `natural_distribution_calibration_eligible` | False for deadline-stratified pressure data; such frequencies must not calibrate natural task probabilities. |
| `source_scene_sha256`, `configured_scene_sha256` | Original source before configuration and actual initialized scene, separately traceable. |

The collector reaches hold phases by executing the controller, never by
editing a timer. Each alternative reinforcement restores the identical state.
Future learned probability models should distinguish collisions, deadlines and
right-censoring rather than treat all null durations as zero.

The backwards-compatible `natural` collector protocol draws one future per scene with equal final-size counts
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

`--horizon H` sets the observation window *before* collection and is included
in the immutable collection definition and every sample. If the world is still
running at that window's end, the row is `label_horizon_censored`, not a claimed
eventual failure. Actual deadline exhaustion is `deadline_failure`; collision
is `observed_collision`. Both true failures and right-censored rows contribute
to the requested combined 10–45% negative/unresolved fraction, and their
separate counts are reported. Never shorten recorded successful trajectories
after seeing labels. The full v1.1 pipeline fixes H=180 for natural calibration
and for the pressure protocol described below.

`--sampling-protocol pressure-v1 --horizon 180` preserves the original separate
Ch5 pressure design. Before any simulation label is seen it crosses final size 3–6,
low/medium/high physical target tier, **absolute** deadline `[30,60,120,180]`
seconds, early/holding requested stage, and two reinforcement arms: 192 cells
per complete block. Half request an early clock sample (0 or 5 s), half request
holding at 0.25 or 0.5 of the required duration. Holding sampling stops at the
first reached threshold or `min(30 s, 0.5*deadline)`, whichever occurs first;
the recorded stage is the physically reached stage, never an asserted target.
Each full block plans 72 real mid-task reinforcements (37.5%); size 3 has no
smaller legal starting coalition and its second arm is a phase comparison.

`pressure-v2`, used by the final pipeline, enriches the observed deadline-risk
boundary without changing any deadline value, H180, stage rule or physics.
Its preregistered deadline allocation slots are `[30,30,30,60,120,180]`, so the
30 s stratum receives probability 1/2 and each other stratum 1/6. Size, physical
tier, stage and arm remain balanced. Each **allocation block has 288 slots and
192 distinct factor cells**: the 30 s cells repeat three times with independent
generated train/dev scenes. A particular 30 s factor cell has design probability
1/96; another deadline's factor cell has probability 1/288. Each individual
allocation slot has probability 1/288. These quantities are recorded separately;
the 288 slots must never be described as 288 unique factorial cells.

The v1 pilots and their failed distribution checks remain preserved. The v2
development protocol is a fresh 576-attempt run using seeds starting at
2,800,000; final training-data seeds start separately at 2,600,000. The purpose
of boundary enrichment is conditional-risk training coverage, not a claim about
the natural incidence of task failure. Collection never retries or deletes a
sample based on its label, and neither the 10–45% gate nor the observation
window is changed when a run fails a check.

Only this separate data design changes the copied task deadline before World
initialization. Frozen JSON files, physics, control and evaluation scenarios
remain unchanged. Fixed-library dev pilots select sources from the **actual**
physical tier's pool and verify the tier, not merely a planned metadata label.
Generated final train data use fresh per-attempt seeds. Paired dev-source arms
can encounter the same physical state if both holding thresholds are missed;
these duplicates are reported honestly and retained, not counted as new
information. Formal fresh-seed collections must pass the duplicate-future check.

If a landmark is unavailable, its observed terminal trajectory and reason are
retained in the completed marker and `unavailable_landmarks.jsonl`; no `C-dt`
fallback occurs. `collection_summary.json:sampling_audit` accounts for every
attempt and reports actual positive, failed, right-censored, reinforced,
holding and unavailable counts by deadline/stage/size/tier/arm and full cell.
The 50% holding request is not a claim that failing trajectories reached holding.
Design probabilities are recorded, but no importance weights for an unknown
natural population are invented. Both the calibration entry point and estimator
reject pressure records, including pressure records labeled `split=dev`.

Both collectors accept `--shard-index K --shard-count N`; all shards must use
the same remaining arguments, source and controller. They own disjoint state
IDs and atomically save completed sample markers. Run the same command with
`--merge-only` after all shards finish to merge *all* completed samples and
recompute information checks. Interrupted states rerun from their fixed seeds;
completed sample contents are checksum-verified and reused.

`collect_ch5_efficacy_data.py --split dev --scenario-dataset data/benchmarks_v11/dev`
uses the frozen development library's 6/1 physical initial states. With
`--sampling-protocol natural`, it changes only initial active/idle membership before constructing the world, as required
to measure coalition cardinalities. Both the original scene byte SHA and the
configured-scene SHA are stored. Evaluation libraries are explicitly rejected
as collection input. The full pipeline collects each frozen fusion seed and
fits one shared analytic calibration from the combined dev records, preserving
all source dataset and controller hashes.
The v1.1 artifact uses `method=size_motion_beta_shrinkage`, version 2, with
12 size-by-maneuver cells. Each cell must have actual dev records (`n > 0`);
Beta prior pseudocounts are not included in `n`. The evaluation loader rejects
legacy global Platt artifacts as main v1.1 calibration. Shrunk planning
probabilities/times remain predictions and never replace physical labels.

## v1.1 preregistered quantitative checks

These checks are implemented in `foundation_gates.py` and `quality.py`. They
are fixed operational definitions, not tuning targets for modifying eval
scenes. Passing a finite-sample gate is not a theorem of convergence or safety.

| Check | Quantitative interpretation |
|---|---|
| Nontrivial 3/1 Boids | Pooled safe success in `[0.55,0.85]`; repeated Boids runs across training seeds are not independent training. |
| High-tier capability gradient | Size 5 or 6 improves success by >=0.05 over size 3, or reduces successful mean time by >=10% without lower success. |
| Noncollapsed fusion | Each training seed's mean of active-vessel episode-mean weights is in `[0.15,0.85]`; mean within-episode weight SD exceeds `1e-5`; common safety remains enabled and has observed interventions. |
| Baseline distinction | No pair shares exactly the same success/time summary at any scale. At least one fusion comparison improves success by >=0.03, or paired safe-time improvement has a positive 95% bootstrap interval without worse success or >0.01 collision increase. |
| Paired-time inference | Only scenes where all compared seed repetitions succeed are used. Seed times are first averaged per scene, then 2,000 bootstrap resamples operate on scenes; at least 20 paired scenes are required. |
| Main fusion performance | Every seed independently: success >=0.80/0.85/0.88/0.88 and collision <=0.03/0.03/0.05/0.05 at sizes 3/4/5/6. |
| Learning rise | Earliest three recorded validations versus final five full-curriculum points: >=0.05 success gain, or >=5% time reduction with no more than 0.01 success loss. The five-point empirical plateau is separately checked for each of six main runs. All intermediate points remain in the curves. |
| Multi-target completeness | Four schedulers × two scales × all >=3 fusion seeds × the exact 100 frozen scenes; 2,400 episodes for three seeds. |
| Multi-target behavior | NearestDistance and GenericALNS have actual reinforcement events in each scale; NearestDistance and NoReinforcement summaries differ; every primary cell has <=5% collision and each GenericALNS 9/4 cell has >=90% safe success. |
| Generic ALNS evidence | Histories execute >=3 destroy and >=2 repair operators, preserve before/after weights, and show an actual weight change; no constraint violation is accepted. |

## Full reproduction driver

The registered dev/eval directories must already exist, each with six groups
of 100 scenarios. The driver verifies hashes and disjoint seeds and never
creates a replacement evaluation library.
The four single-target sizes deliberately share 100 target seeds to make
capability comparisons paired. Uniqueness is enforced for `(group, seed)`,
scene IDs and scene hashes, with 100 distinct seeds *within* every group; it
does not demand 600 globally distinct seeds. All dev and eval seeds remain
disjoint from one another.

```sh
python -X utf8 scripts/full_foundation.py --out results/foundation_v11/reproduction --workers 16 --training-workers 8
python -X utf8 scripts/full_foundation.py --out results/foundation_v11/reproduction --training-root results/foundation_v11/main_training --skip-training --workers 16
```

`--skip-training` accepts only `fusion_seed_{41,73,109}` and
`sac_seed_{41,73,109}` main-run directories (or an explicitly supplied >=3
seed set). Each must contain `stable_best.pt`, a completed plateau summary,
and provenance with `foundation_version: v1.1-foundation`, `run_role: main`
and exact physical/control source hashes. Mode/seed/baseline identity and
distinct checkpoint hashes are verified. Pilot or fallback weights are rejected.

The v2 policy preserves the shared MOE, Gaussian Decision and joint-action
twin-Q trunk, with a conditional squashed-Gaussian Adapter and separate
Decision/Adapter entropy temperatures. Evaluation transforms the state-dependent
conditional Gaussian latent mean into a bounded weight; the gate's `[0.15,0.85]` mean-weight interval is not imposed
as a runtime clamp. Legacy deterministic Adapter plus clipped external-noise
semantics remain only for archived-weight compatibility.

Validation checkpoints and `stable_best.pt` are explicitly marked
`checkpoint_kind=inference_only`: actor plus reproduction metadata, without
full Critic/optimizer/replay. The final `lower.pt` retains complete training
state (actor, critics, targets, optimizers, fusion's two entropy temperatures,
replay and RNG). Resume requires that full checkpoint and starts new physical
episodes, as recorded in `resume_rollout_semantics`. Storage savings in
inference checkpoints must not be described as a loss of the main training
state or as bitwise continuation of unfinished environment episodes.

The common safety filter batches bounded candidate thrust rollouts with the
same Fossen hull and autonomous/APF target integrators. Turn/brake response
affects risk prediction; every replacement candidate is screened globally before application.
Evaluation records contain actual calls, predictions, candidates, risk
activations, rejected/infeasible predictions and interventions. Wall-clock
measurements stay outside deterministic world snapshots.

Stages execute sequentially: formal training or verified reuse; full pytest
and small functional smoke; per-seed dev Ch5 collection and real analytic
calibration; full single/multi evaluations; main Ch4/Ch5 collection; scenario
parameter/chronology audit; figures, report and all acceptance gates. Defaults
are 240 natural-calibration states per seed at H180, 240 main Ch4 states,
and 2,592 main Ch5 pressure-v2 futures (9 allocation blocks), with fresh
train seed start 2,600,000. The pipeline explicitly records the selected Ch5
protocol, deadlines, stages and arms. Counts are requests, not assumed passing sample counts. Every final
table is reconstructed from retained records. The small smoke datasets are
not subjected to the full volume gate.

The source/experiment definition is immutable within an output directory.
Resumed evaluations/collectors reuse their existing verified sample markers.
Successful pytest/smoke logs are reused only for the same immutable pipeline
definition and matching log SHA256. Each command attempt has its own retained
console log, and any failed command or final FAIL/MISSING gate stops the driver.
`pipeline_complete.json` is created only after all gates actually pass; the
driver does not commit, publish, or create a Git tag.

## Evidence-only release packaging

After the complete pipeline actually passes, prepare release assets with:

```sh
python -X utf8 scripts/package_foundation.py \
  --evidence-root results/foundation_v11/reproduction \
  --training-root results/v11/main_training \
  --diagnostics-root results/v11/dev \
  --out results/v11_release_assets
```

`--diagnostics-root` may be repeated for disjoint, explicitly selected diagnostic
directories. `--plan-only` verifies the same real evidence and prints the disk
estimate without writing archives. Neither mode publishes, uploads, edits Git,
reads authentication state, nor changes original experiment files. The output
must be new or empty and disjoint from every input. All user-required gates
must be present, mandatory and PASS; an optional diagnostic's actual status is
retained rather than silently promoted to a requirement or hidden.

Packaging additionally checks successful executed pytest/smoke receipts and log
hashes, the completed pipeline receipt, six formal role/seed identities, stable
policy identity, each full `lower.pt` training/replay/RNG state, the complete
4,800/2,400 evaluation grid, and the report's checksum coverage of raw episodes,
trajectories and events. Changed or incomplete evidence is refused. The code and
frozen scenario libraries belong to the matching Git release; the assets package
all six training directories, actual orchestration logs, single/multi evidence,
Ch4/Ch5 samples, dev calibration, reports/checks and requested diagnostics.

Source bytes stream directly into independent `.part-NNN.tar.gz` archives;
there is no copied staging tree or uncompressed intermediate archive. Volumes
are planned from actual source sizes including tar headers/padding and a
conservative compression bound, and their final written sizes are checked.
Every output asset must be strictly smaller than **2,000,000,000 bytes**. A
single source file too large for a safe volume causes an explicit refusal, never
truncation. A conservative total disk estimate plus a default 1 GiB free-space
reserve is checked before writing; concurrent disk pressure is monitored during
writes. Only the current invocation's own incomplete archive is removed after
an error; inputs and existing research are preserved.

`ARTIFACTS.json` records every relative archive/member name, actual byte count,
SHA-256, and the verified gate/model identities. `SHA256SUMS` covers all archives
and `ARTIFACTS.json`. Verify with `sha256sum -c SHA256SUMS`, then extract every tar
part into the same destination; the parts contain whole files and must **not**
be concatenated. Tar ownership/time metadata is normalized while original file
contents, including original experiment logs, are retained byte for byte.
Symlinks, Windows junctions, path traversal, unexpected input trees and detected
credential patterns are refused. This targeted scan complements the final
repository review; it does not claim to recognize every possible secret format.

## Exact snapshot format

`records.encode_snapshot/decode_snapshot` preserves array dtype/shape, mapping
keys, tuples, RNG state, FSM, clocks, coalition configurations and safety-filter
state. Internal uncompleted timestamps use explicit tagged nonfinite values;
measured numeric labels must be finite or an explicitly allowed JSON null.
This format is local project data, without arbitrary pickle execution. Exact
repeat rollout is asserted within one runtime; cross-platform floating-point
bit identity is not claimed.
