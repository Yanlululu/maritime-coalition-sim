# Multi-USV continuous marine observation research base
## Active objective: v1.0-foundation
### Final experimental acceptance (2026-12-02 Asia/Shanghai)
All mandatory measured gates PASS. Complete evidence: results/foundation/report/acceptance_gates.json and FOUNDATION_REPORT.md. Implementation and experimental acceptance are complete. Publication status is recorded in the v1.0-foundation GitHub release and its DELIVERY.json receipt; do not retrain completed experiments when continuing this project. Do not resume upper RL or implement either future innovation model.

Completed code: Fossen 3-DoF saturated twin-thrust dynamics; independent physical/control/configuration/event clocks; continuous annular max-gap hold; global swept collision safety; exact snapshots and four-state lifecycle; no physical reset at dispatch/release; shared full ARBoids MOE/Decision/Adapter/twin-Q SAC; standard configuration/rollout/matching APIs; event scheduling, temporal hard constraints, analytic planning-only efficacy and four baselines including generic LNS/ALNS skeleton. Transformer/CEM and Set Transformer/custom adaptive operators remain interfaces only.

### Training and interpretation
Fusion seeds41/73/109 each executed35,000 world steps and16,989 SAC updates, plus3,000 imitation world steps/2,500 imitation updates. Five final-curriculum development points passed the fixed plateau criteria. Selected stable_best steps15k/25k/15k. Adapter weights average2.205e-5 in the1200 measured ARBoids episodes: performance is predominantly Boids, without demonstrated fusion gain.

Independent pure SAC uses actorLR1e-5,criticLR1e-4,alpha.001,initiallogstd-3,5,000 full-curriculum imitation world steps/8,000 imitation updates, and no teacher loss during SAC. Seed41 completed80k world steps/39,489 updates, selected70k. Seed73 completed45k/21,989, selected45k. Seed109 completed50k/24,489, selected35k. All passed five-point development plateau without loosening thresholds. Seed41 resumed at60k with replay/optimizer/RNG and unchanged settings; active physical episodes restart explicitly on resume. Full logs show large early policy degradation and recovery. Maximum reproduction budget is120k with empirical early stopping.

The original pure attempt(actorLR1e-4,alpha.05) and conservative diagnostic(actorLR1e-7,alpha1e-4) are preserved under training/sac_seed_41 and training_sac_conservative; they are not selected models. No failed validation points were removed. Total final-main experiments:280,000 physical world steps and136,934 genuine SAC updates; imitation counted separately. These numbers are actual execution, not convergence theorems.

### Frozen measurements
600 frozen JSON scenes were fixed before tuning:100 each3/1,4/1,5/1,6/1,6/3,9/4. All single methods Boids/SAC/ARBoids/ArrivalCost+Fusion across3seeds and4scales completed4800episodes with100% safe completion,zero collisions and confirmation strictly later than8s. Boids/fusion/ArrivalCost times are identical at integration resolution:23.838,23.6915,21.1235,21.175s by scale. Independently trained pure SAC is faster in this engineering set; complete seed/time/SD tables are in the generated report.

Multi-target800episodes,one shared fusion41 controller,zero collisions andzero constraint violations. Success6/3:Fixed3Parallel97%,GenericALNS100%,NearestDistance98%,NoReinforcement98%;9/4:98%,89%,94%,100%. All failures are timeouts. GenericALNS searches all unstarted tasks and controls actual dispatch; its proxy is uncalibrated and superiority is not claimed.

Ch4:1728 real fixed-configuration counterfactual rollout labels. Ch5:118 actual future confirmation/remaining-time labels including physical hold phases and reinforcement. Schemas, finite values, exact restoration and provenance all pass. Local Windows and remote full pytest:116passed+10subtests; one-click smoke passes locally with real tiny training and remotely with the frozen main checkpoint.

### Reproducibility and boundaries
The standard Fossen update intentionally fixes original WAM-V velocity rotation/random yaw semantics; no bitwise equality with archived dynamics is claimed. Geometry fast paths preserve continuous hold logic;2000 development comparisons matched earlier implementation. Hold confirmation is quantized to the integration boundary(dt_sim.05s); actual motion remains fully integrated. Confirmed targets remain static obstacles after external takeover. Safety filtering is empirical, not a formal theorem or sea-trial guarantee.

These fixed scenes are engineering regressions reused during diagnosis, not untouched scientific tests. Future innovations require fresh held-out scenarios. Original refs commits67bfd8577c94b1e3a52deca4e77006eba1739c82 anddb51e29535e34bcaa8cb75f70be3fd28b0027988 remain tracked-clean. Historical upper.pt is read-only archived with SHA256366a7b817fb712843867bb95b5366a98f5088d743d135889b3da950ed0e2e14e.

Remote root:/root/autodl-tmp/usv_foundation_v1.20CPU quota,90GiB RAM,RTX4090; measured headroom permitted at most2small optimizers, bounded physics/validation/evaluation workers. Unrelated research PID388380 was never touched. All final training/evaluation jobs finished. All credentials excluded; final status/diff and artifact scans precede release. GitHub is persistent delivery; delete temporary local checkout only after remote commit/tag/assets are verified, keeping user-facing reports in outputs.

## Historical c3e4d25 study (archived; not the active plan)
## Objective and constraints
Preserve public ARBoids 3DoF, MOE, Gaussian Decision, Adapter, joint twin-Q SAC and curriculum; preserve HeteroMRTA attention topology and CFM allocation constraints; couple all task durations to physical closed-loop execution.
Targets must react with smooth APF motion. 3–6 members per active coalition. Continuous annular coverage, global collision checks, hold resets. Dispatch cannot change any hull state.
## Current state
Public original repositories cloned to sibling refs. Prior prototype source imported for reuse; its cooperative broadcast/berth model has been replaced and its results are not reused.
## Experimental strategy
1. Verify public environments and network mappings.
2. Real low-level SAC training across 3–6 sizes including idle states, increasing L_agi.
3. Freeze low-level checkpoint, train attention REINFORCE with same-scenario beta mean baseline.
4. Held-out paired seeds with identical initial conditions and exogenous forcing; APF target trajectories may diverge legitimately.
5. Report all failures, success-conditioned time, checkpoints, trajectories and commands. Short-run evidence is not convergence or thesis-grade efficacy.
## Decisions
All edits and runs are isolated under /root/autodl-tmp/usv_marine_monitoring. Do not modify other projects.
Original CFM retroactive task timing conflicts with mandatory causal physics; preserve three allocation components in event-time causal adaptation and disclose.

## Transition: lower controller frozen
20,000 real environment steps; 96,000 vessel transitions; 4,937 SAC updates; wall time 254.46 s. Full checkpoint saved. Upper training begins with beta=4, 128 updates, both fleet scales. Public-source numerical equivalence and original minimal execution passed. First development pilot exposed crowded six-vessel collisions; safety-clearance parameter adapted to r_safe+0.5, all failures preserved.

## Transition: final closed-loop study complete
APF replacement, source equivalence, Linux smoke, 128 upper training iterations (512 full physical rollouts; 120 nonzero optimizations), and 160 held-out evaluations completed. Lower 20,000 environment steps and 4,937 SAC updates. Audit: 131,062 physical substeps, 945 scheduling events, 288 verified confirmations, 415 immediate member reassignments. Attention schedules are slower than nearest; no superiority/convergence claim. Next justified research: collision-avoidance/control ablations and scheduler delay behavior, then multi-seed long-budget studies. No further performance tuning uses these held-out seeds.
