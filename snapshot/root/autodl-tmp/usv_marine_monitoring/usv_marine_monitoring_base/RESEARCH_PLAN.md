# Multi-USV continuous marine observation research base
Independent project; source/data/checkpoints remain remote.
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
