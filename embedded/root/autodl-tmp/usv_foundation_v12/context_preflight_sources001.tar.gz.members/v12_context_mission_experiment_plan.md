# Observable-context and mixed-mission candidate — not yet trained

This is an isolated controller/collection candidate. The active project and its
running main/critic-initialization experiments are unchanged. Final experiment
code and resource admission must be bound before any candidate learning begins.

## Evidence and scope

The actual fusion73 main log contains 1,833 single-target episode/budget rows and
no multi-target training. Its fixed 400k-checkpoint diagnostic has 0/32 successful
multi-target missions, 14 collisions and 18 timeouts, with no constraint
violations. Six of ten vessel-target collisions involve foreign active or
pending targets. These observations do not establish a unique cause.

The separate zero-step diagnostic proves an input ambiguity: changing only a
foreign target's velocity or a foreign hull's body velocity leaves all three
focal members' legacy fusion inputs and Boids actions byte-identical. The pure
SAC nearest-obstacle context changes only for members for which that entity is
nearest. This is a synthetic instantaneous observability counterexample, not a
counterfactual replay of the measured collision episodes.

The candidate adds exactly the existing eight physical nearest-obstacle values
to fusion's context: 69 to 77 packed values, context Linear input 10 to 18. It
retains own19, five7-value coalition neighbors, full-width512 MOE/Decision,
conditional Gaussian Adapter and twin critics. Pure SAC remains67 and receives
no Boids feature or teacher data. Old schemas remain explicit; no shape-based
checkpoint guessing. Boids fields, all physical parameters, natural deadlines,
safety code/horizon and frozen libraries are unchanged. Nearest switching and
omitted second threats remain limitations; this is not full-world observability.

The event engine exposes a single action-boundary generator, reused by the
ordinary run_mission and the candidate process collector. Scheduling takes no
physical time. A boundary returns the actual preceding World.step reward,
action-time assignments, physical successor and next post-dispatch state.
Natural physical terminals are distinct from administrative truncation.
The common IDLE execution adapter is applied explicitly; assigned learned
actions remain unchanged. No scheduler provides continuous-action teacher labels.

## Candidate comparison to prepare

Two development arms will share the same original fusion73@400k full parent
(SHA256539907c9186ae826260dd41e8df00ef9a0c285f0800ab7100fd543e96f77eebe),
learning/entropy settings and mixed-mission collector. Arm A retains the explicit
legacy69 schema. Arm B uses the new77 schema. Only three context weight matrices
(Actor, Q1, Q2) and both target-critic copies need eight extra columns; only the
new columns and their Adam moments are zero-filled and logged. All
other parameters, optimizer states and alpha states must be preserved. Random
streams are restored after construction. There is no new BC.

Both arms start an empty, real200k-vessel Replay. Missing new physical values are
not fabricated for old replay rows. The first4k World steps collect the parent's
stochastic learned actions, with the first update immediately after the4000th
collected World step; later even steps use one SAC update, as before. Each arm
is limited to80k new World steps and38,001 new updates;
the198,001 parent RL updates and4,000 historical BC updates remain separate.
No automatic extension, main promotion or relabeling as from-scratch training.

Two physics workers alternate equal single/multi strata at each batch. Single
resets sample uniformly from400 frozen train cases; multi resets uniformly from
200 frozen6_3/9_4 train cases. Each reset chooses Fixed3Parallel or NearestDistance
uniformly as the environment scheduler. L_agi stays1 after the completed parent
curriculum. Source states/deadlines are untouched. Uniform active-vessel-row
Replay does not imply equal scene, mission or stratum mass; report the actual
counts. The collector receives absolute parent-step plus local-step, preserving
the completed curriculum and stochastic policy action selection rather than
accidentally restarting random warmup or L_agi=0.4.

Raw collector responses retain all physically advanced hulls. Only action-time
assigned rows enter learned-policy Replay: IDLE actions are executed by the
separate common rule, not the Actor. A confirmed task's release/reassignment
ends that vessel's lower-controller option and masks its Bellman bootstrap,
while the real multi-target World continues. The physical world_done flag and
natural terminal labels remain separate. Global collision/timeout ends all
active options. This is the same confirmed-task terminal meaning as existing
single-target training, shared by A and B; it is not an observation-window cutoff.
The worker checks that an active assignment change follows actual confirmation.

At initial,20k,40k,60k,80k, retain the same100 single-target dev cases and the same
fixed32 multi-target diagnostic cases/methods. Use the standard evaluation
implementation with the explicitly bound live diagnostic Actor; weights remain
in a private diagnostic format that cannot be registered as a main checkpoint.
Every attempted outcome, direct collision/counter record, trajectory and event
is retained. No eval/holdout scenario outcome is used.

Before learning, require code/physics identity checks, correct schemas, no
target-model access, and paired real event-loop traces. Parameter migration
must preserve unchanged tensors exactly and verify action/Q equivalence within
declared floating precision on identical current states. Changing Linear input
width can change floating operation order; do not promise bitwise equivalence
between architectures. Within each implementation snapshots remain deterministic.

The proposed development screen is conjunctive at both60k and80k: B has at least
two fewer multi-target collisions than A, no fewer target confirmations, at most
one additional single-target collision, and no more than three fewer single
successes than A. B must also retain at least69/100 single safe completions and
at most5/100 single collisions at both points. At80k it must achieve at least
three safe multi-target missions. Missing points fail. All intermediate results
remain visible. This is a small development screen, not a release gate or an
independent replication. It tests the added physical context under the same
mixed training; it does not isolate the benefit of mixed training versus the
historical single-only main run.

## Execution boundary

No candidate model training has started. Preparation and its first functional
preflight are separate from the actual paired learning protocol. The active
critic-only initialization pilot completes before admitting another heavy
diagnostic. Remote CPU admission keeps the existing18-of20 total cap, accounts
for other research, and leaves at least4GiB RAM. Scientific changes never alter
the resource guard or frozen tests. A passing screen would justify a separately
recorded adoption/replication decision; a failed screen remains failed.
