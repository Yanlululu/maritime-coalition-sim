"""Fresh behavior-cloning warmup and on-policy collection for off-policy SharedSAC.

Only active vessels enter replay. A physical release terminates their current
option even when dispatched again immediately. Episode counts, rather than
the number of successes, fix the budget. There is no development selection.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control.sac import BOIDS_END, EGO_DIM, SharedSAC
from control.train import Replay, add_collected_transition
from control.trained_course import CONTRACT, FORMAT, FUSION_SCHEMA, inputs, mask_teacher
from data.records import atomic_json, canonical_json, file_sha256
from env.scenarios import canonical_bytes, generate_scene
from env.thesis import generate_batch
from env.world import COURSE_FRAME, World
from scheduling.dispatch_baseline import DispatchBaseline
from scheduling.engine import mission_boundaries
from scheduling.execution import FleetExecutionController

SETTINGS = dict(policy_mode="fusion", device="cpu", observation_schema=FUSION_SCHEMA,
                theta_init=.16, trim_action=-1./3., theta_noise="gaussian",
                initial_log_std=-2., initial_adapter_log_std=-2.,
                gamma=.995, tau=.005, grad_clip=10.,
                initial_alpha=.001, initial_adapter_alpha=.0005,
                learning_rate=.0003, actor_learning_rate=.00001, adapter_target_entropy=-2.5)
SEED = 7200
BATCH = 96
PRETRAIN = 1000
CAPACITY = 120000
WARMUP = 512
PERIOD = 6
TEACHER_LR = .0004


def actor_hash(actor):
    raw = sha256()
    for name, value in actor.state_dict().items():
        raw.update(name.encode())
        raw.update(value.cpu().numpy().tobytes())
    return raw.hexdigest()


def make_learner():
    learner = SharedSAC(SETTINGS)
    mask_teacher(learner.actor)
    # The modified embedding owns new parameter objects.
    learner.actor_optimizer = torch.optim.Adam(learner.actor.parameters(),
                                                lr=SETTINGS["actor_learning_rate"], eps=1e-5)
    return learner


def source(i):
    if not 0 <= i < 600:
        raise ValueError("Scene outside reserved train range")
    index = SEED + i
    if i % 3 == 2:
        # Exercise the same rule and masked embedding at all four crew sizes.
        return generate_scene(3 + (i//3)%4, 1, 28_400_000 + index, split="train")
    scale = (6, 3) if i % 3 == 0 else (9, 4)
    return generate_batch(*scale, index, split="train", deadline=210.)


class Mailbox:
    def action_details(self, world):
        return {"action": self.command}


def collect(scene, actor=None, insert=None, *, deterministic=False):
    """No synthetic transitions. The warmup teacher supplies actions for BC only."""
    if scene["split"] != "train" and not (deterministic and scene["split"] == "dev" and insert is None):
        raise ValueError("Train data only; development is read-only")
    world = World(scene, config=dict(role_frame=COURSE_FRAME, integrator="midpoint"))
    box = Mailbox()
    executor = FleetExecutionController(box)
    driver = mission_boundaries(world, DispatchBaseline(seed=41))
    boundary = next(driver)
    rule, _, state = inputs(world)
    count = idle = projections = 0
    score = deviation = applied_gap = 0.
    weights = []
    trace = sha256()
    while not boundary.done:
        previous = world.assignments.copy()
        active = previous >= 0
        if actor is None:
            joint = np.column_stack((rule, np.zeros(world.n_usv)))
        else:
            joint = actor.behavior(state, explore=not deterministic)
        theta = joint[:, 2:3].astype(float)
        action = (1.-theta)*rule + theta*joint[:, :2]
        box.command = action
        command = executor.act(world)
        if not np.array_equal(command[active], action[active]):
            raise AssertionError("Standby changed an active command")
        boundary = driver.send(command)
        next_rule, _, successor = inputs(world)
        after = world.assignments.copy()
        terminal = boundary.world_done | (after != previous)
        if insert is not None:
            insert(dict(state=state, joint=joint, rewards=boundary.reward,
                        successor=successor, policy_terminal=terminal, terminal=boundary.world_done,
                        action_time_assignments=previous, successor_assignments=after, replay_mask=active))
        count += int(active.sum())
        idle += int((~active).sum())
        score += float(boundary.reward[active].sum())
        deviation += float(np.abs(rule[active]-joint[active, :2]).sum())
        applied_gap += float(np.abs(world.last_action[active]-rule[active]).sum())
        projections += int((np.abs(world.last_action-command)>1e-8).any(axis=1).sum())
        weights.append(joint[active, 2])
        for array in (previous, state, joint, rule, command, world.last_action, boundary.reward,
                      world.state, world.target_pos, world.confirmed):
            trace.update(array.tobytes())
        rule, state = next_rule, successor
    if not boundary.world_done or boundary.result.constraint_violations:
        raise AssertionError("Episode is incomplete")
    theta = np.concatenate(weights)
    return dict(id=scene["id"], physical_steps=world.physics_steps, controls=world.control_steps,
                active=count, idle=idle, projected=projections, terminal=world.reason,
                t=world.time, confirmations=int(world.confirmed.sum()), targets=world.n_targets,
                resets=world.hold_resets.tolist(), min_distance=world.minimum_separation,
                active_reward_sum=score, active_reward_mean=score/count, rollout_sha256=trace.hexdigest(),
                theta_mean=float(theta.mean()), theta_std=float(theta.std()),
                decision_rule_mae=deviation/(2*count), applied_rule_mae=applied_gap/(2*count))


def warm_start(actor, states, rng):
    opt = torch.optim.Adam(actor.parameters(), lr=TEACHER_LR)
    logs = []
    for i in range(PRETRAIN):
        x = torch.as_tensor(states[rng.integers(len(states), size=BATCH)])
        joint, _ = actor(x, deterministic=True, with_logprob=False)
        loss = (joint[:, :2]-x[:, EGO_DIM:BOIDS_END]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), 10., error_if_nonfinite=True)
        opt.step()
        logs.append(dict(update=i+1, mse=loss.item(), gradient_norm=float(norm)))
    return logs


def train(out, teacher, episodes):
    if teacher < 1 or episodes < 2 or teacher+episodes > 600:
        raise ValueError("Invalid number of training episodes")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    learner = make_learner()
    actor = learner.actor
    sources = [source(i) for i in range(teacher+episodes)]
    plan = dict(contract=CONTRACT, seed=SEED, actor_origin="fresh", device="cpu",
                settings=SETTINGS, scheduler="DispatchBaseline", scheduler_seed=41,
                teacher="formation-course-v1", role_frame=COURSE_FRAME, integrator="midpoint",
                teacher_episodes=teacher, teacher_updates=PRETRAIN, teacher_rate=TEACHER_LR,
                episodes=episodes, batch=BATCH, capacity=CAPACITY, warmup_controls=WARMUP,
                update_period=PERIOD, actor_selection="last update", initial_actor=actor_hash(actor),
                sources=[dict(id=s["id"], sha256=sha256(canonical_bytes(s)).hexdigest()) for s in sources],
                versions=dict(torch=str(torch.__version__), numpy=np.__version__),
                code={str(p.relative_to(ROOT)): file_sha256(p)
                      for p in [Path(__file__).resolve(), ROOT/"control/trained_course.py",
                                ROOT/"control/train.py", ROOT/"control/sac.py", ROOT/"control/course_feedback.py",
                                ROOT/"env/world.py", ROOT/"scheduling/dispatch_baseline.py",
                                ROOT/"env/targets.py", ROOT/"env/dynamics.py", ROOT/"env/geometry.py",
                                ROOT/"env/safety.py", ROOT/"control/features.py", ROOT/"control/guidance.py",
                                ROOT/"scheduling/engine.py", ROOT/"scheduling/execution.py"]})
    out.mkdir(exist_ok=False, parents=True)
    atomic_json(out/"plan.json", plan)
    demos = []
    def demonstration(frame):
        demos.append(frame["state"][frame["replay_mask"]])
    def log(row, phase):
        row.update(phase=phase, sac_updates=learner.updates)
        with (out/"episodes.jsonl").open("ab") as f:
            f.write(canonical_json(row))
        print(phase, row["id"], row["terminal"], row["controls"], learner.updates, flush=True)
    for scene in sources[:teacher]:
        log(collect(scene, insert=demonstration), "teacher")
    states = np.concatenate(demos)
    losses = warm_start(actor, states, rng)
    atomic_json(out/"imitation.json", dict(rows=len(states), trace=losses))
    bc_hash = actor_hash(actor)
    torch.save(actor.state_dict(), out/"imitation.pt")
    print("BC", len(states), losses[0], losses[-1], flush=True)
    replay = Replay(CAPACITY)
    step = inserted = 0
    metrics = []
    def insert(frame):
        nonlocal step, inserted
        inserted += add_collected_transition(replay, frame)
        step += 1
        if step >= WARMUP and step % PERIOD == 0:
            update = learner.update(replay.sample(BATCH, rng, "cpu"))
            metrics.append(dict(step=step, **update))
    for scene in sources[teacher:]:
        log(collect(scene, actor, insert), "sac")
    if not metrics or bc_hash == actor_hash(actor):
        raise RuntimeError("No SAC policy update observed")
    atomic_json(out/"updates.json", metrics)
    torch.save(dict(format=FORMAT, contract=CONTRACT, actor=actor.state_dict(), updates=learner.updates,
                    bc_updates=PRETRAIN, plan_sha256=file_sha256(out/"plan.json")), out/"actor.pt")
    report = dict(controls=step, active_insertions=inserted, updates=learner.updates,
                  after_bc=bc_hash, final_actor=actor_hash(actor), checkpoint_sha256=file_sha256(out/"actor.pt"),
                  convergence_claim=False, formal_evaluation=False)
    atomic_json(out/"summary.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--teacher", type=int, default=12)
    p.add_argument("--episodes", type=int, default=24)
    args = p.parse_args()
    train(args.out, args.teacher, args.episodes)
