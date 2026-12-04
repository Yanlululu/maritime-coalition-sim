"""Persistent process-owned physics worlds with one batched learner Actor.

Workers own environment state and receive actual joint actions. They do not
load policies, estimate task durations, or train models. Every returned row
comes from World.step. The parent alone performs GPU inference and SAC updates.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import traceback

import numpy as np


def _physics_worker(connection, settings):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import torch
    torch.set_num_threads(1)
    from .features import observe
    from .sac import BOIDS_END, EGO_DIM, fuse_actions, pack_observation
    from .train import _continue_training_coalition, _episode_record, _factory
    slot = None
    packed = None
    try:
        while True:
            request = connection.recv()
            if request[0] == "close":
                break
            try:
                if request[0] == "reset":
                    _, episode_id, step, reset_seed = request
                    slot = _factory(settings, np.random.default_rng(reset_seed), episode_id, step)
                    _continue_training_coalition(slot)
                    packed = pack_observation(observe(slot["world"]))
                    response = {"observation": packed, "n_usv": slot["world"].n_usv,
                                "L_agi": slot["L_agi"], "mode": slot["mode"]}
                elif request[0] == "step":
                    _, joint, global_step = request
                    if slot is None or slot["world"].done:
                        raise RuntimeError("A process world must be reset before stepping")
                    world = slot["world"]
                    slot['theta_sum'] = slot.get('theta_sum', 0.) + float(joint[:, 2].sum())
                    slot['theta_count'] = slot.get('theta_count', 0) + len(joint)
                    rewards = world.step(fuse_actions(packed[:, EGO_DIM:BOIDS_END], joint))
                    slot["return"] += float(np.mean(rewards))
                    slot["steps"] += 1
                    _continue_training_coalition(slot)
                    successor = pack_observation(observe(world))
                    if not np.isfinite(rewards).all() or not np.isfinite(successor).all():
                        raise FloatingPointError("Worker generated a nonfinite physical transition")
                    response = {"successor": successor, "rewards": rewards, "terminal": bool(world.done),
                                "record": _episode_record(slot, global_step),
                                "n_usv": world.n_usv, "L_agi": slot["L_agi"], "mode": slot["mode"]}
                    packed = successor
                elif request[0] == "report":
                    response = None if slot is None or slot["world"].done else _episode_record(slot, request[1], "budget_boundary")
                else:
                    raise ValueError(f"Unknown worker command: {request[0]}")
                connection.send(("ok", response))
            except BaseException:
                connection.send(("error", traceback.format_exc()))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        connection.close()


class ProcessCollector:
    """Synchronous physics batches with deterministic ordered result consumption."""

    def __init__(self, settings, rng, actor, episodes_started=0):
        self.settings, self.rng, self.actor = settings, rng, actor
        self.workers = min(int(settings["workers"]), int(settings["worlds"]))
        if self.workers < 2:
            raise ValueError("ProcessCollector requires at least two worlds/workers")
        self.episodes_started = int(episodes_started)
        self.processes, self.connections = [], []
        self.observations = [None] * self.workers
        self.info = [None] * self.workers
        context = mp.get_context("spawn")
        thread_variables = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
        old_environment = {key: os.environ.get(key) for key in thread_variables}
        try:
            # Child imports see these bounds before NumPy/BLAS initialization;
            # restoring the parent's environment does not alter live children.
            for key in thread_variables:
                os.environ[key] = "1"
            for _ in range(self.workers):
                parent, child = context.Pipe()
                process = context.Process(target=_physics_worker, args=(child, settings), daemon=True)
                process.start()
                child.close()
                self.processes.append(process)
                self.connections.append(parent)
        except BaseException:
            self.close()
            raise
        finally:
            for key, value in old_environment.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def _receive(self, index):
        status, value = self.connections[index].recv()
        if status != "ok":
            raise RuntimeError(f"Physics worker {index} failed:\n{value}")
        return value

    def batch(self, global_step, remaining):
        count = min(self.workers, int(remaining))
        resetting = []
        for index in range(count):
            if self.observations[index] is None:
                reset_seed = int(self.rng.integers(0, 2**31 - 1))
                self.connections[index].send(("reset", self.episodes_started, global_step, reset_seed))
                self.episodes_started += 1
                resetting.append(index)
        for index in resetting:
            reply = self._receive(index)
            self.observations[index], self.info[index] = reply["observation"], reply
        packed = np.concatenate(self.observations[:count])
        # One device transfer and one shared network inference for this fleet
        # batch. Warmup rows are replaced by logged random joint actions.
        joint_batch = self.actor.behavior(packed, explore=True)
        joints, offset = [], 0
        for index in range(count):
            size = len(self.observations[index])
            joint = joint_batch[offset:offset + size].copy()
            if global_step + index < self.settings["warmup"]:
                joint = self.rng.uniform(-1.0, 1.0, (size, 3)).astype(np.float32)
                joint[:, 2] = 0.5 * (joint[:, 2] + 1.0)
            if self.settings.get("policy_mode", "fusion") == "sac":
                joint[:, 2] = 1.0
            joints.append(joint)
            offset += size
            self.connections[index].send(("step", joint, global_step + index + 1))
        transitions = []
        for index in range(count):
            reply = self._receive(index)
            reply.update(state=self.observations[index], joint=joints[index])
            self.observations[index] = None if reply["terminal"] else reply["successor"]
            self.info[index] = reply
            transitions.append(reply)
        return transitions

    def unfinished_records(self, step):
        for connection in self.connections:
            connection.send(("report", step))
        records = [self._receive(index) for index in range(self.workers)]
        return [record for record in records if record is not None]

    def close(self):
        for connection in self.connections:
            try:
                connection.send(("close",))
            except (EOFError, BrokenPipeError, OSError):
                pass
        for process in self.processes:
            process.join(timeout=5.0)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2.0)
        for connection in self.connections:
            connection.close()
        self.connections, self.processes = [], []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
