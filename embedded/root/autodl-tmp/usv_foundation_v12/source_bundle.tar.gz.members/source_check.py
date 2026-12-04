"""Execute original environments and compare preserved modules without modifying refs.

The source-network comparison uses the public network classes, equal weights,
and a zero-extended observation adapter. It verifies the preserved architecture;
it does not claim the new marine observations or task rewards equal the old task.
"""

import argparse
import importlib.util
import json
import os
import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def git_info(path):
    def git(*args):
        return subprocess.check_output(
            ["git", "--no-optional-locks", "-C", str(path), *args], text=True
        ).strip()

    status = git("status", "--porcelain", "--untracked-files=all")
    if status:
        raise RuntimeError(f"Archive differs from its Git commit: {path}\n{status}")
    return {"commit": git("rev-parse", "HEAD"), "url": git("remote", "get-url", "origin"),
            "tracked_files": len(git("ls-files").splitlines()), "status_porcelain": status}


def hull_comparison(ar):
    from marine.dynamics import advance_hulls, body_components
    source = module_at("upstream_hull", ar / "train/envs/modules.py")
    records = []
    for current in ([0.12, -0.08, 0.0], [0.12, -0.08, 0.018]):
        hull = source.WAMV()
        hull.reset(np.array([0., 0.]), 0.27)
        simulated = np.array([[0., 0., 0.27, 0., 0., 0.]])
        drift = np.array(current)
        differences = []
        for thrust in ([300., 210.], [1200., -730.], [0., 0.], [-100., -50.]):
            hull.step(thrust, drift)
            for _ in range(hull.N):
                advance_hulls(simulated, np.array([thrust]), drift[None], hull.dt)
            uv = body_components(hull.velocity_r[:2], np.array(hull.theta))
            original = np.array([hull.x, hull.y, hull.theta, *uv, hull.velocity_r[2]])
            differences.append(float(np.abs(simulated[0] - original).max()))
        if not np.isfinite(simulated).all() or max(differences) > 1e-10:
            raise RuntimeError(f"Ported hull differs from upstream: {differences}")
        if np.linalg.norm(simulated[0, :2]) <= 0:
            raise RuntimeError("Original hull did not move")
        records.append({"current_world": current, "policy_steps": len(differences),
                        "simulation_seconds": len(differences) * hull.N * hull.dt,
                        "original_final_state_body": original.tolist(),
                        "ported_final_state_body": simulated[0].tolist(),
                        "max_abs_state_difference": max(differences)})
    return records


def original_environment(ar, source_nets):
    """Execute the unmodified original TADEnv with its own ActorAdap."""
    source_path = str(ar / "train")
    sys.path.insert(0, source_path)
    try:
        from envs.TADgame import TADEnv
        np.random.seed(73)
        torch.manual_seed(73)
        environment = TADEnv(defender_num=3, boid_state=True, form_reward=True)
        observation, _ = environment.reset(agility=2.0, noisy_agility=False)
        actor = source_nets.ActorAdap(
            environment.feature1_dim, environment.feature2_dim, 3, 512
        ).eval()
        initial_positions = np.array([boat.pos.copy() for boat in environment.defender_list])
        records = []
        for _ in range(4):
            with torch.inference_mode():
                joint, _ = actor(torch.as_tensor(observation, dtype=torch.float32),
                                 deterministic=True, with_logprob=False)
            observation, rewards, done, info = environment.step(joint.numpy(), controller="AdaRes")
            boats = np.array([[boat.x, boat.y, boat.theta, *boat.velocity_r]
                              for boat in environment.defender_list])
            target = np.array([environment.attacker.x, environment.attacker.y,
                               environment.attacker.theta, *environment.attacker.velocity_r])
            if not all(np.isfinite(value).all() for value in (observation, rewards, boats, target)):
                raise FloatingPointError("Original TADEnv generated a nonfinite transition")
            records.append({"time": float(environment.Current_T), "done_code": int(done),
                            "mean_reward": float(np.asarray(rewards).mean()),
                            "joint_action": joint.tolist()})
            if done:
                break
        final_positions = np.array([boat.pos.copy() for boat in environment.defender_list])
        displacement = float(np.linalg.norm(final_positions - initial_positions))
        if not records or environment.Current_T <= 0 or displacement <= 0:
            raise RuntimeError("Original TADEnv did not perform a physical step")
        return {"seed": 73, "controller": "AdaRes", "actor": "original random-initialized ActorAdap",
                "target_controller": "original APF", "observation_shape": list(observation.shape),
                "policy_steps": len(records), "simulation_seconds": float(environment.Current_T),
                "fleet_displacement_norm_m": displacement, "steps": records,
                "final_usv_state_world": boats.tolist(), "final_target_state_world": target.tolist(),
                "scope": "original reset and physical steps; not a trained-policy performance result"}
    finally:
        sys.path.remove(source_path)


def _copy_linear(target, source, extend_neighbor=False):
    with torch.no_grad():
        if extend_neighbor:
            if source.in_features != 2 or target.in_features < source.in_features:
                raise ValueError("Expected original two-feature neighbor embedding")
            target.weight.zero_()
            target.weight[:, :source.in_features].copy_(source.weight)
            target.bias.copy_(source.bias)
        else:
            target.load_state_dict(source.state_dict(), strict=True)


def lower_network_comparison(source_nets):
    """Numerical equivalence on the unchanged observation subspace.

    Ego and Boids dimensions are instantiated with the marine interface widths.
    The original two neighbor features are placed in the first two columns of
    the marine embedding, and added columns are zero-weighted in this diagnostic
    only. The trained policy itself is not modified.
    """
    from marine.lower import (LowerPolicy, TwinCritic, WIDTH, FORCE_START,
                              BOIDS_FEATURES, BOIDS_END, MASK_START, OBS_DIM,
                              MAX_NEIGHBORS, NEIGHBOR_DIM)
    torch.manual_seed(731)
    source_actor = source_nets.ActorAdap(FORCE_START, BOIDS_FEATURES + 2, 3, WIDTH).eval()
    source_critic = source_nets.CriticSAC(FORCE_START, BOIDS_FEATURES + 2, 3, WIDTH).eval()
    port_actor, port_critic = LowerPolicy().eval(), TwinCritic().eval()
    for destination, origin in [
        (port_actor.observation.ego, source_actor.f1),
        (port_actor.observation.boids, source_actor.f2),
        (port_actor.hidden1, source_actor.l1), (port_actor.hidden2, source_actor.l2),
        (port_actor.mean, source_actor.mean_layer), (port_actor.log_std, source_actor.log_std_layer),
        (port_actor.action_embedding, source_actor.a1), (port_actor.adapter, source_actor.adap_layer),
    ]:
        _copy_linear(destination, origin)
    _copy_linear(port_actor.observation.neighbor, source_actor.t1, extend_neighbor=True)
    for branch, names in [(port_critic.q1, ("f1", "f2", "t1", "a1", "l1", "l2", "l3")),
                          (port_critic.q2, ("f3", "f4", "t2", "a2", "l4", "l5", "l6"))]:
        destinations = (branch.observation.ego, branch.observation.boids,
                        branch.observation.neighbor, branch.joint_action,
                        branch.hidden1, branch.hidden2, branch.value)
        for index, (destination, name) in enumerate(zip(destinations, names)):
            _copy_linear(destination, getattr(source_critic, name), extend_neighbor=index == 2)

    records = []
    with torch.inference_mode():
        for crew_size in (3, 4, 5, 6):
            count, neighbors = 7, crew_size - 1
            prefix = torch.randn(count, BOIDS_END)
            original_neighbors = torch.randn(count, neighbors, 2)
            original = torch.cat((prefix, original_neighbors.flatten(1)), dim=1)
            # Padded entries are deliberately nonzero: only the mask may remove them.
            padded = torch.randn(count, MAX_NEIGHBORS, NEIGHBOR_DIM)
            padded[:, :neighbors, :2] = original_neighbors
            mask = torch.zeros(count, MAX_NEIGHBORS)
            mask[:, :neighbors] = 1
            packed = torch.cat((prefix, padded.flatten(1), mask), dim=1)
            if packed.shape[1] != OBS_DIM or MASK_START != BOIDS_END + MAX_NEIGHBORS * NEIGHBOR_DIM:
                raise RuntimeError("Packed observation interface changed")
            errors = {}
            for deterministic, label in [(True, "deterministic"), (False, "sampled")]:
                torch.manual_seed(900 + crew_size)
                source_action, source_logp = source_actor(original, deterministic=deterministic)
                torch.manual_seed(900 + crew_size)
                port_action, port_logp = port_actor(packed, deterministic=deterministic)
                errors[label + "_joint_action"] = float((source_action - port_action).abs().max())
                errors[label + "_log_probability"] = float((source_logp - port_logp).abs().max())
                sq1, sq2 = source_critic(original, source_action)
                pq1, pq2 = port_critic(packed, source_action)
                errors[label + "_q1"] = float((sq1 - pq1).abs().max())
                errors[label + "_q2"] = float((sq2 - pq2).abs().max())
            if not all(np.isfinite(value) and value <= 2e-6 for value in errors.values()):
                raise RuntimeError(f"Lower-network numerical equivalence failed: {crew_size}, {errors}")
            records.append({"coalition_size": crew_size, "batch_size": count,
                            "valid_neighbors": neighbors, "max_abs_errors": errors})
    return {"width": WIDTH, "neighbor_adapter": "two original features zero-extended to marine input width",
            "original_neighbor_features": 2, "marine_neighbor_features": NEIGHBOR_DIM,
            "actor_parameters_original_interface": sum(p.numel() for p in source_actor.parameters()),
            "actor_parameters_marine_interface": sum(p.numel() for p in port_actor.parameters()),
            "critic_parameters_original_interface": sum(p.numel() for p in source_critic.parameters()),
            "critic_parameters_marine_interface": sum(p.numel() for p in port_critic.parameters()),
            "tolerance": 2e-6, "cases": records,
            "scope": "equal-weight architecture and masked-mean equivalence; new task semantics are not equated"}


def upper_source_check(mr):
    source_path = str(mr)
    sys.path.insert(0, source_path)
    try:
        from attention import AttentionNet
        from env.task_env import TaskEnv
        from parameters import TrainParams
        scenario = TaskEnv((3, 3), (3, 3), (3, 3), traits_dim=5, seed=73)
        scenario.init_state()
        net = AttentionNet(TrainParams.AGENT_INPUT_DIM, TrainParams.TASK_INPUT_DIM,
                           TrainParams.EMBEDDING_DIM)
        with torch.serialization.safe_globals([np.core.multiarray.scalar, np.dtype,
                                               type(np.dtype("float64"))]):
            upstream_ckpt = torch.load(mr / "model/save/checkpoint.pth",
                                      map_location="cpu", weights_only=True)
        net.load_state_dict(upstream_ckpt["best_model"])
        net.eval()
        eligible, event_time = scenario.next_decision()
        usv = int(eligible[0][0])
        tasks, agents, mask = scenario.agent_observe(usv)
        with torch.inference_mode():
            inputs = (torch.as_tensor(tasks).float(), torch.as_tensor(agents).float(),
                      torch.as_tensor(mask).bool(), torch.tensor([[[usv]]]))
            probabilities, _ = net(*inputs)
            from marine.attention import AttentionNet as MarineAttention
            port = MarineAttention(TrainParams.AGENT_INPUT_DIM, TrainParams.TASK_INPUT_DIM,
                                   TrainParams.EMBEDDING_DIM).eval()
            port.load_state_dict(upstream_ckpt["best_model"], strict=True)
            ported, _ = port(*inputs)
            difference = float((ported - probabilities).abs().max())
        if difference > 2e-5:
            raise RuntimeError(f"Ported attention differs from the original: {difference}")
        if not torch.isfinite(probabilities).all() or abs(float(probabilities.sum()) - 1.) > 1e-5:
            raise RuntimeError("Original scheduling distribution is invalid")
        action = int(probabilities.argmax())
        scenario.current_time = event_time
        _, applied, _ = scenario.agent_step(usv, action, 0)
        if not applied:
            raise RuntimeError("Original dispatcher rejected its first allocation")
        return {"scope": "original environment, official best_model, original first allocation",
                "usvs": scenario.agents_num, "tasks": scenario.tasks_num,
                "event_time": float(event_time), "selected_action": action,
                "action_applied": bool(applied), "probabilities": probabilities[0].tolist(),
                "ported_probability_max_abs_difference": difference,
                "strict_state_dict_entries": len(port.state_dict())}
    finally:
        sys.path.remove(source_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refs", type=Path, default=Path(__file__).resolve().parent.parent / "refs")
    parser.add_argument("--out", type=Path, default=Path("results/source_check.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(73)
    np.random.seed(73)
    ar, mr = args.refs.resolve() / "ARBoids", args.refs.resolve() / "HeteroMRTA"
    info = {"ARBoids": git_info(ar), "HeteroMRTA": git_info(mr),
            "python": platform.python_version(), "packages": {}}
    for package in ("numpy", "torch", "matplotlib", "scipy", "pandas", "pyyaml", "ray", "natsort"):
        try:
            info["packages"][package] = version(package)
        except PackageNotFoundError:
            info["packages"][package] = None
    nets = module_at("upstream_low_net", ar / "train/policy/networks.py")
    hull_records = hull_comparison(ar)
    info["ARBoids"].update({
        "hull_comparison": hull_records,
        "max_abs_ported_state_difference": max(x["max_abs_state_difference"] for x in hull_records),
        "original_environment": original_environment(ar, nets),
        "lower_network_comparison": lower_network_comparison(nets),
    })
    info["HeteroMRTA"].update(upper_source_check(mr))
    # Imports and real environment operations must not have written into refs.
    for name, path in (("ARBoids", ar), ("HeteroMRTA", mr)):
        after = git_info(path)
        if after["commit"] != info[name]["commit"]:
            raise RuntimeError(f"{name} source commit changed during the diagnostic")
        info[name]["status_porcelain_after_execution"] = after["status_porcelain"]
    info["scope"] = ("Original minimal execution and port equivalence only. "
                     "No training success rate or research performance is inferred from these checks.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
