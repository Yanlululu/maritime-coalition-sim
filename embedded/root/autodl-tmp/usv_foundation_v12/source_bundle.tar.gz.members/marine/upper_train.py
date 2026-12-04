"""On-policy, paired-scenario REINFORCE for the physical marine observation world.

HeteroMRTA references: worker.py (multiple sampled rollouts and arithmetic
mean baseline), driver.py (Adam, log-probability objective and gradient clip).
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .lower import load_lower
from .scheduler import UPPER_FORMAT, make_upper, run_mission
from .world import World


def terminal_return(result, horizon, n_targets):
    """Seconds-equivalent loss. Early incidents cannot outperform safe completions.

    A success receives minus measured makespan. Failures lose the horizon,
    unserved target fraction times horizon and a termination-specific penalty.
    One quarter of the unused horizon discourages very early terminations.
    """
    if result["reason"] == "success":
        return -result["makespan"]
    penalty = {"timeout": 0.5, "collision": 2.0}[result["reason"]]
    unserved = 1.0 - result["completed"] / n_targets
    unused = max(0.0, horizon - result["time"])
    return -(1.0 + penalty + unserved) * horizon - 0.25 * unused


def _gradient(policy, trajectories, advantages, horizon, optimizer, batch_size):
    """Recompute selected log probabilities in bounded batches at unchanged weights."""
    choices = [
        (choice, advantage / horizon)
        for episode, advantage in zip(trajectories, advantages)
        for choice in episode
    ]
    total_loss = 0.0
    device = next(policy.parameters()).device
    optimizer.zero_grad(set_to_none=True)
    for start in range(0, len(choices), batch_size):
        batch = choices[start:start + batch_size]
        decisions = [c for c, _ in batch]
        tasks = torch.as_tensor(np.stack([c.tasks for c in decisions]), device=device)
        agents = torch.as_tensor(np.stack([c.agents for c in decisions]), device=device)
        mask = torch.as_tensor(np.stack([c.mask for c in decisions]), device=device)
        current = torch.tensor([c.usv for c in decisions], device=device)
        actions = torch.tensor([c.action for c in decisions], device=device)
        adv = torch.tensor([v for _, v in batch], dtype=torch.float32, device=device)
        _, logps = policy(tasks, agents, mask, current)
        selected = logps.gather(1, actions[:, None]).squeeze(1)
        # Eq. (8), averaged over scenarios' beta draws. Scaling returns by
        # fixed horizon changes units but preserves the gradient direction.
        loss = -(selected * adv).sum() / len(trajectories)
        loss.backward()
        total_loss += float(loss.detach())
    grad_norm = float(torch.nn.utils.clip_grad_norm_(
        policy.parameters(), max_norm=100.0, error_if_nonfinite=True
    ))
    if grad_norm > 0:
        optimizer.step()
    return total_loss, grad_norm


def _digest(path):
    sha256 = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            sha256.update(block)
    return sha256.hexdigest()


def _save(path, data):
    temp = path.with_suffix(".tmp")
    torch.save(data, temp)
    temp.replace(path)


def _subseed(seed, update, rollout):
    return int(np.random.SeedSequence([seed, update, rollout]).generate_state(1)[0])


def _resume_log(path, start, record):
    """Keep previously logged physical rollouts; tag replayed work after a crash."""
    if not path.exists():
        return
    # A system interruption can leave an unfinished final JSON line. Preserve
    # those bytes separately; don't join them with the next valid record.
    with path.open("rb+") as stream:
        good_end = 0
        for line in stream:
            try:
                json.loads(line)
            except (ValueError, UnicodeDecodeError):
                stream.seek(good_end)
                partial = stream.read()
                path.with_name(path.stem + ".interrupted.jsonl").write_bytes(partial)
                stream.seek(good_end)
                stream.truncate()
                break
            good_end = stream.tell()
    with path.open("a", encoding="utf-8") as stream:
        if path.stat().st_size and not _ends_in_newline(path):
            stream.write("\n")
        stream.write(json.dumps({"event": "resume", "from_update": start, "checkpoint": record}) + "\n")


def _ends_in_newline(path):
    with path.open("rb") as stream:
        stream.seek(-1, 2)
        return stream.read(1) == b"\n"


def train_upper(config: dict, out: Path, lower_path: Path):
    """Fit the scheduler against a frozen, on-disk marine ring controller.

    'updates' is the total target update index, including a resumed prefix.
    Use resume=True in the same directory or pass a checkpoint path to fork a run.
    Each update uses one physical instance and independently sampled policies.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "upper.pt"
    log_path = out / "upper_train.jsonl"
    resume = config.get("resume", False)
    checkpoint_path = path if resume is True else Path(resume) if resume else None
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True) if resume else {}
    if checkpoint and checkpoint.get("format") != UPPER_FORMAT:
        raise ValueError("Expected a marine-observation-upper-v2 checkpoint")
    cfg = {
        "updates": 12, "beta": 4, "scenarios": [[6, 3], [9, 4]], "seed": 73011,
        "horizon": 180.0, "period": 12.0, "agility": 1.0, "lr": 1e-5,
        "device": "cpu", "threads": 1, "batch_size": 16, "checkpoint_every": 1,
        "observation": "range", "initialization": "random", "cfm_open_limit": 1,
        **checkpoint.get("config", {}), **{k: v for k, v in config.items() if k != "resume"},
    }
    beta = int(cfg["beta"])
    updates = int(cfg["updates"])
    horizon = float(cfg["horizon"])
    if beta < 2 or updates < 1 or horizon <= 0 or cfg["batch_size"] < 1 or cfg["checkpoint_every"] < 1:
        raise ValueError("Use beta>=2, positive horizon, updates, batch_size and checkpoint_every")
    if not cfg["scenarios"]:
        raise ValueError("At least one fleet/target setting is required")
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, int(cfg["threads"])))
    device = torch.device(cfg["device"])
    lower_digest = _digest(lower_path)
    if resume and checkpoint["lower_sha256"] != lower_digest:
        raise ValueError("The supplied lower controller differs from the frozen training controller")
    lower = load_lower(lower_path, device=device)
    if cfg["initialization"] not in ("random", "upstream"):
        raise ValueError("Upper initialization must select random or upstream")
    if resume and cfg["observation"] != checkpoint["config"].get("observation", "legacy"):
        raise ValueError("Resuming requires the same observation schema")
    policy = make_upper(cfg["observation"]).to(device)
    initial_digest = checkpoint.get("initialization_sha256")
    if not resume and cfg["initialization"] == "upstream":
        from .transfer_init import initialize_from_reference
        source = initialize_from_reference(policy, cfg.get("upstream_checkpoint"))
        initial_digest = _digest(source)
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg["lr"])
    decay = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2000, gamma=0.98)
    start = 0
    optimized_updates = 0
    if resume:
        policy.load_state_dict(checkpoint["policy"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        decay.load_state_dict(checkpoint["lr_schedule"])
        start = int(checkpoint["update"])
        optimized_updates = int(checkpoint["optimized_updates"])
        if updates <= start:
            if path.resolve() != checkpoint_path.resolve():
                _save(path, checkpoint)
            return path
        _resume_log(log_path, start, str(checkpoint_path))
    elif path.exists() or log_path.exists():
        raise FileExistsError(f"Upper experiment already exists in {out}. Use resume or a fresh run directory.")
    del checkpoint

    for update in range(start + 1, updates + 1):
        n_usv, n_targets = cfg["scenarios"][(update - 1) % len(cfg["scenarios"])]
        scenario_seed = _subseed(seed, update, 0)
        trajectories, records, returns = [], [], []
        for rollout in range(beta):
            action_seed = _subseed(seed, update, rollout + 1)
            world = World(n_usv, n_targets, scenario_seed, agility=cfg["agility"], horizon=horizon)
            decisions = []
            result = run_mission(world, lower, policy, period=cfg["period"], sample=True,
                                 seed=action_seed, cfm=True, experience=decisions,
                                 cfm_open_limit=int(cfg["cfm_open_limit"]))
            value = terminal_return(result, horizon, n_targets)
            trajectories.append(decisions)
            returns.append(value)
            records.append({
                "action_seed": action_seed, "return": value, "choices": len(decisions),
                **{k: result[k] for k in (
                    "reason", "time", "makespan", "completed", "completion_times",
                    "steps", "physics_steps", "min_usv_distance", "min_target_distance",
                    "event_count", "cfm_stats"
                )}
            })
        baseline = float(np.mean(returns))
        advantages = (np.asarray(returns) - baseline).tolist()
        loss, grad = _gradient(policy, trajectories, advantages, horizon, optimizer, int(cfg["batch_size"]))
        if grad > 0:
            optimized_updates += 1
            decay.step()
        record = {
            "event": "update", "update": update, "scenario_seed": scenario_seed,
            "n_usv": n_usv, "n_targets": n_targets, "beta": beta, "horizon": horizon,
            "period": cfg["period"], "agility": cfg["agility"], "baseline": baseline,
            "advantages": advantages, "loss": loss, "grad_norm": grad,
            "optimized_updates": optimized_updates, "lr": optimizer.param_groups[0]["lr"],
            "lower_sha256": lower_digest, "rollouts": records,
            "observation": cfg["observation"], "initialization": cfg["initialization"],
            "initialization_sha256": initial_digest,
            "cfm_mode": "causal_homogeneous", "cfm_open_limit": int(cfg["cfm_open_limit"]),
        }
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        if update % cfg["checkpoint_every"] == 0 or update == updates:
            _save(path, {
                "format": UPPER_FORMAT, "update": update,
                "optimized_updates": optimized_updates, "policy": policy.state_dict(),
                "optimizer": optimizer.state_dict(), "lr_schedule": decay.state_dict(),
                "lower_file": Path(lower_path).name, "lower_sha256": lower_digest, "config": cfg,
                "initialization_sha256": initial_digest,
            })
    return path
