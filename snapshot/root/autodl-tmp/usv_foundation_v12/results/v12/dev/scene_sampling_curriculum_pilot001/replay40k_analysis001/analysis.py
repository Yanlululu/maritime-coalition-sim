"""Prepared read-only Replay statistics; never constructs a model or World.

Run only after a complete checkpoint has been retained at the real milestone.
Importing this file, or --help, does not import torch or open a checkpoint.
"""
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
import re

REASONS = ("safe_success", "intra_collision", "inter_collision", "target_collision", "timeout")
PURE_CONTRACT = dict(schema="marine-physical-sac-v1", policy_mode="sac", ego_dim=19,
    own_dim=19, context_dim=8, context_kind="observable_obstacle_kinematics",
    neighbor_dim=7, max_neighbors=5, packed_dim=67,
    role_frame="target-motion-front-clockwise-v1")


def identity(stat):
    return dict(device=stat.st_dev, inode=stat.st_ino, bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def distribution(values):
    values = values.double().reshape(-1)
    if not len(values):
        return dict(n=0, mean=None, std=None, min=None, max=None, quantiles=None)
    quantiles = torch.quantile(values, torch.tensor([.1, .25, .5, .75, .9, .95], dtype=torch.float64))
    return dict(n=len(values), mean=float(values.mean()), std=float(values.std(unbiased=False)),
        min=float(values.min()), max=float(values.max()),
        quantiles=dict(zip(("p10", "p25", "p50", "p75", "p90", "p95"), quantiles.tolist())))


def fraction(mask):
    return float(mask.float().mean()) if len(mask) else None


def all_member_gap(state):
    """Reconstruct bearings from pure physical coordinates, excluding clipping.

    Every vessel row is a correlated view of its crew; these are not independent
    coalition samples. The result includes members outside the effective ring.
    """
    if not len(state):
        return dict(usable_rows=0, usable_fraction=None, gap_degrees=distribution(torch.empty(0)))
    own = -state[:, :2]
    neighbors = state[:, 27:62].reshape(-1, 5, 7)
    neighbor_valid = state[:, 62:67].bool()
    relative = torch.cat((own[:, None, :], neighbors[:, :, :2] + own[:, None, :]), dim=1)
    valid = torch.cat((torch.ones((len(state), 1), dtype=torch.bool), neighbor_valid), dim=1)
    counts = valid.sum(1)
    unclipped = (state[:, :2].abs() < 8).all(1) & ((neighbors[:, :, :2].abs() < 8).all(2) | ~neighbor_valid).all(1)
    defined = ((torch.linalg.vector_norm(relative, dim=2) > 1.e-12) | ~valid).all(1)
    usable = unclipped & defined & (counts >= 3) & (state[:, 13] > .5)
    angles = torch.atan2(relative[:, :, 1], relative[:, :, 0]).masked_fill(~valid, float("inf")).sort(1).values
    gaps = angles[:, 1:] - angles[:, :-1]
    gaps = gaps.masked_fill(torch.arange(5)[None, :] >= counts[:, None] - 1, -float("inf"))
    wrap = angles[:, 0] + 2 * torch.pi - angles.gather(1, (counts - 1)[:, None]).squeeze(1)
    maximum = torch.maximum(gaps.max(1).values, wrap)[usable] * (180 / torch.pi)
    return dict(usable_rows=int(usable.sum()), usable_fraction=fraction(usable),
        gap_degrees=distribution(maximum), gap_le160_fraction=fraction(maximum <= 160),
        gap_gt180_fraction=fraction(maximum > 180),
        interpretation="All crew bearings reconstructed from unclipped current observations; not the effective-member task criterion")


def support(state):
    active = state[:, 13] > .5
    valid3 = state[:, 11] >= .5
    hold = state[:, 12] > 0
    return dict(vessel_rows=len(state), active_fraction=fraction(active),
        valid_ge3_count=int(valid3.sum()), valid_ge3_fraction=fraction(valid3),
        valid_ge3_among_active_fraction=fraction(valid3[active]),
        effective_members=distribution(state[:, 11] * 6),
        hold_positive_count=int(hold.sum()), hold_positive_fraction=fraction(hold),
        hold_positive_among_active_fraction=fraction(hold[active]),
        hold_over_T_hold=distribution(state[:, 12]),
        max_hold_fraction_of_T_hold=float(state[:, 12].max()) if len(state) else None,
        range_over_R=distribution(state[:, 9]), range_at_upper_clip_fraction=fraction(state[:, 9] >= 8),
        effective_member_gap_degrees=distribution(state[:, 10] * 360),
        all_member_geometry=all_member_gap(state),
        body_u_mps=distribution(state[:, 4] * 3), body_v_mps=distribution(state[:, 5] * 3),
        body_r_radps=distribution(state[:, 6]),
        body_u_abs_mean_mps=float(state[:, 4].abs().mean() * 3) if len(state) else None,
        body_v_abs_mean_mps=float(state[:, 5].abs().mean() * 3) if len(state) else None,
        body_r_abs_mean_radps=float(state[:, 6].abs().mean()) if len(state) else None)


def window(replay, indices, label):
    current = replay["state"][indices]
    successor = replay["successor"][indices]
    # Stratify both ends by the crew at transition collection. Terminal success
    # may release the crew and clear successor membership; do not relabel it m=1.
    crew = torch.round(current[:, 16] * 6).long()
    active = current[:, 13] > .5
    mask_crew = current[:, 62:67].bool().sum(1) + 1
    if bool((active & ((crew < 3) | (crew > 6) | (crew != mask_crew))).any()):
        raise ValueError("Pure observation crew size disagrees with its neighbor mask")
    rare = (current[:, 11] >= .5) | (successor[:, 11] >= .5) | (current[:, 12] > 0) | (successor[:, 12] > 0)
    return dict(scope=label, vessel_rows=len(current),
        terminal_vessel_rows=int((replay["terminal"][indices].reshape(-1) > .5).sum()),
        either_end_valid3_or_hold_fraction=fraction(rare),
        state=support(current), successor=support(successor),
        by_current_coalition_size={str(m): dict(vessel_rows=int((crew == m).sum()),
            state=support(current[crew == m]), successor=support(successor[crew == m])) for m in (3, 4, 5, 6)},
        unassigned_or_other_size_rows=int(((crew < 3) | (crew > 6)).sum()))


def terminal_counts(records):
    counts = Counter(row["reason"] for row in records)
    if any(reason not in REASONS for reason in counts):
        raise ValueError("Unknown real training terminal category")
    return dict(terminal_episodes=len(records), reasons={reason: counts[reason] for reason in REASONS},
        safe_completion_rate=counts["safe_success"] / len(records) if records else None,
        collision_rate=sum(counts[x] for x in REASONS if x.endswith("collision")) / len(records) if records else None,
        hold_resets_sum=sum(sum(row.get("hold_resets", [])) for row in records))


def log_window(path, step, width):
    # Snapshot exactly the bytes visible at open. Later appended training cannot
    # enter this diagnostic; a partial final line is retained in the source hash
    # but excluded, and completed malformed lines are not silently ignored.
    with path.open("rb") as stream:
        before = identity(os.fstat(stream.fileno()))
        raw = stream.read(before["bytes"])
        after = identity(os.fstat(stream.fileno()))
    if len(raw) != before["bytes"] or after["bytes"] < before["bytes"]:
        raise RuntimeError("Training log shrank during its prefix snapshot")
    lines = raw.splitlines(keepends=True)
    partial = bool(lines and not lines[-1].endswith(b"\n"))
    if partial:
        lines = lines[:-1]
    selected = []
    through = []
    nonterminal = 0
    for line_number, line in enumerate(lines, 1):
        row = json.loads(line)
        if row.get("event") != "episode" or int(row.get("step", 0)) > step:
            continue
        if row.get("terminal") is not True:
            nonterminal += 1
            continue
        through.append(row)
        if step - width < int(row["step"]) <= step:
            selected.append({key: row[key] for key in (
                "step", "episode_id", "scenario_id", "scenario_seed", "scenario_sha256",
                "n_usv", "n_targets", "difficulty", "L_agi", "elapsed_s", "return",
                "reason", "terminal", "confirmed", "hold_resets") if key in row})
            selected[-1].update(source_line=line_number, source_line_sha256=hashlib.sha256(line).hexdigest())
    episodes = [row.get("episode_id") for row in through]
    if None in episodes or len(set(episodes)) != len(episodes):
        raise ValueError("Ambiguous or duplicate training episode identity; no automatic deduplication")
    return dict(path=str(path), source_prefix_sha256=hashlib.sha256(raw).hexdigest(),
        prefix_bytes=len(raw), file_identity_before=before, file_identity_after=after,
        partial_final_line_excluded=partial, lower_step_exclusive=step-width, upper_step_inclusive=step,
        through_checkpoint=terminal_counts(through), latest_window=terminal_counts(selected),
        by_size={str(m): terminal_counts([r for r in selected if r.get("n_usv") == m]) for m in (3, 4, 5, 6)},
        by_difficulty={key: terminal_counts([r for r in selected if str(r.get("difficulty")) == key])
                       for key in sorted({str(r.get("difficulty")) for r in selected})},
        nonterminal_episode_records_through_checkpoint=nonterminal, records=selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="Retained complete checkpoint; no live model selection")
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--train-log", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--expected-step", type=int, default=80000)
    parser.add_argument("--recent-transitions", type=int, default=10000)
    parser.add_argument("--training-window-steps", type=int, default=20000)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-fA-F]{64}", args.expected_sha256):
        parser.error("--expected-sha256 must contain exactly 64 hexadecimal characters")
    if min(args.expected_step, args.recent_transitions, args.training_window_steps) <= 0:
        parser.error("Step and window sizes must be positive")
    if args.out.exists():
        raise FileExistsError("Preserve existing diagnostic evidence")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    global torch
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    # Pin one inode. Hash and torch.load use the same descriptor; an atomic
    # replacement of the training path cannot redirect the parsed bytes.
    with args.checkpoint.open("rb") as stream:
        before = identity(os.fstat(stream.fileno()))
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != args.expected_sha256.lower():
            raise ValueError("Retained checkpoint SHA mismatch; refusing deserialization")
        stream.seek(0)
        checkpoint = torch.load(stream, map_location="cpu", weights_only=True)
        after = identity(os.fstat(stream.fileno()))
    if before != after:
        raise RuntimeError("Pinned checkpoint changed in place; no statistics emitted")
    if checkpoint.get("format") != "marine-foundation-sac-v3" or checkpoint.get("checkpoint_kind") != "full_training_state":
        raise ValueError("Expected the complete explicit v3 training checkpoint")
    if int(checkpoint.get("step", -1)) != args.expected_step:
        raise ValueError("Wrong actual checkpoint step; no nearest-point substitution")
    if checkpoint.get("observation_contract") != PURE_CONTRACT or checkpoint["training"].get("observation_contract") != PURE_CONTRACT:
        raise ValueError("Only the unchanged 67-dimensional pure-SAC contract is supported")
    if checkpoint["config"].get("policy_mode") != "sac" or checkpoint["config"].get("experiment_role") != "pilot":
        raise ValueError("Expected the explicitly designated pure-SAC pilot")
    if checkpoint.get("imitation_updates") != 0 or checkpoint.get("imitation_env_steps") != 0:
        raise ValueError("The diagnostic requires the pilot's actual BC=0 provenance")
    replay = checkpoint.get("replay")
    if not isinstance(replay, dict):
        raise ValueError("Inference-only checkpoints do not contain Replay support")
    size, capacity, cursor = (int(replay[key]) for key in ("size", "capacity", "cursor"))
    if not 0 < size <= capacity or not 0 <= cursor < capacity or size < args.recent_transitions:
        raise ValueError("Invalid or insufficient Replay cursor/size")
    if size < capacity and cursor != size:
        raise ValueError("Partially filled Replay cursor is inconsistent")
    for key in ("state", "successor"):
        value = replay[key]
        if tuple(value.shape) != (size, 67) or not torch.isfinite(value).all():
            raise ValueError("Replay shape or finiteness disagrees with the fixed observation schema")
    recent = ((cursor - args.recent_transitions + torch.arange(args.recent_transitions)) % capacity
              if size == capacity else torch.arange(size - args.recent_transitions, size))
    result = dict(schema="pure67-readonly-replay-support-v1", observed_at_utc=datetime.now(timezone.utc).isoformat(),
        checkpoint_path=str(args.checkpoint), checkpoint_sha256=digest,
        pinned_file_identity_before=before, pinned_file_identity_after=after,
        actual_full_checkpoint_step=int(checkpoint["step"]), actual_updates=int(checkpoint["training"]["updates"]),
        BC_updates=checkpoint["imitation_updates"], BC_env_steps=checkpoint["imitation_env_steps"],
        seed=checkpoint["config"].get("seed"), observation_contract=PURE_CONTRACT,
        replay=dict(size=size, capacity=capacity, cursor=cursor, observation_dim=replay.get("observation_dim")),
        latest=window(replay, recent, f"Latest {args.recent_transitions} vessel transitions in FIFO order"),
        all_cached=window(replay, slice(0, size), "All currently retained vessel transitions; aggregate order is irrelevant"),
        training=log_window(args.train_log, args.expected_step, args.training_window_steps),
        World_steps=0, actor_or_critic_constructed=False, policy_inference=False, optimizer_updates=0,
        limitations=["Replay rows are correlated per-vessel transitions, not independent episodes or a scenario-balanced sample.",
            "Recent and full buffers may have different curriculum/scene composition; support differences are descriptive, not causal.",
            "Historical main 80k has retained aggregates only; this script does not claim matched initial states or identical windows.",
            "hold is reported as fraction of T_hold; no physical-second conversion is inferred from absent per-row configuration.",
            "range/kinematics were clipped in stored observations; ranges at 8R are upper-censored.",
            "All-member gap is reconstructed only for active unclipped coordinates; effective-member gap remains the actual stored task metric.",
            "Completed tasks can clear successor membership; both ends are stratified by current-state crew size."])
    args.out.mkdir(parents=True)
    (args.out/"support.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    (args.out/"analysis.py").write_bytes(Path(__file__).read_bytes())
    manifest = dict(checkpoint_sha256=digest, training_log_prefix_sha256=result["training"]["source_prefix_sha256"],
        files={p.name: dict(bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
               for p in sorted(args.out.iterdir()) if p.is_file()})
    (args.out/"sha256_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(dict(out=str(args.out), actual_step=result["actual_full_checkpoint_step"],
        support_sha256=manifest["files"]["support.json"]["sha256"], checkpoint_sha256=digest)))


if __name__ == "__main__":
    main()
