"""Fine-tune HeteroMRTA on complete offline survey episodes, then reload and evaluate it."""

import argparse
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from .allocation import CHECKPOINT_FORMAT, ChoiceInputs, PublishedAllocator
from .engine import run
from .mission_input import with_roster


@dataclass(frozen=True)
class Sample:
    inputs: ChoiceInputs
    index: int
    log_probability: float


def exploration_log_probs(policy, inputs, temperature, uniform_mix):
    native = policy.log_probabilities(inputs)
    tempered = torch.log_softmax(native / temperature, dim=0)
    if uniform_mix == 0:
        return tempered
    uniform = torch.full_like(tempered, math.log(uniform_mix / len(inputs.ids)))
    return torch.logaddexp(tempered + math.log1p(-uniform_mix), uniform)


class SamplingAllocator:
    """Draw from the behavior distribution whose log likelihood is differentiated later."""

    backend = "HeteroMRTA AttentionNet, masked survey policy sampling, CPU"

    def __init__(self, policy, temperature, uniform_mix, seed):
        self.policy = policy
        self.temperature = temperature
        self.uniform_mix = uniform_mix
        self.rng = torch.Generator(device="cpu").manual_seed(seed)
        self.samples: list[Sample] = []

    def choose(self, agent_id, agents, tasks, allowed, coordinate_scale):
        # Store only decision-time inputs. Physics ticks never enter the autograd graph.
        with torch.inference_mode(False):
            inputs = self.policy.prepare(agent_id, agents, tasks, allowed, coordinate_scale)
        if len(inputs.ids) == 1:
            return inputs.ids[0], {inputs.ids[0]: 1.0}
        with torch.no_grad():
            log_probs = exploration_log_probs(
                self.policy, inputs, self.temperature, self.uniform_mix
            )
            probabilities = log_probs.exp()
            index = int(torch.multinomial(probabilities, 1, generator=self.rng).item())
        self.samples.append(Sample(inputs, index, float(log_probs[index])))
        return inputs.ids[index], dict(zip(inputs.ids, probabilities.tolist()))


def episode_record(result, deadline):
    outcome = result["outcome"]
    elapsed = float(result["elapsed_s"])
    completed = int(result["completed_tasks"])
    total = int(result["total_tasks"])
    reward = -elapsed / deadline
    if outcome != "completed":
        reward -= 2.0 + (1.0 - completed / total)
    if outcome == "clearance_violation":
        reward -= 1.0
    if not math.isfinite(reward):
        raise ValueError("Non-finite episode return.")
    return {"outcome": outcome, "elapsed_s": elapsed, "completed_tasks": completed,
            "total_tasks": total, "return": reward}


def variant(raw, seed, jitter_fraction):
    """Displace each prerecorded sampling site's full track by a fixed, independent offset."""
    case = deepcopy(raw)
    rng = np.random.default_rng(seed)
    radius = float(case["coordinate_scale_m"]) * jitter_fraction
    offsets = {}
    for site in case["tasks"]:
        offset = rng.uniform(-radius, radius, size=2)
        points = np.array(site["track"], dtype=float)
        points[:, 1:3] += offset
        site["track"] = points.tolist()
        offsets[site["id"]] = offset.tolist()
    return case, offsets


def derived_seed(base, group, index):
    return int(np.random.SeedSequence([base, group, index]).generate_state(1)[0])


def snapshot(model):
    return [parameter.detach().clone() for parameter in model.parameters()]


@torch.no_grad()
def change_since(before, model):
    squared = 0.0
    count = 0
    for original, current in zip(before, model.parameters()):
        delta = current - original
        squared += delta.square().sum().item()
        count += torch.count_nonzero(delta).item()
    return {"l2": math.sqrt(squared), "changed_scalars": count}


def reinforce_update(policy, optimizer, rollouts, temperature, uniform_mix):
    returns = [record["return"] for record, _ in rollouts]
    baseline = fmean(returns)
    loss_value = 0.0
    optimizer.zero_grad(set_to_none=True)
    for record, samples in rollouts:
        advantage = record["return"] - baseline
        record["advantage"] = advantage
        if advantage == 0:
            continue
        for sample in samples:
            log_probs = exploration_log_probs(policy, sample.inputs, temperature, uniform_mix)
            loss = -advantage * log_probs[sample.index] / len(rollouts)
            loss.backward()
            loss_value += loss.detach().item()
    norm = torch.nn.utils.clip_grad_norm_(policy.model.parameters(), 1.0, error_if_nonfinite=True)
    change = {"l2": 0.0, "changed_scalars": 0}
    if norm.item() > 0:
        before = snapshot(policy.model)
        optimizer.step()
        change = change_since(before, policy.model)
    return {"return_baseline": baseline, "loss": loss_value,
            "pre_clip_gradient_norm": norm.item(), "parameter_change": change}


def evaluate(cases, policy, controller):
    records = []
    for label, case, seed, offsets in cases:
        result = run(case, policy=policy, controller=controller, record=False)
        records.append({"case": label, "scenario_seed": seed, "site_offsets_m": offsets,
                        **episode_record(result, float(case["duration_s"]))})
    return records


def evaluation_summary(records):
    complete = [row["elapsed_s"] for row in records if row["outcome"] == "completed"]
    return {"cases": len(records), "safe_completions": len(complete),
            "mean_completed_makespan_s": fmean(complete) if complete else None,
            "mean_return": fmean(row["return"] for row in records)}


@contextmanager
def staged_path(destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, prefix=f".{destination.name}.",
                            suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
    finally:
        temporary.unlink(missing_ok=True)


def train(args):
    torch.set_num_threads(1)
    raw = json.loads(args.scenario.read_text(encoding="utf-8-sig"))
    deadline = float(raw["duration_s"])
    if not math.isfinite(deadline) or deadline <= 0:
        raise ValueError("The scenario must specify a positive finite duration_s.")
    policy = PublishedAllocator()
    initial = snapshot(policy.model)
    if args.controller_kind == "course":
        from .course_control import CourseController
        controller = CourseController(args.controller)
    else:
        from .control import SurveyController
        controller = SurveyController(args.controller)
    optimizer = torch.optim.Adam(policy.model.parameters(), lr=args.lr)

    eval_seed = args.eval_seed if args.eval_seed is not None else args.seed + 100_000
    cases = []
    if not args.mission_training:
        cases.append(("unmodified_template", raw, None, {}))
        for index in range(args.eval_count):
            seed = derived_seed(eval_seed, 2, index)
            case, offsets = variant(raw, seed, args.jitter_fraction)
            cases.append((f"heldout_variant_{index + 1}", case, seed, offsets))
    original_evaluation = evaluate(cases, policy, controller)

    updates = []
    rosters = list(raw.get("duty_rosters", {})) if args.mission_training else []
    for index in range(args.updates):
        case_seed = derived_seed(args.seed, 0, index)
        case, offsets = variant(raw, case_seed, args.jitter_fraction)
        roster = rosters[index % len(rosters)] if rosters else None
        case = with_roster(case, roster)
        rollouts = []
        for order in range(args.rollouts):
            seed = derived_seed(args.seed, 1, index * args.rollouts + order)
            sampler = SamplingAllocator(policy, args.temperature, args.uniform_mix, seed)
            result = run(case, policy=sampler, controller=controller, record=False)
            record = episode_record(result, deadline)
            record["sampling_seed"] = seed
            record["sampled_choices"] = [
                {"task": s.inputs.ids[s.index], "log_probability": s.log_probability}
                for s in sampler.samples
            ]
            rollouts.append((record, sampler.samples))
        step = reinforce_update(policy, optimizer, rollouts, args.temperature, args.uniform_mix)
        updates.append({"update": index + 1, "scenario_seed": case_seed, "site_offsets_m": offsets,
                        "rollouts": [record for record, _ in rollouts], **step})
        if roster is not None:
            updates[-1]["duty_roster"] = roster
            updates[-1]["available_vessels"] = [v["id"] for v in case["vessels"]]
        print(f"update {index + 1}/{args.updates}  mean_return={step['return_baseline']:.5f}"
              f"  changed_scalars={step['parameter_change']['changed_scalars']}", flush=True)

    total_change = change_since(initial, policy.model)
    effective = sum(step["parameter_change"]["changed_scalars"] > 0 for step in updates)
    # A particular mission can have only forced assignments or equal schedule returns.
    # Its final policy is still executable; record any zero update explicitly.
    published = args.mission_training or total_change["changed_scalars"] > 0
    metadata = {"format": CHECKPOINT_FORMAT, "seed": args.seed, "updates": args.updates,
                "nonzero_updates": effective, "initial_weights": "HeteroMRTA published best_model"}
    with staged_path(args.output) as model_tmp, staged_path(args.metrics) as metrics_tmp:
        torch.save({**metadata, "state_dict": policy.model.state_dict()}, model_tmp)
        reloaded = PublishedAllocator(model_tmp)
        # Both policies see the identical unmodified template and held-out perturbations.
        trained_evaluation = evaluate(cases, reloaded, controller)
        pairs = []
        for original, trained in zip(original_evaluation, trained_evaluation):
            pair = {k: original[k] for k in ("case", "scenario_seed", "site_offsets_m")}
            for key, row in (("published_weights", original), ("reloaded_weights", trained)):
                pair[key] = {k: row[k] for k in (
                    "outcome", "elapsed_s", "completed_tasks", "total_tasks", "return"
                )}
            pairs.append(pair)
        metrics = {
            "algorithm": "Episodic REINFORCE from public HeteroMRTA weights",
            "scenario": str(args.scenario), "frozen_controller": str(args.controller),
            "controller_kind": args.controller_kind,
            "training_seed": args.seed, "eval_seed": eval_seed,
            "selection": "Final update at a fixed budget; evaluation uses greedy decoding.",
            "sampling": {"rollouts_per_shared_case": args.rollouts,
                         "temperature": args.temperature, "uniform_mix": args.uniform_mix,
                         "likelihood": "(1-uniform_mix) * softmax(native_log_p / temperature) + uniform_mix / eligible_count",
                         "baseline": "Arithmetic mean of returns for all sampled schedules on this case."},
            "adam_lr": args.lr, "gradient_clip_norm": 1.0,
            "return_definition": "-elapsed/deadline - I(failed)*(2 + unfinished_fraction) - I(clearance_violation)",
            "scenario_variation": {"axis_half_width_fraction_of_coordinate_scale": args.jitter_fraction,
                                   "description": "One independent fixed translation per prerecorded sampling site; vessel count and tracks retained."},
            "updates": updates, "nonzero_updates": effective, "final_parameter_change": total_change,
            "checkpoint_published": published,
        }
        if args.mission_training:
            metrics.pop("eval_seed")
            metrics["selection"] = "Final mission-training checkpoint, reloaded for execution."
            metrics["training_rosters"] = {name: raw["duty_rosters"][name] for name in rosters}
            metrics["policy_parameters_updated"] = total_change["changed_scalars"] > 0
        else:
            metrics["paired_greedy_evaluation"] = pairs
            metrics["heldout_summary"] = {
                "scope": ("Independent displacement seeds on the same survey template; template row excluded."
                          if args.jitter_fraction > 0 else
                          "Position jitter disabled; repeated evaluations of one unmodified template."),
                "published_weights": evaluation_summary(original_evaluation[1:]),
                "reloaded_weights": evaluation_summary(trained_evaluation[1:]),
            }
        metrics_tmp.write_text(json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False)
                               + "\n", encoding="utf-8")
        if published:
            model_tmp.replace(args.output)
        metrics_tmp.replace(args.metrics)
    if not published:
        raise RuntimeError("No model parameter changed. Diagnostics were saved and no checkpoint was published.")
    print(json.dumps({"checkpoint": str(args.output), "metrics": str(args.metrics),
                      "nonzero_updates": effective, "final_parameter_change": total_change}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", type=Path, required=True)
    parser.add_argument("--controller", type=Path, required=True)
    parser.add_argument("--controller-kind", choices=("speed", "course"), default="speed",
                        help="Frozen survey controller used for training and paired evaluation.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--updates", type=int, default=8)
    parser.add_argument("--rollouts", type=int, default=6)
    parser.add_argument("--eval-seed", type=int)
    parser.add_argument("--eval-count", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--temperature", type=float, default=3.0)
    parser.add_argument("--uniform-mix", type=float, default=0.2)
    parser.add_argument("--jitter-fraction", type=float, default=0.025)
    parser.add_argument("--mission-training", action="store_true",
                        help="Save the final policy for mission execution without a comparative evaluation")
    args = parser.parse_args()
    if args.seed < 0 or (args.eval_seed is not None and args.eval_seed < 0):
        parser.error("Seeds must be nonnegative.")
    if args.updates < 1 or args.rollouts < 2 or args.eval_count < 1:
        parser.error("Require at least one update, two rollouts per case and one evaluation variant.")
    if not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("Learning rate and temperature must be positive and finite.")
    if not 0 <= args.uniform_mix < 1 or not math.isfinite(args.jitter_fraction) or args.jitter_fraction < 0:
        parser.error("Require 0 <= uniform mix < 1 and a finite nonnegative position jitter.")
    paths = (args.scenario, args.controller, args.output, args.metrics)
    if len({path.resolve() for path in paths}) != len(paths):
        parser.error("Scenario, controller, output checkpoint and metrics paths must be distinct.")
    train(args)


if __name__ == "__main__":
    main()
