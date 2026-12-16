"""Outcome-blind, preregistered acquisition populations and sampling weights."""
from collections import Counter, defaultdict
import copy
import hashlib
import numpy as np
from .records import canonical_json

NATURAL_PROTOCOL = "natural-landmarks-v12"
NEARBY_EXTERNAL_DISTANCE_M = 40.0


def natural_contexts(m):
    """Ten distinct prospective contexts per final size; no outcome-dependent choices."""
    if m not in (3, 4, 5, 6):
        raise ValueError("final coalition size must be 3..6")
    if m == 3:
        landmarks = [("early", float(t), 0., float(t)) for t in (0, 2, 4, 6, 8)]
        landmarks += [("holding", 0., fraction, float(cap))
                      for fraction, cap in zip((.15, .30, .45, .60, .75), (12, 16, 20, 24, 28))]
        arms = [(landmark, 0) for landmark in landmarks]
    else:
        landmarks = [("early", float(t), 0., float(t)) for t in (0, 5, 10)]
        landmarks += [("holding", 0., .25, 20.), ("holding", 0., .50, 30.)]
        arms = [(landmark, arm) for landmark in landmarks for arm in (0, 1)]
    result = []
    for index, ((stage, warmup, hold, cap), arm) in enumerate(arms):
        base = max(3, m - 1 - (m % 2)) if arm else m
        result.append(dict(context_id=index, final_count=m, base_count=base,
                           stage=stage, warmup_s=warmup, hold_fraction_requested=hold,
                           landmark_cap_s=cap, reinforcement_arm=arm,
                           planned_reinforcement=bool(arm)))
    return result


def natural_population(sources):
    """Uniform source cases × uniform m × ten uniform predeclared contexts.

    This is a controlled experimental population with natural scene deadlines,
    not a claim about how often real-world missions/landmarks occur.
    """
    if not sources:
        raise ValueError("a frozen source population is required")
    if len({scene["id"] for _, scene in sources}) != len(sources):
        raise ValueError("duplicate frozen source case")
    tiers = Counter(scene["design"]["difficulty"] for _, scene in sources)
    population = []
    for entry, scene in sorted(sources, key=lambda item: item[1]["id"]):
        if scene["split"] not in {"train", "dev"} or scene["n_usv"] != 6 or scene["n_targets"] != 1:
            raise ValueError("natural acquisition uses only frozen train/dev 6/1 cases")
        tier = scene["design"]["difficulty"]
        for m in range(3, 7):
            for context in natural_contexts(m):
                stratum = f"{m}|{context['context_id']}|{tier}"
                design = {**context, "difficulty": tier, "stratum": stratum,
                          "reference_case_probability": 1./len(sources),
                          "reference_stratum_probability": tiers[tier]/len(sources)/40.,
                          "case_probability_given_stratum": 1./tiers[tier],
                          "reference_joint_probability": 1./(len(sources)*40.),
                          "reference_population": "uniform_frozen_cases_x_uniform_size_x_declared_contexts",
                          "population_risk_is_real_world_prevalence": False}
                population.append({"source_scene": scene, "source_scene_sha256": entry["sha256"], "sampling_design": design})
    return population


def select_natural_design(sources, *, states=None, seed=1212, tier_proposal=None):
    """Stratified sampling without replacement from an outcome-free finite frame.

    Q is the actual allocated stratum probability, not an unachieved requested
    probability. P/Q is exact for the declared reference experiment. No outcome
    or trajectory is read. Unavailable landmarks remain prospective attempts.
    """
    population = natural_population(sources)
    strata = defaultdict(list)
    for item in population:
        strata[item["sampling_design"]["stratum"]].append(item)
    keys = sorted(strata)
    size = len(population) if states is None else int(states)
    if not len(keys) <= size <= len(population):
        raise ValueError(f"states must cover every stratum without replacement: {len(keys)}..{len(population)}")
    if tier_proposal is not None:
        if set(tier_proposal) != {"low", "medium", "high"} or any(not np.isfinite(v) or v <= 0 for v in tier_proposal.values()) or not np.isclose(sum(tier_proposal.values()), 1.):
            raise ValueError("proposal tier probabilities must be positive and sum to one")
    requested = np.array([tier_proposal[key.split('|')[-1]]/40. if tier_proposal else len(strata[key])/len(population) for key in keys])
    raw = requested * size
    quotas = np.floor(raw).astype(int)
    for index in np.argsort(-(raw - quotas), kind="stable")[:size-int(quotas.sum())]:
        quotas[index] += 1
    if any(n < 1 or n > len(strata[key]) for key, n in zip(keys, quotas)):
        raise ValueError("requested stratification omits a reference stratum or exceeds its finite cases; no resampling/duplication is allowed")
    rng = np.random.default_rng(seed)
    selected = []
    for key, quota in zip(keys, quotas):
        values = strata[key]
        for index in rng.permutation(len(values))[:int(quota)]:
            item = copy.deepcopy(values[int(index)])
            design = item["sampling_design"]
            q = float(quota)/size
            design.update(proposal_stratum_probability=q,
                          proposal_joint_probability=q/len(values),
                          proposal_case_probability=sum(float(n)/size for k, n in zip(keys, quotas)
                                                        if k.split('|')[-1] == key.split('|')[-1])/len(values),
                          sampling_weight=design["reference_stratum_probability"]/q,
                          inclusion_probability=float(quota)/len(values),
                          population_stratum_size=len(values), selected_stratum_size=int(quota),
                          proposed_attempts=size, population_contexts=len(population),
                          selection="predeclared stratified without replacement; no outcome access",
                          label_population="conditional on an observable registered landmark; no unavailable-attempt substitution")
            selected.append(item)
    rng.shuffle(selected)
    return selected


def validate_sampling_weight(record):
    design = record["sampling_design"]
    keys = ("reference_stratum_probability", "proposal_stratum_probability", "case_probability_given_stratum",
            "reference_joint_probability", "proposal_joint_probability", "reference_case_probability", "proposal_case_probability")
    if any(not np.isfinite(design[key]) or not 0 < design[key] <= 1 for key in keys):
        raise ValueError("sampling probabilities must be finite and in (0,1]")
    p, q, c = (design[key] for key in keys[:3])
    weight = record["sampling_weight"]
    if (not np.isfinite(weight) or weight <= 0 or not np.isclose(weight, p/q, atol=1.e-12, rtol=1.e-12) or
            not np.isclose(design["sampling_weight"], weight, atol=1.e-12, rtol=1.e-12) or
            not np.isclose(design["reference_joint_probability"], p*c, atol=1.e-12, rtol=1.e-12) or
            not np.isclose(design["proposal_joint_probability"], q*c, atol=1.e-12, rtol=1.e-12)):
        raise ValueError("sampling_weight must equal the exact preregistered P/Q, including source-case probability")
    for key in ('reference_joint_probability','proposal_joint_probability'):
        if key in record and (not np.isfinite(record[key]) or not np.isclose(record[key], design[key], atol=1e-12, rtol=1e-12)):
            raise ValueError('Top-level joint probability differs from the predeclared sampling design')


def unchanged_natural_scene(source, configured):
    original, candidate = copy.deepcopy(source), copy.deepcopy(configured)
    original.pop("initial_assignments", None)
    candidate.pop("initial_assignments", None)
    if original != candidate:
        raise ValueError("natural collection may only change initial membership, never physical state/deadline/target parameters")


def active_external_snapshot(world, target_id=0):
    primary = np.asarray(world._crews[target_id], dtype=int)
    groups = [{"target_id": int(j), "member_ids": list(map(int, members))}
              for j, members in enumerate(world._crews) if j != target_id and len(members) >= 3 and not world.confirmed[j]]
    external = np.array([member for group in groups for member in group["member_ids"]], dtype=int)
    distance = float(np.linalg.norm(world.state[primary, None, :2] - world.state[None, external, :2], axis=2).min()) if len(primary) and len(external) else None
    return {"active_external_coalitions": groups, "external_member_ids": external.tolist(),
            "minimum_main_external_distance_m": distance, "nearby_threshold_m": NEARBY_EXTERNAL_DISTANCE_M,
            "nearby_active_external_coalition": bool(distance is not None and distance <= NEARBY_EXTERNAL_DISTANCE_M)}
