"""Hand-checkable event, eligibility, and censoring tests independent of weights."""
from collections import Counter
from copy import deepcopy
from math import dist
from types import SimpleNamespace

import pytest

from data.records import decode_snapshot, encode_snapshot, snapshot_hash
from env.thesis import generate_batch
from env.world import COURSE_FRAME, World
from scripts.collect_ch5_efficacy_data import _decision
from scripts.collect_course_handoffs import (
    IMMEDIATE, OPTIONS, WAIT, _branch, _observed, _probe, _save, _unavailable,
    collect_scene, proposals, sources, summarize,
)


def _world():
    scene = generate_batch(6, 3, 0, split="dev", deadline=210.)
    return World(scene, config=dict(role_frame=COURSE_FRAME))


def test_exact_groups_deadlines_and_interventions_are_declared_before_rollout():
    cases = list(sources())
    assert len({c["source_group"] for c, _ in cases}) == 12
    assert Counter(c["cohort"] for c, _ in cases) == {
        "original_dev": 4, "original_train": 4, "joint_dev": 4}
    assert Counter((c["split"], s["n_usv"]) for c, s in cases if c["wait"]) == {
        ("dev", 6): 1, ("dev", 9): 1, ("train", 6): 1, ("train", 9): 1}
    for config, scene in cases:
        assert {t["deadline"] for t in scene["targets"]} == {config["horizon_s"]}
        if config["cohort"] == "joint_dev":
            assert config["horizon_s"] == 210.
    config, scene = cases[0]
    scene["seed"] += 1
    with pytest.raises(ValueError, match="declared"):
        collect_scene(config, scene, None)


def test_do_not_borrow_members_or_replace_a_member_with_another_busy_boat():
    world = _world()
    world.apply_decision(_decision(world, 1, [1, 2, 3], False))
    assert proposals(world, 0, [0, 4, 5]) == {"original_3": [0, 4, 5]}
    with pytest.raises(ValueError, match="fully released"):
        proposals(world, 0, [0, 1, 4])
    with pytest.raises(ValueError, match="unassigned"):
        proposals(world, 1, [0, 4, 5])


def test_choices_preserve_the_original_triple_and_explicitly_vary_membership():
    world = _world()
    before = snapshot_hash(world.save_state())
    rank = sorted(range(6), key=lambda i: dist(world.state[i, :2], world.target_pos[0]))
    original = rank[3:]
    options = proposals(world, 0, original)
    assert list(options) == list(OPTIONS)
    assert options["original_3"] == sorted(original)
    assert options["replace_one"] == sorted(original[:2] + rank[:1])
    for size in range(4, 7):
        assert options[f"expand_{size}"] == sorted(original + rank[:size-3])
    assert snapshot_hash(world.save_state()) == before


def test_lossless_snapshot_and_restore_even_when_branch_aborts():
    world = _world()
    state = {"episode": 1}

    def abort(trial):
        assert trial is not world
        assert trial.assignments[:3].tolist() == [0, 0, 0]
        state["episode"] += 1
        raise RuntimeError("test interruption")

    control = SimpleNamespace(save_state=state.copy, restore_state=state.update, act=abort)
    first = _save(world, control)
    saved = decode_snapshot(encode_snapshot(first))
    restored = _branch(world, control, saved)
    assert snapshot_hash(_save(restored, control)) == snapshot_hash(first)
    with pytest.raises(RuntimeError, match="interruption"):
        _probe(world, control, 0, [0, 1, 2], world.time, IMMEDIATE)
    assert snapshot_hash(_save(world, control)) == snapshot_hash(first)


def test_actual_source_keeps_external_intervention_and_censors_focal_crew_change():
    world = _world()
    world.time = 70.
    world.confirmed[0] = True
    world.completion_times[0] = 55.
    world.dispatch_log = [
        dict(kind="new", time=20., target_id=0),
        dict(kind="reinforcement", time=35., target_id=1),
        # A decision after confirmation at the same timestamp is irrelevant.
        dict(kind="new", time=55., target_id=2),
    ]
    actual = _observed(world, 20., 0, {55.: "end"})
    assert actual["other_dispatches"] == [world.dispatch_log[1]]
    assert actual["conditional_time_s"] == 35. and not actual["censored"]
    world.dispatch_log.insert(2, dict(kind="reinforcement", time=45., target_id=0))
    actual = _observed(world, 20., 0, {55.: "end"})
    assert actual["completion_s"] == 55. and actual["observed_s"] == 25.
    assert actual["censored"] and actual["observation"] == "crew_changed"
    assert actual["conditional_time_s"] is None and actual["safe_confirmation"] is None


def test_unreached_sources_retain_all_attempts_and_cannot_be_pooled_twice():
    config = dict(source_id="x", source_group="g", cohort="joint_dev", split="dev", wait=True,
                  source_stop="timeout", events=[_unavailable(i, "no_nonterminal_release", 210.)
                                                for i in (IMMEDIATE, WAIT)])
    summary = summarize([config])["cohorts"]["joint_dev"]
    for mode in (IMMEDIATE, WAIT):
        assert summary[mode]["attempts"] == 1 and summary[mode]["snapshots"] == 0
        assert summary[mode]["missing_candidates"] == {"no_nonterminal_release": 5}
    with pytest.raises(ValueError, match="unique"):
        summarize([config, deepcopy(config)])
    config["events"][0]["unavailable"].pop()
    with pytest.raises(ValueError, match="alternative"):
        summarize([config])
    config["events"].pop()
    with pytest.raises(ValueError, match="handoff"):
        summarize([config])


def test_pressure_variants_share_source_geometry_split_and_intervention_only_d_changes():
    pairs = list(sources(integrator="midpoint", budget_pair=120.))
    assert len(pairs) == 24 and len({cfg["source_group"] for cfg, _ in pairs}) == 12
    assert len({cfg["run_id"] for cfg, _ in pairs}) == len(pairs)
    for (base, scene), (stress, short) in zip(pairs[::2], pairs[1::2], strict=True):
        assert base["arm"] == "reference" and stress["arm"] == "stress"
        assert base["derived_sha256"] != stress["derived_sha256"]
        for key in ("geometry_sha256", "source_group", "split", "seed", "source_id", "cohort", "wait"):
            assert base[key] == stress[key]
        assert base["integrator"] == stress["integrator"] == "midpoint"
        assert scene["config"]["horizon"] > short["config"]["horizon"] == 120.
        assert {t["deadline"] for t in short["targets"]} == {120.}
        ref = deepcopy(scene)
        ref["id"] = short["id"]
        ref["config"]["horizon"] = 120.
        for t in ref["targets"]:
            t["deadline"] = 120.
        assert ref == short


@pytest.mark.parametrize("bad", [0., -1., float("nan"), float("inf"), 220.])
def test_reject_invalid_pressure_budgets(bad):
    with pytest.raises(ValueError):
        list(sources(integrator="midpoint", budget_pair=bad))


def _records():
    pair = list(sources(integrator="midpoint", budget_pair=120.))[:2]
    records = []
    for cfg, scene in pair:
        ref = cfg["arm"] == "reference"
        state_id = "state"
        row = dict(candidate="original_3", members=[0, 1, 2], observed_s=60.,
                   state_id=state_id, censored=False, safe_confirmation=ref,
                   observation="confirmed" if ref else "deadline_failure",
                   conditional_time_s=60. if ref else None, from_first_release_s=60. if ref else None)
        ev = _unavailable(IMMEDIATE, "insufficient_idle_members", 60.)
        ev["unavailable"].pop(0)
        ev.update(rows=[row], idle=row["members"], state_id=state_id, wait_s=0.)
        records.append(dict(**cfg, source_stop="safe_success" if ref else "timeout", events=[ev],
                            actor_weight=.1, role_frame=COURSE_FRAME, checkpoint_sha256="a", controller_version="test",
                            scheduling_support=[dict(local_fallback=True)], source_time_s=120.,
                            source_completion_s={0: 60., 1: 88., 2: 120.} if ref else {0: 60., 1: 88.}))
    return records


def test_pair_support_missing_is_not_physical_failure_or_a_new_split_unit():
    # Both fixture rounds have no supported planning estimate. Only the
    # second physical trajectory fails. A timeout has NO conditional time.
    summary = summarize(_records())
    assert summary["source_groups"] == 1 and summary["runs"] == 2
    assert len(summary["paired_sources"]) == 1
    base = summary["cohorts"]["original_dev"]
    stress = summary["stress"]["cohorts"]["original_dev"]
    assert base["unsupported_rounds"] == stress["unsupported_rounds"] == 1
    assert base[IMMEDIATE]["outcomes"] == {"confirmed": 1}
    assert stress[IMMEDIATE]["outcomes"] == {"deadline_failure": 1}
    trial = summary["stress"]["contrasts"][0]["trials"][0]
    assert trial["service_s"] is None and trial["total_s"] is None and trial["observed_s"] == 60.


def test_missing_or_mispaired_records_and_fabricated_timeout_times_are_rejected():
    records = _records()
    with pytest.raises(ValueError, match="pairing"):
        summarize(records[:1])
    records[1]["geometry_sha256"] = "other"
    with pytest.raises(ValueError, match="geometries"):
        summarize(records)
    records[1]["geometry_sha256"] = records[0]["geometry_sha256"]
    records[1]["events"][0]["rows"][0]["conditional_time_s"] = 0.
    with pytest.raises(ValueError, match="timing"):
        summarize(records)
