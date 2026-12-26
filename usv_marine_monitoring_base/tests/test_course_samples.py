from copy import deepcopy
import pytest
from scripts.export_course_samples import join, check_outcome, MEMBER, TASK


def source():
    crew = [0, 1, 2]
    trial = dict(target_id=0, time_s=30., deadline_s=45., safe_confirmation=True, censored=False,
                 completion_s=40., conditional_time_s=10., observation="confirmed", members=crew,
                 members_before=[], dispatched=crew, action="start", state_id="frame", just_released=crew,
                 task_features=dict(dict.fromkeys(TASK, 0), remaining_deadline_s=15., mode="hidden",
                                    members_count=3),
                 member_features=[dict(dict.fromkeys(MEMBER, 0), id=i) for i in crew],
                 candidate="abc", external_active=[], min_external_distance_m=None)
    event = dict(rows=[trial], time_s=30., idle=crew, target_id=0, state_id="frame", intervention="immediate",
                 unavailable=[dict(candidate="abcd", reason="insufficient_idle_members")])
    return dict(split="train", source_group="g", source_id="s", run_id="s", events=[event],
                horizon_s=45., checkpoint_sha256="actor", actor_weight=.1, role_frame="frame",
                integrator="midpoint", controller_version="v")


def test_reference_duplicates_neither_cross_splits_nor_reweight_training():
    src = source()
    rows, missing, _, _ = join([src, deepcopy(src)])
    assert len(rows) == len(missing) == 1
    assert "mode" not in rows[0]["inputs"]["task"] and "id" not in rows[0]["inputs"]["members"][0]
    assert rows[0]["labels"]["duration_mask"]
    for change in (dict(split="dev"), dict(source_group="different"), dict(actor_weight=.2)):
        with pytest.raises(ValueError):
            join([src, dict(src, **change)])
    other = deepcopy(src)
    other["events"][0]["rows"][0].update(completion_s=41., conditional_time_s=11.)
    with pytest.raises(ValueError):
        join([src, other])


@pytest.mark.parametrize("observation,value", [("deadline_failure", False), ("other_collision", None)])
def test_duration_mask_only_for_observed_success(observation, value):
    src = source()
    record = src["events"][0]["rows"][0]
    record.update(safe_confirmation=value, observation=observation, censored=value is None, completion_s=None)
    with pytest.raises(ValueError):
        check_outcome(record)
    record.update(conditional_time_s=None)
    labels = join([src])[0][0]["labels"]
    assert labels["safe_confirmation"] is value
    assert labels["probability_mask"] is (value is not None) and not labels["duration_mask"]
