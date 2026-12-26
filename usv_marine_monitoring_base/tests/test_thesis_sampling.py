"""Independent Ch4 diagnostics. Run explicitly with pytest tests/test_thesis_sampling.py."""
from collections import Counter
import json

import pytest

from data.collecting import prepare_collection
from data.thesis_protocol import BATCH, LEGACY
from scripts.collect_ch4_rollout_data import (
    collect_state, configuration_diagnostics, planned_draw, scene_for_draw,
)

LANDMARKS = [0., 3., 6., 9., 12.]


def test_independent_balanced_design_and_shard_replay():
    seeds = set()
    for split, start in (("train", 28_200_000), ("dev", 29_200_000)):
        draws = [planned_draw(i, split, LANDMARKS) for i in range(240)]
        assert {row["seed"] for row in draws} == set(range(start, start + 240))
        for shard in range(7):
            assert draws[shard::7] == [planned_draw(i, split, LANDMARKS, seed_start=start)
                                      for i in range(shard, 240, 7)]
        counts, modes, tiers, headings, warmups = (Counter() for _ in range(5))
        for draw in draws:
            assert draw["seed"] not in seeds
            seeds.add(draw["seed"])
            scene = scene_for_draw(draw, split)
            target = scene["targets"][0]
            assert target["difficulty"] == draw["requested_difficulty"]
            if draw["external_requested"]:
                assert scene["design"]["deadline_protocol"] == BATCH
                assert {t["deadline"] for t in scene["targets"]} == {scene["config"]["horizon"]}
            else:
                assert "deadline_protocol" not in scene["design"]
            size, external = draw["m"], draw["external_requested"]
            counts[size, external] += 1
            headings[size, scene["design"]["heading_family"]] += 1
            tiers[size, external, target["difficulty"]] += 1
            modes[size, external, target["mode"]] += 1
            warmups[draw["warmup_s"], target["mode"]] += 1
        assert len(counts) == 8 and set(counts.values()) == {30}
        assert len(headings) == 16 and set(headings.values()) == {15}
        assert len(tiers) == 24 and set(tiers.values()) == {10}
        assert len(modes) == 40 and set(modes.values()) == {6}
        assert len(warmups) == 25 and set(warmups.values()) == {9, 10}
    for invalid in (28_150_000, 29_200_000, 30_100_000, 31_100_000):
        with pytest.raises(ValueError):
            planned_draw(0, "train", LANDMARKS, seed_start=invalid)
    with pytest.raises(ValueError):
        planned_draw(1, "dev", LANDMARKS, seed_start=29_299_999)
    with pytest.raises(ValueError):
        planned_draw(0, "eval", LANDMARKS)


def test_historical_draw_preserves_physics_but_reports_actual_tier(tmp_path):
    draw = planned_draw(4, "train", [0.], "legacy-v12")
    scene = scene_for_draw(draw, "train")
    assert scene["seed"] == 28_150_004 and scene["n_usv"] == 6
    assert len({t["deadline"] for t in scene["targets"]}) == 2
    assert scene["targets"][0]["difficulty"] != scene["design"]["difficulty"]
    fingerprint, _ = prepare_collection(tmp_path, dict(schema="usv-ch4-rollout-v1", states=5), None)
    marker = collect_state(dict(out=str(tmp_path), index=4, draw=draw, split="train",
                                checkpoint=None, checkpoint_sha256=None, baseline="Boids",
                                fingerprint=fingerprint, pi_count=2, random_pi_count=0,
                                random_lambda_vectors=0, lambda_grid=[0., 1.], horizon=.4))
    rows = [json.loads(line) for line in (tmp_path / marker["records"]).read_text().splitlines()]
    assert len(rows) == 4
    for row in rows:
        assert row["difficulty"] == scene["targets"][0]["difficulty"]
        assert row["deadline_protocol"] == LEGACY
    diagnostics = configuration_diagnostics(rows)
    assert not diagnostics["lambda_executed"]
    assert diagnostics["all_candidates"]["vary_lambda_fixed_pi"]["median_max_abs_contrast"] == 0
    assert diagnostics["all_candidates"]["interaction"]["median_max_abs_contrast"] == 0


def test_matched_contrasts_distinguish_interactions_penalties_and_missing_cells():
    rows = [dict(run_fingerprint="fixture", state_hash_before="one", horizon_H_s=2.,
                 baseline="ARBoids", pi=list(pi), lambdas=[weight] * 3, J=cost,
                 feasible=True, penalty=0)
            for pi, costs in (((0, 1, 2), [1., 3.]), ((1, 0, 2), [5., 7.]))
            for weight, cost in enumerate(costs)]
    base = configuration_diagnostics(rows)["all_candidates"]
    assert base["vary_lambda_fixed_pi"]["median_max_abs_contrast"] == 2
    assert base["vary_pi_fixed_lambda"]["median_max_abs_contrast"] == 4
    assert base["interaction"]["median_max_abs_contrast"] == 0
    rows[-1].update(J=1007., feasible=False, penalty=1000.)
    stats = configuration_diagnostics(rows)
    assert stats["all_candidates"]["interaction"]["median_max_abs_contrast"] == 1000
    assert stats["feasible_without_terminal_penalty"]["interaction"]["eligible_states"] == 0
    for key in ("state_hash_before", "run_fingerprint", "horizon_H_s"):
        separated = rows[:-1] + [dict(rows[-1], **{key: 99})]
        assert configuration_diagnostics(separated)["all_candidates"]["interaction"]["eligible_states"] == 0
