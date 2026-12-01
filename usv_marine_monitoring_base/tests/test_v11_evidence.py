"""Adversarial fixtures for evidence gates, not research sample generation."""
from collections import Counter
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from data.quality import cost_information, efficacy_information
from data.foundation_gates import anti_degeneracy_gates, learning_improvement
from data.collecting import collect_jobs, finish_sample
from data.records import atomic_json
from scripts.collect_ch5_efficacy_data import balanced_collection_case
from scripts.collect_ch5_efficacy_data import collect_state as collect_efficacy


def test_balanced_sampling_is_chosen_before_labels_exist():
    cases = [balanced_collection_case(i) for i in range(2400)]
    assert Counter(c["final_count"] for c in cases) == {3: 600, 4: 600, 5: 600, 6: 600}
    assert sum(c["planned_reinforcement"] for c in cases) / len(cases) == .375
    assert set(c["difficulty"] for c in cases) == {"low", "medium", "high"}
    assert all(3 <= c["base_count"] <= c["final_count"] <= 6 for c in cases)


def _cost_rows():
    return [{"run_fingerprint": "unit-test-only", "state_hash_before": str(m), "m": m,
             "pi": list(range(m)), "lambdas": [float(i)] * m, "horizon_H_s": 1.,
             "J": 1. + i, "feasible": True, "components": {"safety": .02 * i}}
            for m in range(3, 7) for i in range(2)]


def test_ch4_zero_information_and_duplicate_futures_fail():
    rows = _cost_rows()
    assert cost_information(rows, minimum_count=8)["status"] == "PASS"
    constant = copy.deepcopy(rows)
    for row in constant:
        row["J"] = 1.
    assert not cost_information(constant, 8)["checks"]["within_state_configuration_variance"]
    assert not cost_information(rows + [rows[0]], 8)["checks"]["no_duplicate_configurations"]
    assert not cost_information([], 0)["checks"]["feasible_and_risky_examples"]


def _efficacy_rows():
    return [{"run_fingerprint": "unit-test-only", "state_hash_before": str(i), "members_after": 3+i % 4,
             "safe_target_confirmation": i % 5 != 0, "added_member_ids": [5] if i % 3 == 0 else [],
             "snapshot_time_s": 1., "physics_steps": 4, "difficulty": ("low", "medium", "high")[i % 3],
             "hold_fraction": .25 if i % 2 else 0., "future_horizon_s": 1., "future_reason": "timeout" if i % 5 == 0 else "safe_success",
             "stopped_on": "terminal"} for i in range(120)]


def test_ch5_counts_real_midtask_events_not_initial_large_coalitions():
    rows = _efficacy_rows()
    assert efficacy_information(rows, minimum_count=120)["status"] == "PASS"
    initial = copy.deepcopy(rows)
    for row in initial:
        row["snapshot_time_s"] = 0.
    assert not efficacy_information(initial, 120)["checks"]["midtask_reinforcement_fraction"]
    positive = copy.deepcopy(rows)
    for row in positive:
        row["safe_target_confirmation"] = True
    assert not efficacy_information(positive, 120)["checks"]["failure_or_censoring_fraction"]


def test_flat_validation_cannot_pass_learning_rise():
    points = [{"event": "validation", "step": k*1000, "final_curriculum": k >= 1,
               "safe_completion_rate": .95, "success_mean_completion_s": 20.} for k in range(8)]
    run = {"seed": 41, "baseline": "ARBoids", "validation": points}
    assert not learning_improvement([run])[0]["passed"]
    for point in points[:3]:
        point["safe_completion_rate"] = .6
    assert learning_improvement([run])[0]["passed"]


def test_missing_experiments_cannot_pass_any_anti_degeneracy_gate():
    mechanics = {name: {"status": "MISSING"} for name in ("single_complete_grid", "multi_complete_grid", "zero_constraint_violations")}
    gates = anti_degeneracy_gates([], [], [], mechanics, [], [])
    assert all(item["status"] == "FAIL" for item in gates.values())


def test_shard_merge_retains_completed_samples_from_other_shards(tmp_path):
    atomic_json(tmp_path / "manifest.json", {"fingerprint": "test"})
    finish_sample(tmp_path, "state-000000", "test", [{"fixture": 0}])
    finish_sample(tmp_path, "state-000001", "test", [{"fixture": 1}])
    result = collect_jobs(lambda job: None, [], workers=2, out=tmp_path)
    assert result["labels"] == 2
    assert [json.loads(line)["fixture"] for line in (tmp_path / "dataset.jsonl").read_text().splitlines()] == [0, 1]


def test_midtask_collection_retains_real_pre_and_post_dispatch_physics(tmp_path):
    job = {"out": str(tmp_path), "index": 5, "seed": 60115, "fingerprint": "unit-physical-future",
           "checkpoint": None, "checkpoint_sha256": None, "baseline": "Boids", "balanced": True,
           "horizon": .25, "max_warmup": .2, "hold_phases": [0.], "warmup_times": [.2], "split": "train"}
    result = collect_efficacy(job)
    row = json.loads((tmp_path / result["records"]).read_text().strip())
    assert row["midtask_reinforcement"]
    assert row["members_before"] == 3 and row["members_after"] == 4
    assert row["label_status"] == "label_horizon_censored"
    assert row["right_censored"] and not row["observed_task_failure"]
    with np.load(tmp_path / row["warmup_trajectory"], allow_pickle=False) as pre:
        with np.load(tmp_path / row["trajectory"], allow_pickle=False) as post:
            assert pre["time"][-1] == post["time"][0] > 0
            np.testing.assert_array_equal(pre["state"][-1], post["state"][0])
            assert sum(pre["assignments"][-1] >= 0) == 3
            assert sum(post["assignments"][0] >= 0) == 4
            assert post["time"][-1] > post["time"][0]


def test_full_pipeline_does_not_generate_missing_eval_library(tmp_path):
    from scripts.full_foundation import inspect_frozen_libraries
    with pytest.raises(FileNotFoundError, match="register it before"):
        inspect_frozen_libraries(tmp_path / "dev", tmp_path / "eval")
    assert not (tmp_path / "eval").exists()


def test_skip_training_cannot_promote_a_pilot_by_directory_name(tmp_path):
    from scripts.full_foundation import main_checkpoints
    folder = tmp_path / "fusion_seed_41"
    folder.mkdir()
    atomic_json(folder / "summary.json", {"empirical_plateau": {"met": True},
                "stable_selection": {"checkpoint": "stable_best.pt"}, "selected_checkpoint": "stable_best.pt"})
    atomic_json(folder / "provenance.json", {"foundation_version": "v1.1-foundation", "run_role": "pilot"})
    with pytest.raises(ValueError, match="pilots are not main training"):
        main_checkpoints(tmp_path, [41])


def test_calibration_collector_rejects_eval_manifest_before_physics(tmp_path, monkeypatch):
    from scripts.collect_ch5_efficacy_data import main
    directory = tmp_path / "forbidden_eval_fixture"
    atomic_json(directory / "manifest.json", {"split": "eval"})
    monkeypatch.setattr("sys.argv", ["collector", "--out", str(tmp_path / "output"), "--baseline", "Boids",
                                    "--split", "dev", "--scenario-dataset", str(directory)])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == 2
    assert not (tmp_path / "output").exists()


def test_real_deadline_failure_is_not_right_censoring(tmp_path):
    from env.scenarios import generate_scene
    scene = generate_scene(6, 1, 60116, split="train", difficulty="low")
    scene["targets"][0]["deadline"] = .25  # isolated physical boundary diagnostic
    job = {"out": str(tmp_path), "index": 0, "seed": scene["seed"], "fingerprint": "unit-deadline",
           "checkpoint": None, "checkpoint_sha256": None, "baseline": "Boids", "balanced": True,
           "source_scene": scene, "horizon": 1., "max_warmup": 0., "hold_phases": [0.],
           "warmup_times": [0.], "split": "train"}
    result = collect_efficacy(job)
    row = json.loads((tmp_path / result["records"]).read_text().strip())
    assert row["future_elapsed_s"] == pytest.approx(.25)
    assert row["future_reason"] == "timeout" and row["label_status"] == "deadline_failure"
    assert row["observed_task_failure"] and not row["right_censored"]
    assert row["remaining_confirmation_time_s"] is None


def test_full_library_validation_permits_paired_cross_size_seeds(tmp_path, monkeypatch):
    from scripts.full_foundation import GROUPS, inspect_frozen_libraries
    by_split = {}
    for split, offset in (("dev", 10_000), ("eval", 20_000)):
        rows, groups = [], []
        for group_index, group in enumerate(sorted(GROUPS)):
            n, m = map(int, group.split("_"))
            entries = []
            for index in range(100):
                seed = offset + (0 if m == 1 else 100 if m == 3 else 200) + index
                identifier = f"{split}-{group}-{index}"
                entry = {"seed": seed, "id": identifier, "path": f"{group}/{index}.json",
                         "sha256": f"{offset + 1000*group_index + index:064x}"}
                scene = {"seed": seed, "id": identifier, "n_usv": n, "n_targets": m,
                         "split": split, "design": {"generator_version": 2}}
                entries.append(entry)
                rows.append((entry, scene))
            groups.append({"group": group, "scenes": entries})
        atomic_json(tmp_path / split / "manifest.json", {"split": split, "generator_sha256": "1"*64, "groups": groups})
        by_split[split] = rows
    # These are identity-only unit fixtures; no fabricated experiments/scenes
    # are emitted. Actual byte verification is covered by benchmark tests.
    monkeypatch.setattr("env.scenarios.benchmark_scenes", lambda directory: iter(by_split[Path(directory).name]))
    evidence = inspect_frozen_libraries(tmp_path / "dev", tmp_path / "eval")
    assert len(evidence["dev"]["seeds"]) == 300
    assert len(evidence["dev"]["group_seed_identities"]) == 600
    by_split["dev"][-1] = by_split["dev"][-2]
    with pytest.raises(ValueError, match="unique scene IDs"):
        inspect_frozen_libraries(tmp_path / "dev", tmp_path / "eval")


def test_report_enforces_v11_performance_thresholds_not_v10():
    from scripts.build_foundation_report import performance_gates
    rows = [{"mode": "single", "method": "ARBoids", "group": f"{m}_1", "seed": 41,
             "safe_completion_rate": success, "collision_rate": collision}
            for m, success, collision in ((3, .8, .03), (4, .85, .03), (5, .88, .05), (6, .88, .05))]
    completeness = {name: {"status": "PASS"} for name in ("single_complete_grid", "multi_complete_grid")}
    assert performance_gates(rows, completeness)["single_ARBoids_per_seed_performance"]["status"] == "PASS"
    rows[0]["safe_completion_rate"] = .799
    assert performance_gates(rows, completeness)["single_ARBoids_per_seed_performance"]["status"] == "FAIL"


def test_report_parameter_table_has_current_safety_and_effective_target_scale(tmp_path):
    from env.scenarios import generate_scene
    from scripts.build_foundation_report import parameter_rows
    scene = generate_scene(3, 1, 60117, split="train", difficulty="low")
    scene["config"]["L_agi"] = 1.2
    scene["targets"][0]["agility"] = 1.1
    scene["targets"][0]["max_speed"] = 2.
    atomic_json(tmp_path / "fixture" / "scene.json", scene)
    rows = {r["parameter"]: r["value"] for r in parameter_rows(tmp_path)}
    assert rows["safety_prediction_horizon_max"] > rows["safety_prediction_horizon_min"] > 0
    assert "close dynamics screening (s)" not in rows
    assert rows["effective frozen target max_speed"] == pytest.approx([2.64, 2.64])
