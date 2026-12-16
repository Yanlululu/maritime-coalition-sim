"""A finished episode must never be backfilled as a new decision state."""
import json

import pytest

from env.scenarios import generate_scene
from scripts import collect_ch4_rollout_data as collector


def _job(tmp_path, warmup):
    return dict(out=str(tmp_path), index=0, seed=41000, split="dev", checkpoint=None,
                checkpoint_sha256=None, baseline="Boids", fingerprint="unit-acquisition-test",
                warmup_times=[warmup], pi_count=1, random_pi_count=0,
                lambda_grid=[0.0, 1.0], random_lambda_vectors=0, horizon=1.)


def test_real_early_deadline_is_retained_without_counterfactual_backfill(tmp_path, monkeypatch):
    scene = generate_scene(3, 1, 41000, split="dev")
    scene["targets"][0]["deadline"] = .1
    monkeypatch.setattr(collector, "generate_scene", lambda *args, **kwargs: scene)
    marker = collector.collect_state(_job(tmp_path, 1.0))
    assert marker["status"] == "unavailable_before_snapshot"
    assert marker["count"] == 0
    assert marker["details"]["terminal_reason"] == "timeout"
    assert marker["details"]["terminal_time_s"] == pytest.approx(.1)
    assert marker["details"]["physics_steps"] > 0
    assert (tmp_path / marker["details"]["terminal_snapshot"]).is_file()
    assert not (tmp_path / "snapshots/state-000000.json").exists()


def test_actual_early_state_keeps_all_configuration_futures(tmp_path):
    marker = collector.collect_state(_job(tmp_path, .2))
    assert marker["status"] == "collected"
    rows = [json.loads(line) for line in (tmp_path / marker["records"]).read_text().splitlines()]
    assert len(rows) == 2
    assert all(row["snapshot_time_s"] == pytest.approx(.2) for row in rows)
    assert len({row["state_hash_before"] for row in rows}) == 1
    assert all(row["state_hash_before"] == row["state_hash_after"] and row["physics_steps"] > 0 for row in rows)
