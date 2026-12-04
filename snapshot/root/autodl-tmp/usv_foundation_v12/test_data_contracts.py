"""Small real-physics checks for frozen inputs, dataset labels and resumption.

Temporary diagnostic episodes below are not benchmark results or training data.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from control.controller import FusionController
from data.records import (canonical_json, decode_snapshot, encode_snapshot,
                          snapshot_hash, validate_cost_record, validate_efficacy_record)
from env.scenarios import benchmark_scenes, freeze_benchmarks, generate_scene
from env.world import World
from evaluate_foundation import _run_episode, summarize
from scripts.collect_ch4_rollout_data import collect_state as collect_cost
from scripts.collect_ch5_efficacy_data import collect_state as collect_efficacy


ROOT = Path(__file__).resolve().parent


class DataContracts(unittest.TestCase):
    def temporary(self):
        return tempfile.TemporaryDirectory(prefix=".contract-", dir=ROOT / "data")

    def test_frozen_600_scenes_and_disjoint_seeds(self):
        entries = list(benchmark_scenes(ROOT / "data/benchmarks"))
        self.assertEqual(len(entries), 600)
        self.assertEqual(len({scene["seed"] for _, scene in entries}), 600)
        groups = {}
        for _, scene in entries:
            key = (scene["n_usv"], scene["n_targets"])
            groups.setdefault(key, []).append(scene)
            with self.assertRaises(ValueError):
                generate_scene(*key, scene["seed"], split="train")
        self.assertEqual(set(groups), {(3, 1), (4, 1), (5, 1), (6, 1), (6, 3), (9, 4)})
        for scenes in groups.values():
            self.assertEqual(Counter(s["design"]["difficulty"] for s in scenes), {"low": 34, "medium": 33, "high": 33})
            self.assertEqual({s["design"]["heading_family"] for s in scenes}, {"random", "inbound", "outbound", "crossing"})

    def test_freezer_refuses_overwrite_before_partial_writes(self):
        with self.temporary() as temporary:
            root = Path(temporary)
            original = root / "3_1/000.json"
            original.parent.mkdir(parents=True)
            original.write_text('{"modified":true}\n', encoding="utf-8")
            with self.assertRaises(FileExistsError):
                freeze_benchmarks(root)
            self.assertEqual(list(root.rglob("*.json")), [original])
            self.assertEqual(json.loads(original.read_text()), {"modified": True})

    def test_exact_snapshot_roundtrip_preserves_physical_future(self):
        world = World(generate_scene(3, 1, 812))
        controller = FusionController(baseline="Boids")
        original = world.save_state()
        reconstructed = decode_snapshot(json.loads(canonical_json(encode_snapshot(original))))
        self.assertEqual(snapshot_hash(original), snapshot_hash(reconstructed))
        world.step(controller.act(world))
        expected_state, expected_target = world.state.copy(), world.target_pos.copy()
        world.restore_state(reconstructed)
        world.step(controller.act(world))
        np.testing.assert_array_equal(world.state, expected_state)
        np.testing.assert_array_equal(world.target_pos, expected_target)

    def test_ch4_real_futures_share_snapshot(self):
        with self.temporary() as temporary:
            job = {"out": temporary, "index": 0, "seed": 40111, "fingerprint": "diagnostic-ch4",
                   "checkpoint": None, "checkpoint_sha256": None, "baseline": "Boids",
                   "horizon": 0.25, "pi_count": 2, "lambda_grid": [0.2, 0.8],
                   "random_lambda_vectors": 0, "warmup_times": [0.0]}
            result = collect_cost(job)
            rows = [json.loads(line) for line in (Path(temporary) / result["records"]).read_text().splitlines()]
            self.assertEqual(len(rows), 4)
            self.assertEqual(len({r["state_hash_before"] for r in rows}), 1)
            for row in rows:
                validate_cost_record(row)
                self.assertEqual(row["physics_steps"], 5)
                self.assertAlmostEqual(row["future_elapsed_s"], 0.25)
            self.assertEqual(collect_cost(job), result)
            invalid = dict(rows[0], J=float("nan"))
            with self.assertRaises(ValueError):
                validate_cost_record(invalid)

    def test_ch5_real_reinforcement_labels_and_censoring(self):
        with self.temporary() as temporary:
            job = {"out": temporary, "index": 0, "seed": 60111, "fingerprint": "diagnostic-ch5",
                   "checkpoint": None, "checkpoint_sha256": None, "baseline": "Boids",
                   "horizon": 0.25, "max_warmup": 0.0, "hold_phases": [0.0], "warmup_times": [0.0]}
            result = collect_efficacy(job)
            rows = [json.loads(line) for line in (Path(temporary) / result["records"]).read_text().splitlines()]
            self.assertEqual([r["members_after"] for r in rows], [3, 4, 5, 6])
            for row in rows:
                validate_efficacy_record(row)
                self.assertEqual(row["physics_steps"], 5)
                self.assertFalse(row["target_confirmed"])
                self.assertIsNone(row["remaining_confirmation_time_s"])
                self.assertTrue(row["censored"])

    def test_atomic_episode_resume_and_failed_time_is_not_makespan(self):
        with self.temporary() as temporary:
            scene = generate_scene(3, 1, 611)
            scene["config"]["horizon"] = 0.35  # bounded diagnostic, never changes a frozen scene
            job = {"out": temporary, "record_path": "episodes/diagnostic.json", "fingerprint": "diagnostic-eval",
                   "mode": "single", "method": "Boids", "controller_baseline": "Boids", "trained_seed": 0,
                   "device": "cpu", "checkpoint": None, "checkpoint_sha256": None,
                   "scene": scene, "scene_sha256": hashlib.sha256(canonical_json(scene)).hexdigest(),
                   "group": "3_1", "alns_iterations": 1}
            row = _run_episode(job)
            self.assertEqual(row["reason"], "timeout")
            self.assertIsNone(row["makespan_s"])
            self.assertAlmostEqual(row["elapsed_s"], 0.35)
            self.assertEqual(row["physics_steps"], 7)
            self.assertEqual(_run_episode(job), row)
            per_seed, aggregate = summarize([row])
            self.assertEqual(per_seed[0]["timeout"], 1)
            self.assertIsNone(aggregate[0]["pooled_success_time_mean_s"])
            with np.load(Path(temporary) / row["trajectory"], allow_pickle=False) as trace:
                self.assertEqual(len(trace["time"]), row["control_calls"] + 1)
                self.assertAlmostEqual(trace["time"][-1], 0.35)


if __name__ == "__main__":
    unittest.main()
