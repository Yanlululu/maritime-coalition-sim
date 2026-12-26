"""Run from the project root with python -m unittest discover -s evidence."""
import unittest

if __package__:
    from . import diagnose_development as audit
else:
    import diagnose_development as audit


class CommonStepTest(unittest.TestCase):
    def test_packaged_counts_and_denominators(self):
        report = audit.diagnose()
        self.assertEqual(report["world_step"], 700000)
        raw = report["validation"]["total"]
        self.assertEqual((raw["safe_success"], raw["scenes"], raw["scene_seeds"]), (156, 100, 25))
        averaged = report["averaged_validation"]
        self.assertEqual(averaged["total"]["safe_success"], 151)
        high = averaged["by_target_difficulty"]["high"]
        self.assertEqual((high["safe_success"], high["episodes"], high["scene_seeds"]), (5, 96, 8))
        multi = report["multi_validation"]
        self.assertEqual(multi["policy"], "actor_mean5")
        self.assertEqual(multi["total"], dict(episodes=96, scenes=8, scene_seeds=8, safe_success=0,
                                              timeout=50, target_collision=38,
                                              intra_collision=5, inter_collision=3))
        self.assertEqual(multi["timeout_by_deadline_position"],
                         dict(first=44, intermediate=5, last=1))
        for method in audit.SCHEDULERS:
            self.assertEqual(multi["by_method"][method]["episodes"], 24)

    def test_incomplete_or_mislabeled_grid_rejected(self):
        rows = audit.select_rows(700000)
        scenes = audit.development_scenes()
        with self.assertRaisesRegex(ValueError, "Missing"):
            audit.check_grid(rows[:-1], scenes)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            audit.check_grid(rows[:-1] + [rows[0]], scenes)
        with self.assertRaisesRegex(ValueError, "metadata"):
            audit.check_grid([dict(rows[0], split="eval")] + rows[1:], scenes)

    def test_mismatched_termination_time_rejected(self):
        row = next(r for r in audit.select_rows(700000)
                   if r["kind"] == "multi" and r["terminal_reason"] == "timeout")
        with self.assertRaisesRegex(ValueError, "deadline"):
            audit.timeout_positions([dict(row, elapsed_s="1.0")], audit.development_scenes())


if __name__ == "__main__":
    unittest.main()
