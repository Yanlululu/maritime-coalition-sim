"""Requested controller contracts, using the actual foundation World."""

import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from control.controller import FusionController
from control.features import observe
from control.matching import top_k_matchings, two_opt_neighbors
from control.rollout import RolloutCost
from control.sac import (BOIDS_END, EGO_DIM, MASK_START, MAX_NEIGHBORS,
                         NEIGHBOR_DIM, LowerPolicy, SharedSAC, TwinCritic, pack_observation)
from control.train import DEFAULTS, empirical_plateau, train
from env.scenarios import generate_scene
from env.world import World


class ControlContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def world(self, n=3, m=1):
        scene = generate_scene(n, m, 15001 + n + m, split="train", difficulty="low")
        if m > 1:
            scene["initial_assignments"] = [0, 0, 0] + [-1] * (n - 3)
        return World(scene, config={"horizon": 30.0})

    def test_full_network_width_and_joint_critic(self):
        actor, critic = LowerPolicy(), TwinCritic()
        self.assertEqual((actor.hidden1.in_features, actor.hidden1.out_features), (640, 512))
        self.assertEqual((actor.hidden2.in_features, actor.hidden2.out_features), (512, 512))
        self.assertEqual(actor.action_embedding.in_features, 4)
        self.assertEqual(critic.q1.joint_action.in_features, 3)
        self.assertEqual(critic.q1.hidden1.in_features, 768)
        self.assertIsNot(critic.q1.observation, critic.q2.observation)

    def test_variable_size_shapes_and_real_hull_motion(self):
        for n in (3, 4, 5, 6):
            with self.subTest(n=n):
                world = self.world(n)
                controller = FusionController(baseline="Boids")
                observation = observe(world)
                self.assertEqual(pack_observation(observation).shape, (n, 69))
                self.assertEqual(observation["neighbors"].shape, (n, 5, 7))
                self.assertTrue(np.all(observation["mask"].sum(axis=1) == n - 1))
                action = controller.act(world)
                self.assertEqual(action.shape, (n, 2))
                self.assertTrue(np.isfinite(action).all())
                self.assertLessEqual(float(np.abs(action).max()), 1.0)
                initial = world.state.copy()
                world.step(action)
                self.assertGreater(world.time, 0.0)
                self.assertGreater(world.physics_steps, 0)
                self.assertFalse(np.array_equal(initial, world.state))

    def test_learned_baselines_require_checkpoint(self):
        for name in ("ARBoids", "SAC", "ArrivalCost+Fusion"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                FusionController(baseline=name)

    def test_fixed_lambda_zero_one_and_mixture(self):
        world = self.world(4)
        actor = LowerPolicy()
        controller = FusionController(actor=actor, training=True)
        pi = world.coalition_configs[0]["pi"]
        for value in (0.0, 1.0, 0.3):
            with self.subTest(value=value):
                world.set_coalition_config(pi, [value] * 4)
                details = controller.action_details(world)
                np.testing.assert_allclose(details["theta"], value)
                np.testing.assert_allclose(details["action"],
                                           (1 - value) * details["boids"] + value * details["decision"], atol=1e-7)
        world.set_coalition_config(pi, None)
        first = controller.act(world)
        np.testing.assert_array_equal(first, controller.act(world))

    def test_idle_vessels_pass_through_same_actor(self):
        world = self.world(6, 2)
        controller = FusionController(actor=LowerPolicy(), baseline="SAC", training=True)
        details = controller.action_details(world)
        np.testing.assert_array_equal(details["action"], details["decision"])
        self.assertTrue(np.all(details["theta"] == 1.0))
        self.assertFalse(details["observation"]["mask"][3:].any())
        self.assertTrue(np.isfinite(details["action"][3:]).all())

    def test_independent_sac_fixes_behavior_target_actor_weights(self):
        learner = SharedSAC({**DEFAULTS, "device": "cpu", "policy_mode": "sac",
                             "initial_alpha": 0.1, "initial_log_std": -1.5})
        self.assertEqual(learner.target_entropy, -2.0)
        self.assertAlmostEqual(float(learner.log_alpha.detach().exp()), 0.1, places=6)
        torch.testing.assert_close(learner.actor.log_std.bias, torch.full((2,), -1.5))
        world = self.world(3)
        observation = pack_observation(observe(world))
        joint = learner.actor.behavior(observation, explore=True)
        joint[:, 2] = 1.0
        rewards = world.step(joint[:, :2])
        successor = pack_observation(observe(world))
        batch = (torch.from_numpy(observation), torch.from_numpy(joint),
                 torch.from_numpy(rewards[:, None]), torch.from_numpy(successor), torch.zeros(3, 1))
        applied = []
        hooks = [network.register_forward_pre_hook(lambda module, inputs: applied.append(inputs[1][:, 2].detach().clone()))
                 for network in (learner.critic, learner.target)]
        adapter_before = learner.actor.adapter.weight.detach().clone()
        measured = learner.update(batch)
        for hook in hooks:
            hook.remove()
        self.assertEqual(measured["policy_theta_mean"], 1.0)
        self.assertTrue(all(torch.all(value == 1.0) for value in applied))
        torch.testing.assert_close(learner.actor.adapter.weight, adapter_before, atol=0, rtol=0)

    def test_mean_pooling_permutation_and_padding(self):
        world = self.world(4)
        actor = LowerPolicy().eval()
        packed = torch.from_numpy(pack_observation(observe(world)))
        changed = packed.clone()
        neighbors = changed[:, BOIDS_END:MASK_START].view(4, MAX_NEIGHBORS, NEIGHBOR_DIM)
        neighbors[:, :3] = neighbors[:, :3].flip(1).clone()
        neighbors[:, 3:] = 10000.0
        with torch.inference_mode():
            first, _ = actor(packed, deterministic=True, with_logprob=False)
            second, _ = actor(changed, deterministic=True, with_logprob=False)
        torch.testing.assert_close(first, second, atol=1e-6, rtol=1e-6)

    def test_matching_preserves_previous_and_bijections(self):
        world = self.world(6)
        previous = world.coalition_configs[0]["pi"]
        candidates = top_k_matchings(world, k=7)
        self.assertEqual(len(candidates), 7)
        self.assertTrue(any(item["pi"] == previous for item in candidates))
        self.assertEqual(len(set(tuple(item["pi"]) for item in candidates)), 7)
        for candidate in candidates:
            self.assertEqual(sorted(candidate["pi"]), list(range(6)))
        self.assertEqual(len(list(two_opt_neighbors(previous))), 15)

    def test_config_change_cannot_move_physics(self):
        world = self.world(4)
        state, time = world.state.copy(), world.time
        world.set_coalition_config([3, 2, 1, 0], [0.2] * 4)
        np.testing.assert_array_equal(world.state, state)
        self.assertEqual(world.time, time)
        expected = world.reference_slots(0)[[3, 2, 1, 0]]
        np.testing.assert_array_equal(world.references(0), expected)

    def test_rollout_repeats_and_restores_exact_snapshot(self):
        world = self.world(3)
        controller = FusionController(baseline="Boids")
        snapshot = world.save_state()
        before = pickle.dumps(snapshot, protocol=5)
        pi = world.coalition_configs[0]["pi"]
        runner = RolloutCost(world, controller)
        first = runner.rollout_cost(snapshot, pi, [0.0] * 3, 0.55)
        self.assertAlmostEqual(first["elapsed"], 0.55)
        self.assertGreater(first["physics_steps"], 0)
        self.assertEqual(before, pickle.dumps(world.save_state(), protocol=5))
        second = runner.rollout_cost(snapshot, pi, [0.0] * 3, 0.55)
        self.assertEqual(first["cost"], second["cost"])
        np.testing.assert_array_equal(first["final_state"], second["final_state"])
        self.assertEqual(before, pickle.dumps(world.save_state(), protocol=5))
        with self.assertRaises(ValueError):
            runner.rollout_cost(snapshot, [0, 0, 0], [0.0] * 3, 0.55)
        self.assertEqual(before, pickle.dumps(world.save_state(), protocol=5))

    def test_real_sac_checkpoint_reload_and_resume(self):
        # Four real physics steps and two SAC updates, never a research result.
        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix=".control-check-", dir=project / "control") as directory:
            settings = {"steps": 4, "warmup": 0, "batch_size": 8, "capacity": 64,
                        "worlds": 1, "threads": 1, "validation_every": 0,
                        "checkpoint_every": 0, "log_every": 4, "horizon": 10.0}
            measured = train(settings, directory)
            self.assertEqual(measured["SAC_updates"], 2)
            checkpoint = Path(directory) / "lower.pt"
            loaded = FusionController(checkpoint=checkpoint)
            self.assertEqual(loaded.act(self.world()).shape, (3, 2))
            with self.assertRaises(ValueError):
                FusionController(checkpoint=checkpoint, baseline="SAC")
            resumed = train({**settings, "steps": 6}, directory, resume=checkpoint)
            self.assertEqual(resumed["SAC_updates"], 4)

    def test_parallel_physics_count_and_sac_update_frequency(self):
        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix=".control-parallel-", dir=project / "control") as directory:
            measured = train({"steps": 7, "warmup": 0, "batch_size": 4, "capacity": 64,
                              "worlds": 2, "workers": 2, "threads": 1, "validation_every": 0,
                              "checkpoint_every": 0, "log_every": 7, "horizon": 10.0,
                              "update_every": 2}, directory)
            self.assertEqual(measured["step"], 7)
            self.assertEqual(measured["SAC_updates"], 3)
            self.assertEqual(measured["vessel_transitions"], 24)
            self.assertEqual(measured["physical_workers"], 2)

    def test_plateau_requires_final_stage_and_return_time_stability(self):
        settings = {**DEFAULTS}
        history = [{"step": i, "safe_completion_rate": 0.9, "collisions": 0,
                    "episodes": 60, "mean_return": 10.0 + i * 0.01,
                    "success_mean_completion_s": 25.0 + i * 0.01,
                    "final_curriculum": True} for i in range(5)]
        self.assertTrue(empirical_plateau(history, settings)["met"])
        history[-1]["mean_return"] = 20.0
        self.assertFalse(empirical_plateau(history, settings)["met"])
        for row in history:
            row["final_curriculum"] = False
        self.assertEqual(empirical_plateau(history, settings)["status"], "insufficient_final_curriculum_points")


if __name__ == "__main__":
    unittest.main()
