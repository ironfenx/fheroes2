"""Offline tests for MAESTRO sampling, regret buffers, and branch updates."""
import copy
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces

from train_maestro import (apply_episode_update, choose_opponent, collect_replay_batch,
                           main, play_battle, ppo_update_batch, reset_value_head, update_buffer)
from train_ppo import BattleBatchMaskablePPO


def same_state(left, right):
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same_state(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)):
        return type(left) is type(right) and len(left) == len(right) and all(
            same_state(a, b) for a, b in zip(left, right))
    return left == right


class TinyEnv(gym.Env):
    observation_space = spaces.Box(-1, 1, (4,), dtype=np.float32)
    action_space = spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(4, dtype=np.float32), {}

    def step(self, action):
        return np.zeros(4, dtype=np.float32), 0.0, True, False, {}

    def action_masks(self):
        return np.ones(2, dtype=bool)


def trajectory_for(model):
    trajectory = []
    for index in range(4):
        observation = np.full(4, index / 10, dtype=np.float32)
        mask = np.ones(2, dtype=bool)
        with torch.no_grad():
            action, value, log_prob = model.policy(
                torch.as_tensor(observation[None, :]), action_masks=mask[None, :])
        trajectory.append(dict(observation=observation,
                               action=int(action.reshape(-1)[0]),
                               value=float(value.reshape(-1)[0]),
                               log_prob=log_prob.reshape(-1)[0].cpu(), mask=mask))
    return trajectory


class MaestroBufferTests(unittest.TestCase):
    def setUp(self):
        self.buffers = {"a": {}, "b": {}}
        self.scene = dict(seed=1, attacker=[dict(monster=4, count=8)],
                          defender=[dict(monster=6, count=8)])

    def test_same_scene_is_scored_independently_per_opponent(self):
        action_a, entry_a = update_buffer(self.buffers, "a", self.scene, 1.0,
                                          [0.25, 0.5], 0, 2, 8)
        action_b, entry_b = update_buffer(self.buffers, "b", self.scene, -1.0,
                                          [0.25, 0.5], 0, 2, 8)
        self.assertEqual(action_a, "inserted")
        self.assertEqual(action_b, "inserted")
        self.assertEqual(entry_a["Rmax"], 1.0)
        self.assertEqual(entry_a["regret"], 0.625)
        self.assertEqual(entry_b["Rmax"], -1.0)
        self.assertEqual(entry_b["regret"], -1.375)
        self.assertIsNot(entry_a, entry_b)

    def test_eq1_prefers_highest_regret_with_uniform_exploration(self):
        update_buffer(self.buffers, "a", self.scene, 1.0, [0.0], 0, 1, 8)
        other_scene = dict(seed=2, attacker=[dict(monster=4, count=9)],
                           defender=[dict(monster=6, count=9)])
        update_buffer(self.buffers, "b", other_scene, -1.0, [0.0], 0, 2, 8)
        rng = random.Random(7)
        draws = [choose_opponent(self.buffers, ["a", "b"], 0.2, rng) for _ in range(20000)]
        high_regret_share = draws.count("a") / len(draws)
        self.assertAlmostEqual(high_regret_share, 0.9, delta=0.015)

    def test_maxmc_refresh_and_capacity_evict_lowest_regret(self):
        self.buffers["a"] = {}
        first = dict(seed=1, attacker=[dict(monster=4, count=8)],
                     defender=[dict(monster=6, count=8)])
        second = dict(seed=2, attacker=[dict(monster=4, count=9)],
                      defender=[dict(monster=6, count=9)])
        third = dict(seed=3, attacker=[dict(monster=4, count=10)],
                     defender=[dict(monster=6, count=10)])
        update_buffer(self.buffers, "a", first, -1.0, [0.0], 0, 1, 2)
        update_buffer(self.buffers, "a", second, 1.0, [0.0], 0, 2, 2)
        action, entry = update_buffer(self.buffers, "a", third, 0.0, [0.0], 1, 3, 2)
        self.assertEqual(action, "evicted")
        self.assertNotIn(self.scene_key(first), self.buffers["a"])
        self.assertIn(entry["scene_key"], self.buffers["a"])
        self.assertEqual(entry["regret"], 0.0)

        action, refreshed = update_buffer(self.buffers, "a", second, -1.0, [0.5], 2, 4, 2)
        self.assertEqual(action, "updated")
        self.assertEqual(refreshed["Rmax"], 1.0)
        self.assertEqual(refreshed["regret"], 0.5)
        self.assertEqual(refreshed["valid_games"], 2)
        self.assertEqual(refreshed["first_scored_step"], 2)

    def scene_key(self, scene):
        from train_maestro import scene_key

        return scene_key(scene)


class MaestroUpdateTests(unittest.TestCase):
    def setUp(self):
        self.model = BattleBatchMaskablePPO(
            "MlpPolicy", TinyEnv(), n_steps=2, batch_size=2, n_epochs=1,
            policy_kwargs={"net_arch": {"pi": [8], "vf": [8]}},
            learning_rate=1e-2, seed=7, device="cpu", verbose=0)
        self.trajectory = trajectory_for(self.model)

    def test_probe_preserves_parameters_and_optimizer_state(self):
        self.assertTrue(apply_episode_update(self.model, "replay", self.trajectory, 1.0))
        self.trajectory = trajectory_for(self.model)
        parameters = [parameter.detach().clone() for parameter in self.model.policy.parameters()]
        optimizer = copy.deepcopy(self.model.policy.optimizer.state_dict())
        self.assertTrue(optimizer["state"])
        self.assertFalse(apply_episode_update(self.model, "probe", self.trajectory, 1.0))
        self.assertTrue(all(torch.equal(before, after) for before, after in
                            zip(parameters, self.model.policy.parameters())))
        self.assertTrue(same_state(optimizer, self.model.policy.optimizer.state_dict()))

    def test_replay_runs_one_update_and_changes_parameters(self):
        parameters = [parameter.detach().clone() for parameter in self.model.policy.parameters()]
        updates = self.model._n_updates
        self.assertTrue(apply_episode_update(self.model, "replay", self.trajectory, 1.0))
        self.assertGreater(self.model._n_updates, updates)
        self.assertTrue(any(not torch.equal(before, after) for before, after in
                            zip(parameters, self.model.policy.parameters())))

    def test_single_decision_replay_updates(self):
        parameters = [parameter.detach().clone() for parameter in self.model.policy.parameters()]
        self.assertTrue(apply_episode_update(self.model, "replay", self.trajectory[:1], 1.0))
        self.assertTrue(any(not torch.equal(before, after) for before, after in
                            zip(parameters, self.model.policy.parameters())))

    def test_reset_value_head_preserves_actor_logits(self):
        observations = torch.as_tensor(np.full((1, 4), 0.25, dtype=np.float32))
        masks = np.ones((1, 2), dtype=bool)
        with torch.no_grad():
            original_logits = self.model.policy.get_distribution(
                observations, action_masks=masks).distribution.logits.clone()
            original_value = self.model.policy.predict_values(observations)
        self.assertGreater(float(original_value.abs().max()), 1e-8)

        reset_value_head(self.model)

        with torch.no_grad():
            reset_logits = self.model.policy.get_distribution(
                observations, action_masks=masks).distribution.logits
            reset_value = self.model.policy.predict_values(observations)
        self.assertTrue(torch.equal(original_logits, reset_logits))
        self.assertLess(float(reset_value.abs().max()), 1e-8)

    def test_replay_batch_waits_for_threshold_and_keeps_episode_starts(self):
        pending = []
        parameters = [parameter.detach().clone() for parameter in self.model.policy.parameters()]
        first = dict(trajectory=self.trajectory[:2], terminal_utility=1.0)
        second = dict(trajectory=self.trajectory[2:], terminal_utility=-1.0)

        batch = collect_replay_batch(pending, first["trajectory"], first["terminal_utility"],
                                    batch_size=2)
        self.assertFalse(batch)
        self.assertTrue(all(torch.equal(before, after) for before, after in
                            zip(parameters, self.model.policy.parameters())))

        batch = collect_replay_batch(pending, second["trajectory"], second["terminal_utility"],
                                     batch_size=2)
        self.assertEqual(len(batch), 2)
        captured_starts = []
        original_train = self.model.train

        def capture_episode_starts():
            captured_starts.extend(self.model.rollout_buffer.episode_starts[:, 0].tolist())
            original_train()

        with patch.object(self.model, "train", side_effect=capture_episode_starts):
            self.assertTrue(ppo_update_batch(self.model, batch))

        self.assertEqual(captured_starts, [True, False, True, False])
        self.assertTrue(any(not torch.equal(before, after) for before, after in
                            zip(parameters, self.model.policy.parameters())))


class MaestroBridgeTests(unittest.TestCase):
    def test_rule_ai_has_own_probe_buffer_and_single_side_engine(self):
        model = MagicMock()
        model.observation_space.shape = (9768,)
        model.action_space.n = 256
        with tempfile.TemporaryDirectory() as directory, patch("train_maestro.load_model",
                return_value=model), patch("train_maestro.configure_profile"), patch(
                "train_maestro.SceneGenerator.next", side_effect=[{"seed": 1}, {"seed": 2}]), patch(
                "train_maestro.sample_student_action", return_value=(0, {"value": 0.0})), patch(
                "train_curriculum.engine") as engine:
            arenas = [MagicMock(), MagicMock()]
            for arena in arenas:
                arena.__enter__.return_value = arena
                arena.self_play = False
                arena.reset.return_value = ({"valid_actions": [1]}, {})
                arena.step.return_value = ({"battle_over": True, "winner_side": "defender"},
                                           0, True, False, {})
            engine.side_effect = arenas
            main(["--resume", __file__, "--opponents", __file__, "--include-rule-ai",
                  "--side", "defender", "--run-dir", directory, "--episodes", "2"])
            scene_file = Path(directory) / "current_scene.json"
            self.assertEqual(engine.call_args_list, [
                call(scene_file, agent_side="both", reward_version="melee_v2"),
                call(scene_file, agent_side="defender", reward_version="melee_v2")])
            self.assertFalse(arenas[1].self_play)
            arenas[1].set_inference_fn.assert_not_called()
            summary = json.loads((Path(directory) / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["include_rule_ai"])
            self.assertEqual(summary["buffer_entries"], {f"opp1:{Path(__file__).stem}": 1,
                                                        "rule_ai": 1})

    def test_both_side_bridge_is_configured_before_reset(self):
        class Arena:
            agent_side = "defender"
            self_play = False
            strict_opponent = False

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def set_inference_fn(self, callback):
                self.inference = callback

            def reset(self):
                assert self.agent_side == "attacker"
                assert self.self_play is True
                assert self.strict_opponent is True
                assert callable(self.inference)
                return {"battle_over": True}, {}

        arena = Arena()
        with patch("train_curriculum.engine", return_value=arena):
            result = play_battle("unused.json", {}, None, object(), "attacker")
        self.assertIsNone(result["terminal_utility"])
        self.assertEqual(result["error"], "no_student_decisions")


if __name__ == "__main__":
    unittest.main()
