"""Stage-2 scene banks must keep development validation out of PPO rollouts."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from candidate_policy import migrate_independent_side_policy
from evaluate_stage2_checkpoints import score
from train_curriculum import BattleBatchMaskablePPO, RL_DIR
from train_stage2 import (SCENE_FAMILIES, perspective_scenes, reset_inactive_side_optimizer_state,
                          run_evaluation, scene_bank, select_training_scenes)


class Stage2SeedTests(unittest.TestCase):
    def test_validation_preserves_ppo_random_stream(self):
        def seeded_evaluation(*args, **kwargs):
            torch.manual_seed(4242)
            torch.rand(10)
        torch.manual_seed(197)
        before = torch.get_rng_state().clone()
        with patch("train_stage2.evaluate", side_effect=seeded_evaluation) as evaluate:
            run_evaluation(None, Path("unused"), "validation", scene_bank(1, 2))
        self.assertEqual(evaluate.call_count, 2)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_checkpoint_evaluation_routes_dummy_to_defender(self):
        bank = scene_bank(33_600_000, 40, "consolidation")
        with patch("evaluate_stage2_checkpoints.evaluate") as evaluate:
            score(None, "candidate", bank, Path("unused"))
        self.assertEqual([len(call.args[1]) for call in evaluate.call_args_list], [32, 40])
        self.assertFalse(any(scene["dummy"] for scene in evaluate.call_args_list[0].args[1]))

    def test_consolidation_dummy_is_defender_only(self):
        bank = scene_bank(33_600_000, 120, "consolidation")
        attacker = perspective_scenes(bank, "attacker")
        defender = perspective_scenes(bank, "defender")
        self.assertEqual((len(attacker), len(defender)), (96, 120))
        self.assertFalse(any(scene["dummy"] for scene in attacker))
        self.assertEqual(sum(scene["dummy"] for scene in defender), 24)
        for group in ("dummy/peasant", "dummy/swordsman", "equal/peasant", "equal/swordsman"):
            self.assertEqual({scene["attacker"][0]["count"] for scene in bank if scene["group"] == group},
                             {12, 20, 28, 40})

    def test_training_group_filter_is_opt_in_and_validated(self):
        bank = scene_bank(71, 40, "base")
        self.assertEqual(select_training_scenes(bank), bank)
        selected = select_training_scenes(bank, ("swordsmen_peasants",))
        self.assertEqual(len(selected), 20)
        self.assertTrue(all(scene["group"] == "swordsmen_peasants" for scene in selected))
        with self.assertRaisesRegex(ValueError, "Unknown training groups"):
            select_training_scenes(bank, ("not_a_group",))

    def test_peasant_defense_is_an_asymmetric_matchup(self):
        scenes = scene_bank(73, 4, "peasant_defense")
        self.assertEqual(len(scenes), 4)
        self.assertTrue(all(scene["group"] == "swordsmen_vs_peasants" for scene in scenes))
        self.assertTrue(all(scene["attacker"] == [{"monster": 6, "count": 20}] for scene in scenes))
        self.assertTrue(all(scene["defender"] == [{"monster": 1, "count": 80}] for scene in scenes))

    def test_side_update_discards_stale_momentum_for_inactive_branch(self):
        model = BattleBatchMaskablePPO.load(RL_DIR / "ppo_fheroes2_baseline_v002.zip", device="cpu")
        migrate_independent_side_policy(model)
        optimizer = model.policy.optimizer
        parameters = dict(model.policy.named_parameters())
        for name, parameter in parameters.items():
            optimizer.state[parameter] = {"exp_avg": torch.ones_like(parameter),
                                          "exp_avg_sq": torch.ones_like(parameter),
                                          "step": torch.tensor(1.)}
        inactive = {name: parameter.detach().clone() for name, parameter in parameters.items()
                    if any(name.startswith(f"mlp_extractor.{part}_attacker.")
                           for part in ("context", "scorer", "critic"))}
        reset_inactive_side_optimizer_state(model.policy, "defender")
        self.assertTrue(all(parameter not in optimizer.state for name, parameter in parameters.items()
                            if name in inactive))
        self.assertTrue(all(parameter in optimizer.state for name, parameter in parameters.items()
                            if any(name.startswith(f"mlp_extractor.{part}_defender.")
                                   for part in ("context", "scorer", "critic"))))
        self.assertIn(model.policy.value_net.weight, optimizer.state)
        for parameter in parameters.values():
            parameter.grad = torch.zeros_like(parameter)
        optimizer.step()
        self.assertTrue(all(torch.equal(before, parameters[name]) for name, before in inactive.items()))

    def test_default_banks_are_disjoint(self):
        for name, families in SCENE_FAMILIES.items():
            training = {scene["seed"] for update in range(8)
                        for scene in scene_bank(17_600_000 + update * 100_000, len(families) * 12, name)}
            validation = {scene["seed"] for scene in scene_bank(27_700_000, len(families) * 16, name)}
            evaluation = {scene["seed"] for scene in scene_bank(29_500_000, len(families) * 48, name)}
            self.assertFalse(training & validation or training & evaluation or validation & evaluation)

    def test_overlap_rejected_before_run_creation(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "must_not_exist"
            result = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("train_stage2.py")),
                 "--run-dir", str(directory), "--updates", "2", "--scene-set", "advanced",
                 "--battles-per-update", "10", "--validation-seed-start", "17700000"],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("Training and validation seeds overlap", result.stderr)
            self.assertFalse(directory.exists())


if __name__ == "__main__":
    unittest.main()
