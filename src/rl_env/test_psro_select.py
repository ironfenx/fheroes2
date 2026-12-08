"""Small matrix checks for global PSRO library screening."""
import unittest

import numpy as np

from psro_select import parse_args, regularized_score, select_candidate, solve_zero_sum


class GlobalPsroSelectionTests(unittest.TestCase):
    def test_negative_delta_clamp_can_be_disabled(self):
        argv = ["--old-pool", __file__, "--candidates", __file__,
                "--eval-side", "attacker", "--run-dir", "."]
        self.assertTrue(parse_args(argv).clamp_negative_delta)
        self.assertEqual(regularized_score(0.125, 0.25, -0.5), 0.125)
        args = parse_args(argv + ["--no-clamp-negative-delta"])
        self.assertEqual(regularized_score(0.125, 0.25, -0.5, args.clamp_negative_delta), -0.25)

    def test_pool_exploitability_selects_d_over_higher_training_score_c(self):
        # C is a strong response to the old 0.5A + 0.5B mixture. D closes the
        # exploit, making ABD's minimax payoff zero while ABC remains at 0.5.
        payoff = np.asarray([
            [0.5, 0.5, 0.5, 0.0],
            [0.5, 0.5, 0.5, 0.0],
            [0.5, 0.5, 0.5, 0.0],
            [0.0, 0.0, 0.5, 0.0],
        ])
        abc, abc_value = solve_zero_sum(payoff[:, :3])
        abd, abd_value = solve_zero_sum(payoff[:, [0, 1, 3]])
        self.assertEqual(float(np.max(abc)), 1.0)
        self.assertAlmostEqual(abc_value, 0.5, places=3)
        self.assertAlmostEqual(abd_value, 0.0, places=3)
        self.assertEqual(int(np.argmax(abd)), 2)
        self.assertEqual(select_candidate([abc_value, abd_value], 0), 1)

    def test_equation_15_regularizes_candidate_inclusion_probability(self):
        first = regularized_score(0.08, 0.05, 0.20)
        second = regularized_score(0.12, 0.60, 0.05)
        self.assertAlmostEqual(first, 0.27)
        self.assertAlmostEqual(second, 0.14)
        self.assertEqual(select_candidate([first, second], 0), 1)


if __name__ == "__main__":
    unittest.main()
