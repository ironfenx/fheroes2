"""Protocol and terminal-utility regressions for duel cross-play."""
import unittest

from duel_runner import outcome_utilities
from fheroes2_env import Fheroes2Env
from vt2_observation import VT2ProtocolError


class StrictOpponentTests(unittest.TestCase):
    def setUp(self):
        self.env = Fheroes2Env(port=0, strict_opponent=True)

    def tearDown(self):
        self.env.close()

    def test_missing_current_unit_is_protocol_error(self):
        with self.assertRaises(VT2ProtocolError):
            self.env._get_current_side({"units": [], "current_unit_uid": 42})
        self.assertEqual(self.env._get_current_side({"units": [], "battle_over": True}), "attacker")

    def test_missing_inference_callback_is_protocol_error(self):
        state = {"units": [{"uid": 42, "side": "defender"}], "current_unit_uid": 42}
        sent = []
        self.env._send_and_recv = lambda action: sent.append(action)
        with self.assertRaises(VT2ProtocolError):
            self.env._handle_opponent_turns(state)
        self.assertEqual(sent, [])

    def test_inference_exception_is_protocol_error(self):
        state = {"units": [{"uid": 42, "side": "defender"}], "current_unit_uid": 42}

        def fail(_state):
            raise RuntimeError("inference failed")

        self.env.set_inference_fn(fail)
        sent = []
        self.env._send_and_recv = lambda action: sent.append(action)
        with self.assertRaises(VT2ProtocolError):
            self.env._handle_opponent_turns(state)
        self.assertEqual(sent, [])

    def test_inference_action_requires_type(self):
        state = {"units": [{"uid": 42, "side": "defender"}], "current_unit_uid": 42}
        for action in ({}, {"target_uid": 7}, []):
            with self.subTest(action=action):
                self.env.set_inference_fn(lambda _state, result=action: result)
                with self.assertRaises(VT2ProtocolError):
                    self.env._handle_opponent_turns(state)

    def test_default_mode_keeps_attacker_fallback_and_skip(self):
        env = Fheroes2Env(port=0)
        try:
            self.assertEqual(env._get_current_side({"units": [], "current_unit_uid": 42}), "attacker")
            sent = []
            env._send_and_recv = lambda action: sent.append(action) or {"battle_over": True}
            self.assertEqual(env._handle_opponent_turns({"units": [], "current_unit_uid": 42}),
                             {"battle_over": True})
            self.assertEqual(sent, [{"type": "SKIP"}])

            def fail(_state):
                raise RuntimeError("legacy fallback")

            env.set_inference_fn(fail)
            self.assertEqual(env._handle_opponent_turns({"units": [{"uid": 7, "side": "defender"}],
                                                         "current_unit_uid": 7}), {"battle_over": True})
            self.assertEqual(sent[-1], {"type": "SKIP"})
        finally:
            env.close()


class OutcomeUtilityTests(unittest.TestCase):
    def test_wins_losses_draw_and_truncation(self):
        self.assertEqual(outcome_utilities("attacker", "army_defeated"), (1, -1))
        self.assertEqual(outcome_utilities("defender", "army_defeated"), (-1, 1))
        self.assertEqual(outcome_utilities("draw", "army_defeated"), (0, 0))
        self.assertEqual(outcome_utilities(None, "truncated"), (None, None))
        self.assertEqual(outcome_utilities(None, "protocol_error"), (None, None))


if __name__ == "__main__":
    unittest.main()
