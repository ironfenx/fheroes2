"""Pure VT2 contract, bounds, distinguishability and perspective regressions."""
import copy
import unittest

import numpy as np

import vt2_observation as v


def fixture():
    units = [dict(uid=7, side="attacker", monster_id=1, count=10, hp_total=95, hp_per_unit=10,
                  head_cell=22, tail_cell=23, is_wide=True, strength=100, remaining_speed=5),
             dict(uid=91, side="defender", monster_id=2, count=4, hp_total=40, hp_per_unit=10,
                  head_cell=30, tail_cell=-1, strength=80, remaining_speed=3)]
    actions = [dict(type="SKIP"), dict(type="MOVE", target_cell=24), dict(type="ATTACK", target_uid=91, move_cell=29)]
    features = [dict(type="SKIP", valid=True, SKIP=True, MOVE=False, ATTACK=False, SPELLCAST=False, RETREAT=False, SURRENDER=False),
                dict(type="MOVE", valid=True, SKIP=False, MOVE=True, ATTACK=False, SPELLCAST=False, RETREAT=False, SURRENDER=False, target_cell=24, move_cell=24, move_distance=2),
                dict(type="ATTACK", valid=True, SKIP=False, MOVE=False, ATTACK=True, SPELLCAST=False, RETREAT=False, SURRENDER=False, target_uid=91, target_slot=1, target_cell=30, move_cell=29,
                     move_distance=7, expected_damage=20, expected_retaliation=5, expected_kills=2)]
    cells = [dict(index=i, occupant_uid=7 if i in (22, 23) else 91 if i == 30 else -1,
                  reachable=i == 24) for i in range(99)]
    return dict(schema_version="vt2", perspective_side="attacker", current_unit_uid=7, units=units,
                unit_slot_uids=[7, 91], unit_relations=[dict(uid=7, path_distance=0), dict(uid=91, path_distance=7)],
                board_cells=cells, valid_actions=actions, action_features=features, turn_order=[7, 91],
                heroes={}, capacity_error=None)


class EncodeTests(unittest.TestCase):
    def test_layout_and_defaults(self):
        state = dict(schema_version="vt2", unit_slot_uids=[])
        obs = v.encode_observation(state)
        self.assertEqual(obs.shape, (9768,))
        self.assertEqual(obs.dtype, np.float32)
        self.assertTrue(np.isfinite(obs).all())
        self.assertTrue(((obs >= -1) & (obs <= 1)).all())
        state = fixture()
        obs = v.encode_observation(state)
        self.assertAlmostEqual(obs[9], .5)
        self.assertEqual(obs[95], 0)
        self.assertTrue(np.array_equal(obs, v.encode_observation(dict(reversed(list(state.items()))))))
        self.assertTrue(np.array_equal(v.action_masks(state), obs[v.ACTION_OFFSET:].reshape(256, 16)[:, 0] > .5))
        self.assertTrue((obs[v.ACTION_OFFSET + 3 * 16:] == 0).all())

    def test_helpers(self):
        for x in (None, -10, float("nan"), float("inf"), -float("inf"), "bad", 1e300):
            self.assertTrue(0 <= v.scale_cell(x) <= 1)
            for cap in (None, 0, -1, 100, float("inf")):
                for fn in (v.scale_nonnegative, v.scale_signed, v.scale_log, v.scale_id):
                    self.assertTrue(-1 <= fn(x, cap) <= 1, (fn, x, cap))
            self.assertTrue(0 <= v.clip01(x) <= 1)
        self.assertEqual(v.scale_cell(-1), 0)
        self.assertEqual(v.scale_cell(98), 1)
        self.assertGreater(v.scale_cell(0), 0)
        self.assertAlmostEqual(v.scale_log(9, 99), .5)
        state = fixture()
        for u in state["units"]:
            u.update(count=1e30, hp_total=float("inf"), morale=-1000, luck=1000, strength=float("nan"))
        self.assertTrue(np.isfinite(v.encode_observation(state)).all())

    def test_capacity_and_alignment(self):
        for error in ("units", "actions", "spells", "schema", "slots", "relations", "alignment", "target"):
            state = fixture()
            if error == "units":
                state["units"] *= 21
            elif error == "actions":
                state["valid_actions"] = [dict(type="SKIP")] * 257
            elif error == "spells":
                state["heroes"] = {"attacker": {"spells": [128]}}
            elif error == "schema":
                state["schema_version"] = "vt1"
            elif error == "slots":
                state["unit_slot_uids"].reverse()
            elif error == "relations":
                state["unit_relations"].reverse()
            elif error == "alignment":
                state["action_features"].reverse()
            else:
                state["action_features"][2]["target_slot"] = 0
            with self.subTest(error=error), self.assertRaises(v.VT2ProtocolError):
                v.encode_observation(state)

    def test_uid_is_not_a_feature(self):
        state = fixture()
        changed = copy.deepcopy(state)
        mapping = {7: 1001, 91: 1007}
        changed["current_unit_uid"] = mapping[7]
        for key in ("unit_slot_uids", "turn_order"):
            changed[key] = [mapping[x] for x in changed[key]]
        for key in ("units", "unit_relations"):
            for u in changed[key]:
                u["uid"] = mapping[u["uid"]]
        for key in ("valid_actions", "action_features"):
            changed[key][2]["target_uid"] = mapping[91]
        for c in changed["board_cells"]:
            c["occupant_uid"] = mapping.get(c["occupant_uid"], -1)
        self.assertTrue(np.array_equal(v.encode_observation(state), v.encode_observation(changed)))

    def test_battle_facts_are_distinguishable(self):
        state = fixture()
        base = v.encode_observation(state)
        changes = [lambda s: s["units"][0].update(abilities=[dict(type=24)]),
                   lambda s: s["units"][0].update(abilities=[dict(type=29)]),
                   lambda s: s["units"][0].update(modes={"BLESS": True}),
                   lambda s: s["units"][0].update(modes={"CURSE": True}),
                   lambda s: s["units"][0].update(modes={"BLIND": True}, mode_durations={"BLIND": 2}),
                   lambda s: s["units"][0].update(modes={"PARALYZE": True}, mode_durations={"PARALYZE": 3}),
                   lambda s: s["units"][0].update(is_reflected=True),
                   lambda s: s["turn_order"].reverse(),
                   lambda s: s["board_cells"][8].update(defense_condition=1),
                   lambda s: (s["valid_actions"][1].update(target_cell=25), s["action_features"][1].update(target_cell=25, move_cell=25)),
                   lambda s: s["action_features"][2].update(expected_retaliation=10)]
        observations = [base]
        for change in changes:
            s = copy.deepcopy(state)
            change(s)
            obs = v.encode_observation(s)
            self.assertFalse(any(np.array_equal(obs, previous) for previous in observations))
            observations.append(obs)
        state["units"][0].update(modes={"BLIND": True}, mode_durations={"BLIND": 2})
        a = v.encode_observation(state)
        state["units"][0]["mode_durations"]["BLIND"] = 3
        self.assertFalse(np.array_equal(a, v.encode_observation(state)))

    def test_perspective_mirror(self):
        state = fixture()
        swapped = copy.deepcopy(state)
        mirror = lambda c: c // 11 * 11 + 10 - c % 11 if c >= 0 else c
        swapped["perspective_side"] = "defender"
        for u in swapped["units"]:
            u["side"] = "defender" if u["side"] == "attacker" else "attacker"
            for key in ("head_cell", "tail_cell"):
                u[key] = mirror(u[key])
        for c in swapped["board_cells"]:
            c["index"] = mirror(c["index"])
        for key in ("valid_actions", "action_features"):
            for a in swapped[key]:
                for field in ("target_cell", "move_cell"):
                    if field in a:
                        a[field] = mirror(a[field])
        a, b = v.encode_observation(state), v.encode_observation(swapped)
        self.assertEqual(a[2], b[2])
        self.assertEqual(a[98], b[98])
        np.testing.assert_array_equal(a[v.GLOBAL_OFFSET + 8:v.GLOBAL_OFFSET + 20], b[v.GLOBAL_OFFSET + 8:v.GLOBAL_OFFSET + 20])
        aa = a[v.BOARD_OFFSET:v.RELATION_OFFSET].reshape(8, 99)
        bb = b[v.BOARD_OFFSET:v.RELATION_OFFSET].reshape(8, 99)
        np.testing.assert_array_equal(aa, bb[:, [mirror(i) for i in range(99)]])
        self.assertEqual(a[v.ACTION_OFFSET + 2 * 16 + 10], b[v.ACTION_OFFSET + 2 * 16 + 10])

    def test_self_play_uses_argument(self):
        from train_ppo import Fheroes2SB3Wrapper, predict_state_action
        supplied = fixture()
        stale = fixture()
        stale["valid_actions"] = stale["valid_actions"][:1]
        stale["action_features"] = stale["action_features"][:1]
        wrapper = Fheroes2SB3Wrapper.__new__(Fheroes2SB3Wrapper)
        wrapper.env = type("StaleEnv", (), {"_current_state": stale})()

        class Model:
            def predict(self, obs, action_masks, deterministic):
                np.testing.assert_array_equal(obs, v.encode_observation(supplied))
                self_mask = wrapper.action_masks()
                assert self_mask.sum() == 1 and action_masks.sum() == 3
                return 2, None

        self.assertEqual(predict_state_action(Model(), supplied), supplied["valid_actions"][2])

    def test_model_compatibility(self):
        from gymnasium import spaces
        from train_ppo import validate_model_spaces
        model = type("Model", (), {})()
        model.observation_space = spaces.Box(-1, 1, shape=(1443,), dtype=np.float32)
        model.action_space = spaces.Discrete(256)
        with self.assertRaisesRegex(ValueError, "--fresh"):
            validate_model_spaces(model)

        model.observation_space = spaces.Box(-1, 1, shape=(9768,), dtype=np.float32)
        validate_model_spaces(model)
        model.action_space = spaces.Discrete(255)
        with self.assertRaisesRegex(ValueError, "--fresh"):
            validate_model_spaces(model)

    def test_ability_and_mode_indices(self):
        for index, ability in enumerate(v.ABILITY_TYPES, 30):
            s = fixture()
            s["units"][0]["abilities"] = [dict(type=ability, percentage=25, value=0)]
            expected = .25 if index in (33, 39) else 1
            self.assertEqual(v.encode_observation(s)[index], expected, v.UNIT_NAMES[index])
        for index, mode in enumerate(v.MODES, 60):
            s = fixture()
            s["units"][0].update(modes={mode: True}, mode_durations={mode: 5})
            obs = v.encode_observation(s)
            self.assertEqual(obs[index], 1, mode)
            if index < 75:
                self.assertEqual(obs[index + 17], .25, mode)
        for index, mode in ((58, "CAP_SUMMONELEM"), (59, "TELEPORT_ABILITY")):
            s = fixture()
            s["units"][0]["modes"] = {mode: True}
            self.assertEqual(v.encode_observation(s)[index], 1)

    def test_base_and_global_indices(self):
        s = fixture()
        s.update(turn_number=100, is_siege=True, spellcast_disabled=True, can_retreat=True, can_surrender=True,
                 monster_count=100)
        s["units"][0].update(dead=3, monster_id=9, is_reflected=True, is_flying=True, is_archer=True,
            is_hand_fighting=True, speed=15, remaining_speed=6, attack=25, defense=50, shots_left=20,
            base_damage_min=9, base_damage_max=99, morale=-5, luck=5, retaliation_allowed=True,
            has_moved=True, has_attacked=True, is_under_threat=True, enemy_threat_count=4)
        obs = v.encode_observation(s)
        np.testing.assert_allclose(obs[:30], [1, 1, 1, 1, .1, v.scale_log(10, 10000), v.scale_log(3, 10000),
            v.scale_log(95, 1e6), v.scale_log(10, 10000), .5, 23/99, 24/99, 1, 1, 1, 1, 1, .5, .2, .25, .5,
            .2, v.scale_log(9, 10000), v.scale_log(99, 10000), v.scale_log(100, 1e9), -.5, .5, 1, 1, 1])
        np.testing.assert_allclose(obs[92:96], [1, .2, 1/40, 0])
        np.testing.assert_allclose(obs[v.GLOBAL_OFFSET:v.GLOBAL_OFFSET + 24],
            [0, .5, 1, 1, 3/256, 1/256, 1/256, 1/256, v.scale_log(95, 1e6), v.scale_log(40, 1e6), 55/135,
             1/40, 1/40, 1/40, 0, v.scale_log(100, 1e9), v.scale_log(80, 1e9), 20/180, .2, .1, 1/99, 1/40, 2/40, 1])
        np.testing.assert_array_equal(obs[v.GLOBAL_OFFSET + 46:v.BOARD_OFFSET], [1, 1])
        # Reordering UIDs changes the slots, and the attack target follows its UID.
        s["units"][0]["uid"] = 101
        s["unit_relations"][0]["uid"] = 101
        s["current_unit_uid"] = 101
        s["turn_order"] = [101, 91]
        s["units"].reverse()
        s["unit_relations"].reverse()
        s["unit_slot_uids"] = [91, 101]
        s["action_features"][2]["target_slot"] = 0
        for c in s["board_cells"]:
            if c["occupant_uid"] == 7:
                c["occupant_uid"] = 101
        obs = v.encode_observation(s)
        self.assertEqual(obs[96 + 3], 1)
        self.assertAlmostEqual(obs[v.ACTION_OFFSET + 32 + 10], 1/40)

    def test_board_relations_spells_and_actions(self):
        s = fixture()
        s["board_cells"][5].update(blocked=True, reachable=True, enemy_threat_count=1,
                                    is_moat=True, defense_condition=.5, gate_passable=True)
        s["unit_relations"][1].update(path_distance=15, can_attack_from_current_position=True,
            can_attack_this_turn=True, damage_min=10, damage_max=20, expected_kills=2,
            expected_retaliation=19, target_expected_damage=38, target_can_reach_current_next_turn=True, target_threat=100)
        s["heroes"] = {"attacker": dict(attack=50, defense=20, power=30, knowledge=10,
            spell_points=50, max_spell_points=100, have_spellbook=True, spells=[1, 2], castable_spells=[1], max_direct_spell_damage=500),
            "defender": dict(have_spellbook=True, spells=[2, 3], castable_spells=[3])}
        obs = v.encode_observation(s)
        np.testing.assert_allclose(obs[v.BOARD_OFFSET:v.RELATION_OFFSET].reshape(8, 99)[:, 5], [1, 0, 0, 1, 1, 1, .5, 1])
        np.testing.assert_allclose(obs[v.RELATION_OFFSET + 12:v.RELATION_OFFSET + 24],
            [1, .5, 1, 1, .25, .5, .5, .2, .4, 1, v.scale_log(100, 1e9), .8])
        np.testing.assert_allclose(obs[v.GLOBAL_OFFSET + 24:v.GLOBAL_OFFSET + 35], [1, .5, .2, .3, .1, .05, .1, .5, 1, 2/128, .05])
        np.testing.assert_array_equal(obs[v.SPELL_OFFSET:v.ACTION_OFFSET].reshape(128, 4)[1:4],
                                     [[1, 1, 0, 0], [1, 0, 1, 0], [0, 0, 1, 1]])
        np.testing.assert_allclose(obs[v.ACTION_OFFSET + 32:v.ACTION_OFFSET + 48],
            [1, 0, 0, 1, 0, 0, 0, 31/99, 30/99, 0, 2/40, 0, 7/30, .5, 5/95, .5])


if __name__ == "__main__":
    unittest.main()
