"""Spell audit regressions: offline unittest; --live checks real engine execution."""
import argparse
import copy
import json
import os
from pathlib import Path
import unittest
from unittest import mock

import numpy as np
import torch

import vt2_observation as v
from release_gate import BENCHMARK_ARMIES, require_training_mix, validate_release_evidence
from test_vt2_encode import fixture


class SpellTests(unittest.TestCase):
    def test_extended_encoding_has_explicit_semantics(self):
        with unittest.mock.patch.dict(os.environ, FHEROES2_RL_HERO="1"):
            state = fixture()
            state["spell_feature_version"] = 1
            for category in range(8):
                action = dict(type="SPELLCAST", spell_id=8, target_cell=30, target_uid=91,
                              spell_category=category, is_target_dead=category == 4,
                              is_target_empty_cell=category == 5, expected_effect=30)
                state["valid_actions"].append(action)
                state["action_features"].append(dict(action, valid=True, SKIP=False, MOVE=False, ATTACK=False,
                    SPELLCAST=True, RETREAT=False, SURRENDER=False, target_slot=1))
            obs = v.encode_spell_observation(state)
            self.assertEqual(obs.shape, (10536,))
            self.assertTrue(np.isfinite(obs).all())
            extra = obs[v.OBS_DIM:].reshape(256, 3)
            np.testing.assert_array_equal(extra[3:11, 0], np.arange(1, 9) / 8)
            self.assertEqual(extra[7, 1], 1)
            self.assertEqual(extra[8, 2], 1)
            self.assertGreater(obs[v.ACTION_OFFSET + 3 * 16 + 13], 0)
            legacy = v.encode_observation(state)[v.ACTION_OFFSET:].reshape(256, 16)
            self.assertTrue((legacy[3:11][:, [10, 13, 15]] == 0).all())
            state.pop("spell_feature_version")
            with self.assertRaises(v.VT2ProtocolError):
                v.encode_spell_observation(state)

    def test_global_heads_require_real_mixture(self):
        from types import SimpleNamespace
        parameter = torch.nn.Parameter(torch.zeros(1))
        model = SimpleNamespace(policy=SimpleNamespace(named_parameters=lambda: [("mlp_extractor.scorer_attack.weight", parameter)]))
        one = dict(attacker=[dict(monster=6, count=10)], defender=[dict(monster=6, count=10)])
        with self.assertRaisesRegex(ValueError, "3 distinct"):
            require_training_mix(model, [dict(one, group=str(i)) for i in range(4)])
        with self.assertRaisesRegex(ValueError, "3 distinct"):
            require_training_mix(model, [dict(attacker=[dict(monster=6, count=i)], defender=one["defender"]) for i in (10, 20, 30)])
        many = [dict(attacker=[dict(monster=i, count=10)], defender=one["defender"]) for i in (1, 2, 6)]
        require_training_mix(model, many)

    def test_release_gate_fails_closed(self):
        # Clearly synthetic isolated fixture: these values are not evaluation results.
        evidence = dict(candidate_sha256="fixture-model", engine_sha256="fixture-engine", cells=[
            dict(family=f, side=s, bank=b, candidate=.6, baseline=.6, rule=.5,
                 battles=16, paired_seeds=True, protocol_errors=0)
            for f in BENCHMARK_ARMIES for s in ("attacker", "defender") for b in range(3)])
        validate_release_evidence(evidence, "fixture-model", "fixture-engine")
        partial = copy.deepcopy(evidence)
        partial["cells"].pop()
        with self.assertRaises(ValueError):
            validate_release_evidence(partial, "fixture-model", "fixture-engine")
        for row in evidence["cells"]:
            if row["family"] == "three_stack" and row["side"] == "attacker": row["candidate"] = 0
        with self.assertRaisesRegex(ValueError, "regressed"):
            validate_release_evidence(evidence, "fixture-model", "fixture-engine")

    def test_feature_router_and_explicit_migration(self):
        from spell_policy import migrate_model, SpellMechanismNetworks
        from mixed_expert_net import build_model
        from train_curriculum import BattleBatchMaskablePPO
        import tempfile
        source = Path(__file__).parent / "ppo_fheroes2_baseline_v018.zip"
        model = migrate_model(source)
        old = build_model(source, 3e-4, seed_head_b_from_a=False)[0]
        state = fixture()
        state["spell_feature_version"] = 1
        legacy = torch.tensor(v.encode_observation(state))[None]
        extended = torch.tensor(v.encode_spell_observation(state))[None]
        with torch.no_grad():
            before, before_v = old.policy.mlp_extractor(legacy)
            after, after_v = model.policy.mlp_extractor(extended)
        torch.testing.assert_close(before, after, rtol=0, atol=0)
        torch.testing.assert_close(before_v, after_v, rtol=0, atol=0)
        # Monster IDs alone cannot route the new mechanism experts.
        changed = extended.clone()
        changed[:, 4] = .9
        torch.testing.assert_close(SpellMechanismNetworks.mechanism_features(extended),
                                   SpellMechanismNetworks.mechanism_features(changed))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model_v001.zip"
            model.save(path)
            loaded = BattleBatchMaskablePPO.load(path, device="cpu")
            with torch.no_grad():
                logits, _ = loaded.policy.mlp_extractor(extended)
            torch.testing.assert_close(after, logits, rtol=0, atol=0)
            self.assertFalse(loaded.policy.mlp_extractor.scorer[0].weight.requires_grad)
            from train_ppo import find_latest_usable_model_version, save_model_metadata
            prefix = str(Path(temp) / "model")
            save_model_metadata(str(path.with_suffix("")), schema_version=v.OBS_SCHEMA, obs_dim=v.OBS_DIM)
            self.assertEqual(find_latest_usable_model_version(prefix)[0], 0)
            save_model_metadata(str(path.with_suffix("")), schema_version=v.SPELL_OBS_SCHEMA, obs_dim=v.SPELL_OBS_DIM)
            self.assertEqual(find_latest_usable_model_version(prefix)[0], 1)
        # Offline gradient check: a new composition has a trainable action path.
        model.policy.optimizer.zero_grad()
        logits, values = model.policy.mlp_extractor(extended)
        (logits[0, 1] + values.sum()).backward()
        self.assertGreater(model.policy.mlp_extractor.mechanisms[0][-1].weight.grad.abs().sum().item(), 0)
        self.assertIsNone(model.policy.mlp_extractor.scorer[0].weight.grad)

    def test_publisher_rejects_before_any_write(self):
        import tempfile
        from publish_model import publish
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            evidence = root / "invalid.json"
            evidence.write_text('{"status":"incomplete"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                publish(root / "absent.zip", root / "baseline.zip", evidence, root / "published.zip")
            self.assertFalse((root / "published.zip").exists())
            self.assertFalse((root / "published.metadata.json").exists())

    def test_migration_rejects_unknown_or_partial_parameters(self):
        from mixed_expert_net import build_model
        from spell_policy import migrate_model
        source = Path(__file__).parent / "ppo_fheroes2_baseline_v018.zip"
        old = build_model(source, 3e-4, seed_head_b_from_a=False)[0]
        for missing, unexpected in (
            (["mlp_extractor.scorer.0.weight"], []),
            (["mlp_extractor.scorer_fallback.0.weight"], []),
            (["mlp_extractor.scorer_hero.0.weight"], []),
            ([], ["mlp_extractor.unknown_trained_head.weight"]),
        ):
            with self.subTest(missing=missing, unexpected=unexpected):
                with mock.patch("mixed_expert_net.build_model", return_value=(old, missing, unexpected)):
                    with self.assertRaises(ValueError):
                        migrate_model(source)


def live_checks(directory):
    from train_curriculum import engine, write_json
    from unittest.mock import patch
    directory.mkdir(parents=True, exist_ok=True)
    scene_file = directory / "spells_scenarios.json"
    # Peasants die to targeted spells while the other four stacks keep combat active.
    army = [dict(monster=m, count=c) for m, c in ((1, 1), (6, 20), (2, 20), (4, 20), (48, 20))]
    write_json(scene_file, [dict(seed=3271000000, dummy=False, attacker=army, defender=army, group="spell_protocol")])
    evidence = []
    with patch.dict(os.environ, FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_ALL_SPELLS="1",
                    FHEROES2_RL_HERO_POWER="20", FHEROES2_RL_HERO_MANA="200"):
        with engine(scene_file, "both", diagnostics=True, observation_schema=v.SPELL_OBS_SCHEMA) as base:
            assert base._accept_client()
            state = base._receive_state()

            def check(packet):
                assert packet is not None
                v.validate_state(packet, strict=True)
                assert len(packet["valid_actions"]) <= 256
                assert packet.get("serialization_actions_unchanged") is True
                assert packet.get("last_action_feedback", {}).get("status") not in ("fallback", "rejected")
                assert np.isfinite(v.encode_spell_observation(packet)).all()

            check(state)
            spells = [a for a in state["valid_actions"] if a["type"] == "SPELLCAST"]
            for spell_id in (11, 13, 16, 20, 21, 22, 25, 28, 29, 36, 37, 43):
                entries = [a for a in spells if a["spell_id"] == spell_id]
                assert len(entries) <= 1, (spell_id, len(entries))
            for spell_id in (10, 12, 44, 45, 46, 47):
                entries = [a for a in spells if a["spell_id"] == spell_id]
                assert entries and entries[0]["expected_effect"] > 0, spell_id
            assert any(a["spell_id"] == 5 and 0 <= a["destination_cell"] < 99 for a in spells)
            assert any(a["spell_id"] == 34 and a.get("is_target_empty_cell") for a in spells), "Cold Ring needs empty centres"
            assert state["spell_actions_truncated"] and state["spell_actions_dropped"] > 0
            evidence.append(dict(check="all_spells_opening", generated=state["actions_generated"],
                                 kept=len(state["valid_actions"]), dropped=state["spell_actions_dropped"],
                                 spellbook_ids=state["heroes"][state["perspective_side"]]["spells"],
                                 spell_ids=sorted({a["spell_id"] for a in spells})))

            # Execute one summon; the next packet must include a new elemental at the advertised cell.
            summon = next(a for a in spells if a["spell_id"] == 44)
            initial_uids = set(state["unit_slot_uids"])
            state = base._send_and_recv(summon)
            check(state)
            summoned = [u for u in state["units"] if u["uid"] not in initial_uids]
            assert len(summoned) == 1 and summoned[0]["head_cell"] == summon["target_cell"]
            evidence.append(dict(check="summon_executed", uid=summoned[0]["uid"], cell=summon["target_cell"]))

        # Separate battles: each cast consumes the hero's turn, so don't hide later tests behind that flag.
        for spell_id in (28, 10, 12, 5):
            with engine(scene_file, "both", diagnostics=True, observation_schema=v.SPELL_OBS_SCHEMA) as base:
                assert base._accept_client()
                state = base._receive_state()
                cast = next(a for a in state["valid_actions"] if a.get("spell_id") == spell_id)
                before = copy.deepcopy(state)
                state = base._send_and_recv(cast)
                check(state)
                if spell_id == 28:
                    actual = {side: sum(u["hp_total"] for u in before["units"] if u["side"] == side)
                                  - sum(u["hp_total"] for u in state["units"] if u["side"] == side)
                              for side in ("attacker", "defender")}
                    own = before["perspective_side"]
                    other = "defender" if own == "attacker" else "attacker"
                    assert actual[other] == cast["expected_damage"]
                    assert actual[own] == cast["expected_friendly_damage"]
                else:
                    target = next(u for u in state["units"] if u["uid"] == cast["target_uid"])
                    if spell_id == 5:
                        assert target["head_cell"] == cast["destination_cell"] != cast["target_cell"]
                    else:
                        assert target["modes"]["HASTE" if spell_id == 10 else "SLOW"]
                evidence.append(dict(check="cast_executed", spell_id=spell_id,
                                     feedback=state.get("last_action_feedback")))

        for restore_id in (6, 8):
            with patch.dict(os.environ, FHEROES2_RL_HERO_POWER="19"), engine(scene_file, "both", diagnostics=True, observation_schema=v.SPELL_OBS_SCHEMA) as base:
                assert base._accept_client()
                state = base._receive_state()
                target_uids = {u["uid"] for u in state["units"] if u["monster_id"] == 6}
                arrow = next(a for a in state["valid_actions"] if a.get("spell_id") == 26 and a.get("target_uid") in target_uids)
                state = base._send_and_recv(arrow)
                for _ in range(80):
                    check(state)
                    casts = [a for a in state["valid_actions"] if a.get("spell_id") == restore_id
                             and a.get("target_uid") == arrow["target_uid"]]
                    if casts:
                        cast = casts[0]
                        before = next(u for u in state["units"] if u["uid"] == cast["target_uid"])
                        assert before["count"] > 0 and not cast["is_target_dead"] and cast["expected_effect"] > 0, (restore_id, cast, before)
                        state = base._send_and_recv(cast)
                        check(state)
                        target = next(u for u in state["units"] if u["uid"] == cast["target_uid"])
                        assert target["hp_total"] - before["hp_total"] == cast["expected_effect"]
                        evidence.append(dict(check="living_restore_executed", spell_id=restore_id, restored=cast["expected_effect"]))
                        break
                    state = base._send_and_recv(dict(type="SKIP"))
                else:
                    raise AssertionError(f"No living restore action {restore_id}")

        with engine(scene_file, "both", diagnostics=True, observation_schema=v.SPELL_OBS_SCHEMA) as base:
            assert base._accept_client()
            state = base._receive_state()
            haste = next(a for a in state["valid_actions"] if a.get("spell_id") == 10)
            state = base._send_and_recv(haste)
            for _ in range(80):
                check(state)
                dispels = [a for a in state["valid_actions"] if a.get("spell_id") == 24 and a.get("target_uid") == haste["target_uid"]]
                if dispels:
                    cast = dispels[0]
                    assert abs(cast["expected_effect"]) == 1
                    state = base._send_and_recv(cast)
                    check(state)
                    target = next(u for u in state["units"] if u["uid"] == cast["target_uid"])
                    assert not target["modes"]["HASTE"]
                    evidence.append(dict(check="dispel_executed", effect=cast["expected_effect"]))
                    break
                state = base._send_and_recv(dict(type="SKIP"))
            else:
                raise AssertionError("No dispel action appeared")

        with engine(scene_file, "both", diagnostics=True, observation_schema=v.SPELL_OBS_SCHEMA) as base:
            assert base._accept_client()
            state = base._receive_state()
            cast = copy.deepcopy(next(a for a in state["valid_actions"] if a.get("spell_id") == 10))
            cast["expected_effect"] += 1
            state = base._send_and_recv(cast)
            v.validate_state(state, strict=True)
            feedback = state["last_action_feedback"]
            assert feedback["status"] == "fallback" and "offered action list" in feedback["reason"], feedback
            evidence.append(dict(check="modified_candidate_rejected", feedback=feedback))

        # Kill a small stack, then wait for the allied hero's next casting turn.
        with engine(scene_file, "both", diagnostics=True, observation_schema=v.SPELL_OBS_SCHEMA) as base:
            assert base._accept_client()
            state = base._receive_state()
            for step in range(80):
                check(state)
                resurrection = [a for a in state["valid_actions"] if a.get("spell_category") == 4 and a.get("is_target_dead")]
                if resurrection:
                    cast = resurrection[0]
                    corpse = next(u for u in state["units"] if u["uid"] == cast["target_uid"])
                    assert corpse["count"] == 0 and cast["expected_effect"] > 0
                    state = base._send_and_recv(cast)
                    check(state)
                    revived = next(u for u in state["units"] if u["uid"] == cast["target_uid"])
                    assert revived["count"] > 0
                    evidence.append(dict(check="corpse_resurrected", spell_id=cast["spell_id"], uid=revived["uid"]))
                    break
                targets = {u["uid"] for u in state["units"] if u["monster_id"] == 1 and u["count"] > 0}
                casts = [a for a in state["valid_actions"] if a.get("spell_id") == 26 and a.get("target_uid") in targets]
                state = base._send_and_recv(casts[0] if casts else dict(type="SKIP"))
            else:
                raise AssertionError("No corpse resurrection action appeared")
    write_json(directory / "spell_execution.json", evidence)
    print(json.dumps(evidence, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path)
    args, remaining = parser.parse_known_args()
    if args.live:
        live_checks(args.live)
    else:
        torch.set_num_threads(1)
        unittest.main(argv=[__file__, *remaining])
