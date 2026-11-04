"""Exact BC labels and passive observer acceptance; never trains a policy.

Offline: python test_rule_export.py
Live: python test_rule_export.py --run-dir runs/<new-directory>
Optional --before-executable and --before-v018 compare a pre-change engine
and the 62 real-observation outputs captured before editing.
"""
import argparse
from collections import Counter, defaultdict
import copy
import gzip
import hashlib
import json
import logging
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from export_rule_actions import collect
from mixed_expert_net import build_model
from rule_observer import RuleObserverEnv, validate_teacher_label
from test_query_teacher import without_timings
from test_vt2_encode import fixture
from train_curriculum import EXE, RL_DIR, engine, sha256, write_json
from vt2_observation import encode_observation, action_masks

STARTUP_ATTEMPTS = 240


def offline_checks():
    checked = 0
    def must_reject(state):
        try:
            validate_teacher_label(state)
        except ValueError:
            return
        raise AssertionError("Invalid teacher label accepted")

    for index, command in enumerate((dict(type=8, parameters=[7]),
                                      dict(type=0, parameters=[7, 24]),
                                      dict(type=1, parameters=[7, 91, 29, 30, 4]))):
        state = fixture()
        state.update(battle_over=False, ai_action_index=index, ai_action_reason="exact",
                     ai_action=state["valid_actions"][index], teacher_commands=[command])
        validate_teacher_label(state)
        for bad in (-2, True, 256):
            altered = copy.deepcopy(state)
            altered["ai_action_index"] = bad
            must_reject(altered)
            checked += 1
        for parameter in range(min(3, len(command["parameters"]))):
            altered = copy.deepcopy(state)
            altered["teacher_commands"][0]["parameters"][parameter] += 1
            must_reject(altered)
            checked += 1
        altered = copy.deepcopy(state)
        altered["teacher_commands"].append(command)
        must_reject(altered)
        checked += 1
    for spell, args in ((1, [1, 30]), (5, [5, 30, 24])):
        state = fixture()
        action = dict(type="SPELLCAST", spell_id=spell, target_cell=30)
        if spell == 5:
            action["destination_cell"] = 24
        feature = dict(action, valid=True, **{t: t == "SPELLCAST" for t in
                       ("SKIP", "MOVE", "ATTACK", "SPELLCAST", "RETREAT", "SURRENDER")})
        state["valid_actions"].append(action)
        state["action_features"].append(feature)
        state.update(ai_action_index=3, ai_action_reason="exact", ai_action=action,
                     teacher_commands=[dict(type=2, parameters=args)])
        with patch.dict(os.environ, {"FHEROES2_RL_HERO": "1"}):
            validate_teacher_label(state)
            for parameter in range(len(args)):
                altered = copy.deepcopy(state)
                altered["teacher_commands"][0]["parameters"][parameter] += 1
                must_reject(altered)
                checked += 1
    # No candidate may be substituted for an unavailable expert decision.
    missing = fixture()
    missing.update(ai_action_index=-1, ai_action_reason="candidate_absent")
    validate_teacher_label(missing)
    terminal = dict(battle_over=True, ai_action_index=-1)
    validate_teacher_label(terminal)
    terminal["ai_action_index"] = 0
    must_reject(terminal)
    checked += 1

    state = fixture()
    state.update(ai_action_index=0, ai_action_reason="exact", ai_action=state["valid_actions"][0],
                 teacher_commands=[dict(type=8, parameters=[7])])
    arena = object.__new__(RuleObserverEnv)
    arena._current_state, arena._client_sock, arena._step_count = state, object(), 0
    arena._receive_state = lambda: dict(battle_over=True, winner_side="defender")
    with patch("fheroes2_env._send_message", side_effect=AssertionError("observer sent an action")):
        _, reward, done, truncated, info = arena.step(state["valid_actions"][0])
        assert reward == 0 and done and not truncated and info["reward_is_placeholder"]
        arena._current_state = state
        arena.step()
        arena._current_state = state
        try:
            arena.step(state["valid_actions"][1])
        except ValueError:
            pass
        else:
            raise AssertionError("Observer accepted an external action")
        try:
            arena.query_teacher()
        except RuntimeError:
            pass
        else:
            raise AssertionError("Observer accepted a control request")
    return dict(invalid_labels_rejected=checked, passive_steps_send_no_bytes=True,
                mismatched_external_action_rejected=True, observer_query_rejected=True)


def scenes():
    shapes = (([4, 2, 15], [6, 3, 30]), ([6, 2, 31], [4, 3, 32]),
              ([48, 13, 15], [51, 14, 30]), ([22, 24, 40], [23, 25, 59]),
              ([41, 44, 20], [42, 45, 43]))
    result = []
    for i in range(20):
        defender, attacker = shapes[i % 5]
        count = (16, 20, 24, 28)[i // 5]
        result.append(dict(seed=9840000 + i, dummy=False,
                           attacker=[dict(monster=m, count=count) for m in attacker],
                           defender=[dict(monster=m, count=count) for m in defender],
                           group=f"bc/p20/{i % 5}/count{count}"))
    return result


def clean(state, observer=True):
    # Observer teacher feedback is capture metadata already present before this
    # task. Keep ordinary RL feedback and all physical/initial/event fields.
    omit = {"teacher_commands", "ai_action_index", "ai_action_source", "ai_action_reason", "ai_action",
            "ai_action_fallback", "ai_action_detail"}
    if observer:
        omit.add("last_action_feedback")
    return without_timings({k: v for k, v in state.items() if k not in omit})


def digest(state, observer=True):
    return hashlib.sha256(json.dumps(clean(state, observer), sort_keys=True).encode()).hexdigest()


def trace(path, executable, side="observer", model=None, observation_schema="vt2", expected_initial=None):
    rows = []
    with engine(path, side, diagnostics=True, executable=executable, observation_schema=observation_schema) as arena:
        if side in ("observer", "rule"):
            assert arena._accept_client()
            state = arena._receive_state()
        else:
            arena.return_terminal_on_reset = True
            state, _ = arena.reset()
        if expected_initial is not None and digest(state, side == "observer") != expected_initial:
            return [state]
        for _ in range(2001):
            assert state is not None, "Disconnected before terminal"
            if side != "rule":
                assert "ai_action_index" not in state, "Export metadata leaked to ordinary mode"
            rows.append(state)
            if state["battle_over"]:
                return rows
            if model is None:
                state = arena._receive_state()
            else:
                index = int(model.predict(encode_observation(state), action_masks=action_masks(state),
                                          deterministic=True)[0])
                state, _, _, truncated, info = arena.step(state["valid_actions"][index])
                assert not truncated and not info.get("protocol_error"), info
    raise AssertionError("Trajectory exceeded 2000 decisions")


def paired_reference(path, expected, executable, directory, name, *, side="observer", model=None, observation_schema="vt2"):
    observer = side == "observer"
    initial = digest(expected[0], observer)
    mismatch_hashes = Counter()
    for attempt in range(STARTUP_ATTEMPTS):
        actual = trace(path, executable, side, model, observation_schema, initial)
        actual_initial = digest(actual[0], observer)
        if initial != actual_initial:
            mismatch_hashes[actual_initial] += 1
            continue
        with gzip.open(directory / f"{name}.jsonl.gz", "wt", encoding="utf-8") as out:
            for state in actual:
                out.write(json.dumps(state) + "\n")
        assert len(actual) == len(expected), (name, "trajectory length", len(expected), len(actual))
        for step, (left, right) in enumerate(zip(expected, actual)):
            if clean(left, observer) != clean(right, observer):
                write_json(directory / f"{name}_difference.json", dict(step=step, expected=left, actual=right))
                raise AssertionError((name, "same-initial-state trajectory drift", step))
        return dict(name=name, matched_packets=len(actual), initial_mismatch_attempts=attempt,
                    initial_mismatch_hashes=dict(mismatch_hashes),
                    initial_sha256=initial, winner=actual[-1]["winner_side"])
    write_json(directory / f"{name}_unmatched.json", dict(expected=initial, attempts=dict(mismatch_hashes)))
    raise AssertionError((name, f"No matching initial state within {STARTUP_ATTEMPTS} attempts"))


def replay_labels(path, expected, executable, directory, name):
    """Execute exported indices through the real wire parser, comparing every packet."""
    mismatches = 0
    for _ in range(STARTUP_ATTEMPTS):
        with engine(path, "both", diagnostics=True, executable=executable, observation_schema="vt2_spell_v1") as arena:
            arena.return_terminal_on_reset = True
            state, _ = arena.reset()
            if clean(state) != clean(expected[0]):
                mismatches += 1
                continue
            actual = []
            for step, reference in enumerate(expected):
                actual.append(state)
                if clean(state) != clean(reference):
                    write_json(directory / f"{name}_difference.json", dict(step=step, expected=reference, actual=state))
                    raise AssertionError((name, "candidate execution differs from native command", step))
                if reference["battle_over"]:
                    break
                index = reference["ai_action_index"]
                assert index >= 0 and action_masks(state)[index]
                state, _, done, truncated, info = arena.step(state["valid_actions"][index])
                assert not truncated and not info["protocol_error"] and info["last_action_feedback"]["status"] == "executed"
                assert done == bool(state["battle_over"])
            assert actual[-1]["battle_over"]
            with gzip.open(directory / f"{name}.jsonl.gz", "wt", encoding="utf-8") as out:
                for state in actual:
                    out.write(json.dumps(state) + "\n")
            return dict(name=name, matched_packets=len(actual), initial_mismatch_attempts=mismatches,
                        candidate_actions=len(actual) - 1, winner=actual[-1]["winner_side"])
    raise AssertionError((name, f"No matching replay initial state within {STARTUP_ATTEMPTS} attempts"))


def paired_native_modes(path, executable, directory, name, *, before_executable=None, side="observer", model=None):
    """Match a common initial state, without requiring one rare startup variant.

    Cache both modes' actual traces and match only the complete initial packet;
    never inspect outcomes to choose a reference. All matching futures must agree.
    """
    ordinary = before_executable is not None
    modes = (("before", before_executable, side), ("current", executable, side)) if ordinary else (
        ("rule", executable, "rule"), ("observer", executable, "observer"))
    left_name, right_name = modes[0][0], modes[1][0]
    caches = {name: {} for name, _, _ in modes}
    initials = {name: Counter() for name, _, _ in modes}
    for attempt in range(24):
        for mode, exe, control_side in modes:
            rows = trace(path, exe, control_side, model=model,
                         observation_schema="vt2" if ordinary else "vt2_spell_v1")
            initial = digest(rows[0], not ordinary)
            initials[mode][initial] += 1
            caches[mode][initial] = rows
        common = caches[left_name].keys() & caches[right_name].keys()
        if not common:
            continue
        initial = sorted(common)[0]
        teacher, reference = caches[left_name][initial], caches[right_name][initial]
        assert len(teacher) == len(reference), (name, "trajectory length drift")
        for step, (left, right) in enumerate(zip(teacher, reference)):
            if clean(left, not ordinary) != clean(right, not ordinary):
                write_json(directory / f"{name}_difference.json", dict(step=step, expected=left, actual=right))
                raise AssertionError((name, "same-initial-state native drift", step))
        for side, rows in ((left_name, teacher), (right_name, reference)):
            with gzip.open(directory / f"{name}_{side}.jsonl.gz", "wt", encoding="utf-8") as out:
                for state in rows:
                    out.write(json.dumps(state) + "\n")
        return teacher, dict(name=name, matched_packets=len(teacher), startup_rounds=attempt + 1,
                             initial_hashes={k: dict(v) for k, v in initials.items()}, initial_sha256=initial,
                             winner=teacher[-1]["winner_side"])
    raise AssertionError((name, "No common initial state between both native modes in 24 rounds"))


def legacy_outputs(model):
    data = np.load(RL_DIR / "runs/large_policy_pipeline_20261029_v1/benchmark/observations.npz")
    with torch.no_grad():
        x = torch.as_tensor(data["observations"])
        pi, vf = model.policy.mlp_extractor(model.policy.extract_features(x))
        return dict(logits=model.policy.action_net(pi).numpy(), values=model.policy.value_net(vf).numpy(),
                    actions=model.policy.get_distribution(x, action_masks=data["masks"]).get_actions(deterministic=True).numpy())


def live(args):
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    logging.getLogger("fheroes2_env").setLevel(logging.ERROR)
    torch.set_num_threads(2)
    torch.manual_seed(20261029)
    model, _, unexpected = build_model(RL_DIR / "ppo_fheroes2_baseline_v018.zip", 1e-4)
    assert not unexpected
    model.policy.set_training_mode(False)
    outputs = legacy_outputs(model)
    np.savez_compressed(directory / "v018_outputs.npz", **outputs)
    evidence = dict(status="running", offline=offline_checks(), weights_updated=False,
                    engine_sha256=sha256(args.executable),
                    v018_sha256=sha256(RL_DIR / "ppo_fheroes2_baseline_v018.zip"))
    write_json(directory / "verification.json", evidence)
    try:
        if args.before_v018:
            baseline = np.load(args.before_v018)
            evidence["v018_regression"] = {key: bool(np.array_equal(value, baseline[key])) for key, value in outputs.items()}
            evidence["v018_regression"]["real_observations"] = len(outputs["logits"])
            assert all(evidence["v018_regression"][k] for k in outputs)
        profile = {k: v for k, v in os.environ.items() if not k.startswith("FHEROES2_RL_HERO")}
        profile.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER="20", FHEROES2_RL_HERO_EXTRA_SPELLS="1")
        bank = scenes()
        path = directory / "scenes.json"
        write_json(path, bank)
        with patch.dict(os.environ, profile, clear=True):
            evidence["export"] = collect(path, directory / "export20", executable=args.executable)
            assert evidence["export"]["battles"] == 20 and evidence["export"]["elapsed_seconds"] < 300
            assert evidence["export"]["zero_decision_battles"] == evidence["export"]["zero_label_battles"] == 0
            assert evidence["export"]["mean_trajectory"] >= 6
            trajectories = defaultdict(list)
            with gzip.open(directory / "export20/states.jsonl.gz", "rt", encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    validate_teacher_label(row["state"])
                    trajectories[row["episode"]].append(row["state"])
            evidence["observer_pairs"] = []
            for episode, scenario in enumerate(bank):
                single = directory / f"pair_{episode}.json"
                write_json(single, [scenario])
                evidence["observer_pairs"].append(paired_reference(single, trajectories[episode], args.executable,
                                                                      directory, f"observer_{episode}"))
                if args.before_executable:
                    evidence["observer_pairs"].append(paired_reference(single, trajectories[episode], args.before_executable,
                                                                          directory, f"old_observer_{episode}"))
                print(f"paired native trajectory {episode + 1}/20", flush=True)
            # Explicit full-schema comparison measures coverage without changing
            # the default 9768-dimensional contract or ordinary candidates.
            evidence["full_schema_export"] = collect(path, directory / "full_schema20", executable=args.executable,
                                                       observation_schema="vt2_spell_v1")
            assert evidence["full_schema_export"]["samples"] == evidence["full_schema_export"]["decisions"]
            evidence["full_observer_pairs"], evidence["candidate_replay_pairs"] = [], []
            for episode, scenario in enumerate(bank):
                single = directory / f"pair_{episode}.json"
                paired_teacher, native_pair = paired_native_modes(single, args.executable, directory, f"full_observer_{episode}")
                evidence["full_observer_pairs"].append(native_pair)
                evidence["candidate_replay_pairs"].append(replay_labels(single, paired_teacher, args.executable,
                    directory, f"candidate_replay_{episode}"))
                print(f"full-schema native/candidate replay {episode + 1}/20", flush=True)
        if args.before_executable:
            evidence["ordinary_rl_pairs"] = []
            for hero in (False, True):
                environment = profile if hero else {k: v for k, v in profile.items() if not k.startswith("FHEROES2_RL_HERO")}
                with patch.dict(os.environ, environment, clear=True):
                    for i, scenario in enumerate(bank[:2]):
                        for side in ("attacker", "defender"):
                            path = directory / f"rl_{int(hero)}_{i}_{side}.json"
                            write_json(path, [scenario])
                            _, pair = paired_native_modes(path, args.executable, directory, f"rl_{int(hero)}_{i}_{side}",
                                before_executable=args.before_executable, side=side, model=model)
                            evidence["ordinary_rl_pairs"].append(pair)
                            print(f"ordinary RL paired hero={hero} scenario={i} side={side}", flush=True)
        evidence["status"] = "complete"
    except BaseException as error:
        evidence.update(status="failed", error=repr(error))
        raise
    finally:
        write_json(directory / "verification.json", evidence)
    print(json.dumps({k: v for k, v in evidence.items() if k not in ("observer_pairs", "ordinary_rl_pairs")},
                     ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--executable", type=Path, default=EXE)
    parser.add_argument("--before-executable", type=Path)
    parser.add_argument("--before-v018", type=Path)
    args = parser.parse_args()
    if args.run_dir:
        live(args)
    else:
        print(json.dumps(offline_checks(), indent=2))


if __name__ == "__main__":
    main()
