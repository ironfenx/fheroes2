"""Regression for a missing first teacher label: finish the battle, skip only the sample.

Offline: python test_rule_export_coverage.py
Live: python test_rule_export_coverage.py --run-dir runs/<new-directory>
      [--before-executable path/to/pre-change/fheroes2.exe]
The live probe uses the reported 9979000 three-stack seed, then 19 more seeds.
No training, no action/observation-space change, no approximate BC labels.
"""
import argparse
from collections import Counter, defaultdict
import copy
import gzip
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
from test_rule_export import clean, digest, legacy_outputs, paired_native_modes, trace
from test_vt2_encode import fixture
from train_curriculum import EXE, RL_DIR, engine, sha256, write_json
from vt2_observation import action_masks, encode_observation


def offline():
    state = fixture()
    state.update(ai_action_index=-1, ai_action_reason="attack_geometry_not_representable",
                 ai_action=None, ai_action_fallback=dict(index=2, action=state["valid_actions"][2],
                 approximate=True, used_for_execution=False, match="same_target_nearest_attack_position",
                 requested_action=dict(type="ATTACK", target_uid=91, move_cell=-1)))
    validate_teacher_label(state)
    cases = []
    for key, value in (("index", -1), ("index", True), ("index", 256),
                       ("action", dict(type="SKIP")), ("approximate", False),
                       ("used_for_execution", True), ("match", ""),
                       ("requested_action", dict(type="ATTACK", target_uid=92, move_cell=-1))):
        bad = copy.deepcopy(state)
        bad["ai_action_fallback"][key] = value
        cases.append(bad)
    bad = copy.deepcopy(state)
    bad["ai_action_index"] = 2
    cases.append(bad)
    for bad in cases:
        try:
            validate_teacher_label(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("Approximate suggestion accepted as an exact/corrupt label")
    arena = object.__new__(RuleObserverEnv)
    arena._current_state, arena._client_sock, arena._step_count = state, object(), 0
    def must_not_receive():
        raise AssertionError("Approximate suggestion advanced the passive stream")
    arena._receive_state = must_not_receive
    try:
        arena.step(state["ai_action_fallback"]["action"])
    except ValueError:
        pass
    else:
        raise AssertionError("Approximate suggestion was accepted for execution")
    return dict(fallback_negative_checks=len(cases), approximate_labels_never_promoted=True,
                approximate_step_rejected_without_advancing=True)


def scenario(seed, left=(6, 3, 30), right=(4, 2, 15), group="reported/3v3"):
    return dict(seed=seed, dummy=False, group=group,
                attacker=[dict(monster=m, count=10) for m in left],
                defender=[dict(monster=m, count=10) for m in right])


def read_export(directory):
    episodes = defaultdict(list)
    with gzip.open(directory / "states.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            validate_teacher_label(row["state"])
            episodes[row["episode"]].append(row["state"])
    arrays = np.load(directory / "expert.npz")
    expected = []
    for episode, rows in episodes.items():
        assert rows[-1]["battle_over"], "Missing label must never terminate collection"
        for step, state in enumerate(rows[:-1]):
            index = state["ai_action_index"]
            if index >= 0:
                expected.append((episode, step, index))
    assert len(expected) == len(arrays["action"])
    for row, (episode, step, index) in enumerate(expected):
        state = episodes[episode][step]
        assert arrays["episode"][row] == episode and arrays["step"][row] == step
        assert arrays["action"][row] == index and arrays["mask"][row, index]
        assert np.array_equal(arrays["obs"][row], encode_observation(state))
        assert np.array_equal(arrays["mask"][row], action_masks(state))
    return episodes


def pair_modes(path, executable, before_executable, directory, name):
    """All three modes must share the complete initial state before any result comparison."""
    modes = [("export", executable, "rule"), ("observe", executable, "observer")]
    if before_executable:
        modes.append(("before_export", before_executable, "rule"))
    caches, initials = {m: {} for m, _, _ in modes}, {m: Counter() for m, _, _ in modes}
    for attempt in range(24):
        for mode, exe, side in modes:
            rows = trace(path, exe, side)
            first = digest(rows[0])
            caches[mode][first] = rows
            initials[mode][first] += 1
        common = set.intersection(*(set(values) for values in caches.values()))
        if not common:
            continue
        first = sorted(common)[0]
        reference = caches["export"][first]
        for mode, _, _ in modes:
            rows = caches[mode][first]
            assert len(rows) == len(reference), (name, mode, "length drift")
            for step, (left, right) in enumerate(zip(reference, rows)):
                if clean(left) != clean(right):
                    write_json(directory / f"{name}_{mode}_difference.json", dict(step=step, reference=left, actual=right))
                    raise AssertionError((name, mode, "physical trajectory drift", step))
                assert np.array_equal(encode_observation(left), encode_observation(right))
                assert np.array_equal(action_masks(left), action_masks(right))
                if mode == "before_export":
                    for key in ("teacher_commands", "ai_action_index", "ai_action_reason", "ai_action"):
                        assert left.get(key) == right.get(key), (name, step, key)
            with gzip.open(directory / f"{name}_{mode}.jsonl.gz", "wt", encoding="utf-8") as out:
                for state in rows:
                    out.write(json.dumps(state) + "\n")
        return dict(name=name, matched_packets=len(reference), comparison_modes=len(modes),
                    sampling_rounds=attempt + 1, initial_sha256=first,
                    initial_hashes={m: dict(v) for m, v in initials.items()}, winner=reference[-1]["winner_side"])
    raise AssertionError((name, "No shared initial state in 24 sampling rounds"))


def run(args):
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    logging.getLogger("fheroes2_env").setLevel(logging.ERROR)
    evidence = dict(status="running", offline=offline(), weights_updated=False,
                    engine_sha256=sha256(args.executable), observation_dim=9768, action_dim=256)
    write_json(directory / "verification.json", evidence)
    environment = {k: v for k, v in os.environ.items() if not k.startswith("FHEROES2_RL_HERO")}
    environment.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER="20", FHEROES2_RL_HERO_EXTRA_SPELLS="1")
    try:
        bank = [scenario(9979000 + i) for i in range(20)]
        path = directory / "reported20.json"
        write_json(path, bank)
        with patch.dict(os.environ, environment, clear=True):
            evidence["export"] = collect(path, directory / "export20", executable=args.executable)
            result = evidence["export"]
            assert result["exact_ratio"] >= .90 and result["mean_trajectory"] >= 6
            assert result["zero_label_battles"] == result["zero_decision_battles"] == 0
            assert result["approximate_samples_in_dataset"] == 0 and result["elapsed_seconds"] < 300
            trajectories = read_export(directory / "export20")
            # This is the precise caller failure mode: breaking on the first -1
            # yields zero samples, whereas stepping past it yields later exact labels.
            early_exit = sum(rows[0]["ai_action_index"] < 0 for rows in trajectories.values())
            evidence["missing_first_label"] = dict(battles=early_exit,
                all_reached_terminal=True, exact_samples_after_missing=result["samples"],
                first_requested=trajectories[0][0].get("ai_action"),
                first_fallback=trajectories[0][0].get("ai_action_fallback"))
            assert early_exit == 20
            initial_counts = []
            for name, left, right in (("1v1", (4,), (6,)), ("2v1", (4, 2), (6,)),
                                      ("2v2", (4, 2), (6, 3)), ("3v3", (4, 2, 15), (6, 3, 30))):
                single = directory / f"formation_{name}.json"
                write_json(single, [scenario(9979000, left, right, name)])
                with engine(single, "rule", diagnostics=True, executable=args.executable) as arena:
                    state, _ = arena.reset()
                    count = labelled = 0
                    first_index = state["ai_action_index"]
                    while not state["battle_over"]:
                        labelled += state["ai_action_index"] >= 0
                        count += 1
                        state, _, _, truncated, _ = arena.step()
                        assert not truncated
                    initial_counts.append(dict(formation=name, first_index=first_index, decisions=count,
                                               exact_labels=labelled, winner=state["winner_side"]))
            evidence["formation_matrix"] = initial_counts
            evidence["pairs"] = []
            for i, item in enumerate(bank):
                single = directory / f"pair_{i}.json"
                write_json(single, [item])
                evidence["pairs"].append(pair_modes(single, args.executable, args.before_executable,
                                                     directory, f"pair_{i}"))
                write_json(directory / "verification.json", evidence)
                print(f"paired three-stack battle {i + 1}/20", flush=True)
            extra = [scenario(9979500, (6, 3, 30, 41), (4, 2, 15, 42), "4v4"),
                     scenario(9979501, (6, 3, 30, 41, 48), (4, 2, 15, 42, 51), "5v5")]
            extra_path = directory / "more_stacks.json"
            write_json(extra_path, extra)
            evidence["more_stacks"] = collect(extra_path, directory / "more_stacks", executable=args.executable)
            read_export(directory / "more_stacks")
        torch.set_num_threads(2)
        torch.manual_seed(20261029)
        model, _, unexpected = build_model(RL_DIR / "ppo_fheroes2_baseline_v018.zip", 1e-4)
        assert not unexpected
        model.policy.set_training_mode(False)
        outputs = legacy_outputs(model)
        previous = np.load(RL_DIR / "runs/bc_action_export_20261029_v1/before_v018_outputs.npz")
        evidence["v018_regression"] = {k: bool(np.array_equal(v, previous[k])) for k, v in outputs.items()}
        evidence["v018_regression"]["real_observations"] = len(outputs["logits"])
        assert all(evidence["v018_regression"][k] for k in outputs)
        if args.before_executable:
            evidence["ordinary_rl_pairs"] = []
            for hero in (False, True):
                profile = environment if hero else {k: v for k, v in environment.items() if not k.startswith("FHEROES2_RL_HERO")}
                with patch.dict(os.environ, profile, clear=True):
                    for side in ("attacker", "defender"):
                        single = directory / "pair_0.json"
                        _, pair = paired_native_modes(single, args.executable, directory, f"rl_{int(hero)}_{side}",
                            before_executable=args.before_executable, side=side, model=model)
                        evidence["ordinary_rl_pairs"].append(pair)
        evidence["status"] = "complete"
    except BaseException as error:
        evidence.update(status="failed", error=repr(error))
        raise
    finally:
        write_json(directory / "verification.json", evidence)
    print(json.dumps({k: v for k, v in evidence.items() if k not in ("pairs", "ordinary_rl_pairs")},
                     ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--executable", type=Path, default=EXE)
    parser.add_argument("--before-executable", type=Path)
    args = parser.parse_args()
    if args.run_dir:
        run(args)
    else:
        print(json.dumps(offline(), indent=2))


if __name__ == "__main__":
    main()
