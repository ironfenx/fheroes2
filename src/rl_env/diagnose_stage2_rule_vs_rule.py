"""Measure inherent side bias with both armies controlled by the native Rule AI.

The observer bridge sends every state without waiting for an action, so this
diagnostic cannot alter either army.  It deliberately writes only its run
directory and never loads or updates a PPO model.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from train_curriculum import EXE, engine, sha256, write_json
from vt2_observation import action_masks, encode_observation


def scene_bank(episodes):
    if episodes < 1:
        raise ValueError("episodes must be positive")
    families = (
        ("two_swordsmen", ((6, 16), (6, 24))),
        ("swordsmen_peasants", ((6, 20), (1, 80))),
    )
    return [
        dict(seed=17500000 + family_index * 10000 + episode,
             dummy=False,
             attacker=[dict(monster=monster, count=count) for monster, count in troops],
             defender=[dict(monster=monster, count=count) for monster, count in troops],
             group=name)
        for family_index, (name, troops) in enumerate(families)
        for episode in range(episodes)
    ]


def fingerprint_state(state):
    return hashlib.sha256(encode_observation(state).tobytes()).hexdigest()


def verify_nonterminal(state):
    assert not state["battle_over"]
    assert state["valid_actions"][0]["type"] == "SKIP"
    assert int(action_masks(state).sum()) == len(state["valid_actions"])
    assert np.isfinite(encode_observation(state)).all()


def observe(scenes, directory, executable=None):
    scene_file = directory / "rule_vs_rule_scenarios.json"
    write_json(scene_file, scenes)
    rows = []
    with engine(scene_file, "observer", diagnostics=True, executable=executable) as base:
        for index, scene in enumerate(scenes, start=1):
            base._close_client()
            assert base._accept_client(), f"Rule-vs-Rule connection failed for seed {scene['seed']}"
            state = base._receive_state()
            assert state is not None and not state["battle_over"]
            initial_hash = fingerprint_state(state)
            actual_troops = [(unit["monster_id"], unit["count"]) for unit in state["battle_initial_state"]["units"]]
            expected_troops = [(troop["monster"], troop["count"]) for troop in scene["attacker"] + scene["defender"]]
            assert actual_troops == expected_troops
            actions, first_actor = Counter(), None
            for action_count in range(1, 2001):
                verify_nonterminal(state)
                actor = next(unit for unit in state["units"] if unit["uid"] == state["current_unit_uid"])
                actions[actor["side"]] += 1
                first_actor = first_actor or actor["side"]
                state = base._receive_state()
                assert state is not None, f"Rule-vs-Rule disconnected before terminal state for seed {scene['seed']}"
                if state["battle_over"]:
                    break
            else:
                raise RuntimeError(f"Rule-vs-Rule exceeded 2000 actions for seed {scene['seed']}")
            assert state["termination_reason"] == "army_defeated", state["termination_reason"]
            assert state["winner_side"] in ("attacker", "defender", "draw")
            rows.append(dict(group=scene["group"], seed=scene["seed"], winner=state["winner_side"],
                             termination_reason=state["termination_reason"], rule_actions=action_count,
                             actions_by_side=dict(actions), first_actor=first_actor,
                             initial_observation_sha256=initial_hash))
            if index % 16 == 0:
                print(f"rule_vs_rule: {index}/{len(scenes)}", flush=True)
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    return {
        group: dict(battles=len(values), winner_counts=dict(Counter(row["winner"] for row in values)),
                    attacker_win_rate=float(np.mean([row["winner"] == "attacker" for row in values])),
                    defender_win_rate=float(np.mean([row["winner"] == "defender" for row in values])),
                    mean_rule_actions=float(np.mean([row["rule_actions"] for row in values])),
                    first_actor_counts=dict(Counter(row["first_actor"] for row in values)),
                    unique_initial_observations=len({row["initial_observation_sha256"] for row in values}),
                    terminal_reasons=dict(Counter(row["termination_reason"] for row in values)))
        for group, values in groups.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--episodes-per-family", type=int, default=64)
    args = parser.parse_args()
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    scenes = scene_bank(args.episodes_per_family)
    manifest = dict(status="running", diagnostic_only=True, policy="native_rule_vs_native_rule",
                    scene_count=len(scenes), executable_sha256=sha256(EXE), weights_updated=False)
    write_json(directory / "manifest.json", manifest)
    try:
        rows = observe(scenes, directory)
        write_json(directory / "rule_vs_rule_episodes.json", rows)
        manifest.update(status="complete", summary=summarize(rows))
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        write_json(directory / "manifest.json", manifest)


if __name__ == "__main__":
    assert len(scene_bank(1)) == 2
    main()
