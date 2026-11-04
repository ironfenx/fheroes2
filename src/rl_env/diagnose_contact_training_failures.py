"""Compare wins and losses using the saved contact-PPO decision trajectories."""
import gzip
import json
from collections import defaultdict

import numpy as np

from train_contact_ppo import ROOT, HEADS
from train_value_ppo import read
from train_curriculum import write_json


UPDATES = ("round1_attacker", "round1_defender", "round2_defender", "round2_attacker")


def episode_metrics(rows, outcome, scene):
    states = [row["state"] for row in rows]
    actions = [state["valid_actions"][row["action"]] for state, row in zip(states, rows)]
    attack_sets = [[a for a in state["valid_actions"] if a["type"] == "ATTACK"] for state in states]
    attack_feature_sets = []
    for state in states:
        valid_actions = state["valid_actions"]
        features = state["action_features"]
        assert len(features) == len(valid_actions)
        for action, feature in zip(valid_actions, features):
            assert action["type"] == feature["type"]
            for key in ("move_cell", "target_uid"):
                if key in action:
                    assert action[key] == feature[key]
        attack_feature_sets.append([feature for feature in features if feature["type"] == "ATTACK"])
    attacks = [bool(candidates) for candidates in attack_sets]
    first_attackable = next((i for i, available in enumerate(attacks) if available), None)
    first_attack = next((i for i, action in enumerate(actions) if action["type"] == "ATTACK"), None)
    own_hps, enemy_hps, moves = [], [], []
    for state, action in zip(states, actions):
        side = state["perspective_side"]
        own_hps.append(sum(u["hp_total"] for u in state["units"] if u["side"] == side))
        enemy_hps.append(sum(u["hp_total"] for u in state["units"] if u["side"] != side))
        if action["type"] == "MOVE":
            unit = next(u for u in state["units"] if u["uid"] == state["current_unit_uid"])
            moves.append((unit["uid"], unit["head_cell"], action["target_cell"]))
    backtracks = sum(moves[i][0] == moves[i - 1][0] and moves[i][2] == moves[i - 1][1]
                     for i in range(1, len(moves)))
    opportunity_count = sum(attacks)
    missed = sum(available and action["type"] != "ATTACK" for available, action in zip(attacks, actions))
    missed_rows = [(candidates, action) for candidates, action in zip(attack_feature_sets, actions)
                   if candidates and action["type"] != "ATTACK"]
    missed_damage = [max(float(a.get("expected_damage", 0)) for a in candidates)
                     for candidates, _ in missed_rows]
    missed_exchange = [max(float(a.get("expected_damage", 0))
                           - float(a.get("expected_retaliation", 0)) for a in candidates)
                       for candidates, _ in missed_rows]
    return dict(seed=scene["seed"], side=states[0]["perspective_side"], win=bool(outcome["win"]),
        decisions=len(rows), first_attackable=first_attackable,
        decisions_until_first_attack=(None if first_attackable is None or first_attack is None
                                      else first_attack - first_attackable),
        attack_opportunities=opportunity_count, chosen_attacks=sum(a["type"] == "ATTACK" for a in actions),
        missed_attack_opportunities=missed, backtracks=backtracks,
        missed_by_action={kind: sum(action["type"] == kind for _, action in missed_rows)
                          for kind in ("SKIP", "MOVE")},
        missed_attack_count=len(missed_rows), missed_attack_damage_sum=sum(missed_damage),
        missed_attack_exchange_sum=sum(missed_exchange),
        missed_attack_positive_exchange_count=sum(value >= 0 for value in missed_exchange),
        missed_attack_max_damage=float(np.mean(missed_damage)) if missed_rows else None,
        missed_attack_best_exchange=float(np.mean(missed_exchange)) if missed_rows else None,
        own_hp_change=(own_hps[-1] - own_hps[0]) if len(own_hps) > 1 else 0,
        enemy_hp_change=(enemy_hps[-1] - enemy_hps[0]) if len(enemy_hps) > 1 else 0)


def summarize(rows):
    average = lambda key: float(np.mean([r[key] for r in rows])) if rows else None
    attackable = [r for r in rows if r["attack_opportunities"]]
    missed = sum(r["missed_attack_opportunities"] for r in rows)
    opportunities = sum(r["attack_opportunities"] for r in rows)
    delays = [r["decisions_until_first_attack"] for r in rows
              if r["decisions_until_first_attack"] is not None]
    missed_rows = [r for r in rows if r["missed_attack_opportunities"]]
    return dict(battles=len(rows), win_rate=average("win"), decisions=average("decisions"),
        attackable_battles=len(attackable), attack_opportunities=opportunities,
        missed_attack_rate=missed / max(1, opportunities),
        missed_choices={kind: sum(r["missed_by_action"][kind] for r in rows) for kind in ("SKIP", "MOVE")},
        missed_attack_max_damage=(sum(r["missed_attack_damage_sum"] for r in rows)
                                  / max(1, sum(r["missed_attack_count"] for r in rows))
                                  if missed_rows else None),
        missed_attack_best_exchange=(sum(r["missed_attack_exchange_sum"] for r in rows)
                                     / max(1, sum(r["missed_attack_count"] for r in rows))
                                     if missed_rows else None),
        missed_attack_positive_exchange_rate=(sum(r["missed_attack_positive_exchange_count"] for r in rows)
            / max(1, sum(r["missed_attack_count"] for r in rows)) if missed_rows else None),
        mean_decisions_until_first_attack=float(np.mean(delays)) if delays else None,
        battles_with_backtrack=sum(r["backtracks"] > 0 for r in rows),
        mean_backtracks=average("backtracks"), mean_own_hp_change=average("own_hp_change"),
        mean_enemy_hp_change=average("enemy_hp_change"))


def main():
    result = {"scope": "512 equal-swordsman training battles per source and arm; descriptive only",
              "groups": {}, "episodes": {}}
    for head in HEADS:
        for arm in ("shared", "isolated"):
            directory = ROOT / f"{arm}{head}"
            outcomes = [json.loads(line) for line in
                        (directory / "training_episodes.jsonl").read_text(encoding="utf-8").splitlines()]
            assert len(outcomes) == 512
            cursor = 0
            all_rows = []
            for update in UPDATES:
                scenes = read(directory / f"{update}_scenarios.json")
                with gzip.open(directory / f"{update}_states.jsonl.gz", "rt", encoding="utf-8") as stream:
                    states = [json.loads(line) for line in stream]
                by_episode = defaultdict(list)
                for row in states:
                    by_episode[row["episode"]].append(row)
                assert len(by_episode) == len(scenes) == 128
                rows = outcomes[cursor:cursor + 128]
                assert len(rows) == 128
                cursor += 128
                for episode, scene in enumerate(scenes):
                    trajectory = by_episode[episode]
                    assert trajectory[0]["decision"] == 0
                    assert all(row["seed"] == scene["seed"] for row in trajectory)
                    metric = episode_metrics(trajectory, rows[episode], scene)
                    assert metric["win"] == (rows[episode]["winner"] == metric["side"])
                    all_rows.append(metric)
            assert cursor == len(outcomes)
            result["episodes"][f"{arm}{head}"] = all_rows
            for side in ("attacker", "defender"):
                for win in (False, True):
                    subset = [r for r in all_rows if r["side"] == side and r["win"] == win]
                    result["groups"][f"{arm}{head}/{side}/win={win}"] = summarize(subset)
    write_json(ROOT / "failure_diagnosis_v2.json", result)
    print(json.dumps(result["groups"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
