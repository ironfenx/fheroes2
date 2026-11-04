"""Capture PPO defender decisions and combat exchanges on a frozen mixed-stack bank."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import torch

from train_curriculum import BattleBatchMaskablePPO, EXE, engine, sha256, write_json
from vt2_observation import action_masks, encode_observation


def compact_units(state):
    return [dict(uid=u["uid"], side=u["side"], monster=u["monster_id"], count=u["count"],
                 hp=u["hp_total"], cell=u["head_cell"], alive=not u["dead"])
            for u in state["units"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--policy-seed", type=int, default=4242)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=False)
    scenarios = [s for s in json.loads(args.scenarios.read_text(encoding="utf-8"))
                 if s["group"] == "swordsmen_peasants"]
    if not scenarios:
        raise ValueError("scenario file has no swordsmen_peasants cases")
    torch.set_num_threads(1)
    torch.manual_seed(args.policy_seed)
    model = BattleBatchMaskablePPO.load(args.checkpoint, device="cpu")
    checkpoint_hash, exe_hash = sha256(args.checkpoint), sha256(EXE)
    write_json(run / "manifest.json", dict(status="running", diagnostic_only=True,
        weights_updated=False, checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=checkpoint_hash,
        executable_sha256=exe_hash, scenario_count=len(scenarios), agent_side="defender",
        stochastic=args.stochastic, policy_seed=args.policy_seed))
    scene_file = run / "scenarios.json"
    write_json(scene_file, scenarios)
    rows, outcomes = [], defaultdict(list)
    try:
        with (run / "transitions.jsonl").open("x", encoding="utf-8") as stream:
            with engine(scene_file, "defender", diagnostics=True) as env:
                for episode, scene in enumerate(scenarios):
                    state, reset_info = env.reset()
                    assert not reset_info["skipped_terminal_connections"]
                    steps = []
                    for step in range(2000):
                        mask = action_masks(state)
                        index = int(model.predict(encode_observation(state), action_masks=mask,
                                                  deterministic=not args.stochastic)[0])
                        action = state["valid_actions"][index]
                        before_units = compact_units(state)
                        actor = next(u for u in before_units if u["uid"] == state["current_unit_uid"])
                        attack_options = [dict(target_uid=a["target_uid"], move_cell=a.get("move_cell", -1))
                                          for a in state["valid_actions"] if a["type"] == "ATTACK"]
                        attack_values = [dict(action=dict(type=a["type"], target_uid=a["target_uid"],
                                                          move_cell=a["move_cell"]),
                                               expected_damage=a.get("expected_damage", 0),
                                               expected_retaliation=a.get("expected_retaliation", 0),
                                               expected_kills=a.get("expected_kills", 0))
                                         for a in state["action_features"] if a["type"] == "ATTACK"]
                        state, reward, done, truncated, info = env.step(action)
                        assert not truncated and not info["protocol_error"]
                        assert info.get("action_was_valid", True)
                        assert info["last_action_feedback"].get("status") not in ("rejected", "fallback")
                        row = dict(seed=scene["seed"], step=step, actor=actor, action=action,
                                   attack_options=attack_options, attack_values=attack_values,
                                   chosen_value=next((v for v in attack_values
                                       if v["action"]["target_uid"] == action.get("target_uid")
                                       and v["action"]["move_cell"] == action.get("move_cell")), None),
                                   units_before=before_units,
                                   units_after=compact_units(state), events=state["combat_events"],
                                   reward=float(reward))
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                        steps.append(row)
                        if done:
                            break
                    else:
                        raise RuntimeError(f"battle timeout: {scene['seed']}")
                    win = bool(info["agent_won"])
                    outcome = dict(seed=scene["seed"], win=win, steps=len(steps), turns=state["turn_number"],
                                   remaining_units=sum(u["count"] for u in compact_units(state)
                                                       if u["side"] == "defender" and u["alive"]),
                                   actions=dict(Counter(r["action"]["type"] for r in steps)))
                    rows.append(outcome)
                    outcomes["win" if win else "loss"].append(steps)
                    if (episode + 1) % 16 == 0:
                        print(f"{episode + 1}/{len(scenarios)} defender battles", flush=True)
        summary = {}
        for result, battles in outcomes.items():
            actions = defaultdict(int)
            targets = defaultdict(int)
            exchanges = defaultdict(int)
            chosen_values, best_values = [], []
            for battle in battles:
                for record in battle:
                    actions[record["action"]["type"]] += 1
                    sides = {u["uid"]: u["side"] for u in record["units_before"]}
                    for event in record["events"]:
                        if event.get("type") == "damage":
                            target_side = sides.get(event.get("target_uid"), "unknown")
                            exchanges[f"{event.get('actor_side')}->{target_side}"] += int(event.get("hp_before", 0)) - int(event.get("hp_after", 0))
                    if record["action"]["type"] == "ATTACK":
                        chosen = record["chosen_value"]
                        chosen_values.append(chosen)
                        best_values.append(max(record["attack_values"],
                            key=lambda value: value["expected_damage"] - value["expected_retaliation"]))
                        target = next((u for u in record["units_before"]
                                       if u["uid"] == record["action"]["target_uid"]), None)
                        if target:
                            targets[str(target["monster"])] += 1
            summary[result] = dict(battles=len(battles), actions=dict(actions),
                                   attack_targets_by_monster=dict(targets),
                                   damage_counts_by_side=dict(exchanges),
                                   mean_chosen_expected_net_damage=float(sum(v["expected_damage"] - v["expected_retaliation"]
                                       for v in chosen_values) / len(chosen_values)),
                                   mean_best_available_net_damage=float(sum(v["expected_damage"] - v["expected_retaliation"]
                                       for v in best_values) / len(best_values)))
        manifest = dict(status="complete", diagnostic_only=True, weights_updated=False,
                         checkpoint_sha256=checkpoint_hash, executable_sha256=exe_hash,
                        stochastic=args.stochastic, policy_seed=args.policy_seed,
                        battles=rows, summary=summary)
        write_json(run / "manifest.json", manifest)
    except BaseException as error:
        write_json(run / "manifest.json", dict(status="failed", error=repr(error),
                    checkpoint_sha256=checkpoint_hash, executable_sha256=exe_hash))
        raise
    assert sha256(args.checkpoint) == checkpoint_hash and sha256(EXE) == exe_hash


if __name__ == "__main__":
    main()
