"""Read-only model audit against native Rule AI on both battle sides."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
import logging
from pathlib import Path
import time

import numpy as np
import torch

from train_curriculum import (RL_DIR, ROOT, EXE, engine, scenarios, heuristic_action,
                              write_json, sha256, BattleBatchMaskablePPO)
from training_control import TrainingControl, TrainingStopped
from vt2_observation import encode_observation, action_masks
from candidate_policy import hex_distance


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def initial_fingerprints(state, scene):
    initial = state["battle_initial_state"]
    core = {k: v for k, v in initial.items() if not k.startswith("serialization_")
            and k not in ("combat_events", "last_action_feedback")}
    layout = [{k: cell[k] for k in ("index", "blocked", "is_moat", "defense_condition", "gate_passable")}
              for cell in initial["board_cells"]]
    return dict(layout_sha256=fingerprint(layout), initial_state_sha256=fingerprint(core),
                initial_obs_sha256=hashlib.sha256(encode_observation(state).tobytes()).hexdigest(),
                scenario_sha256=fingerprint({k: scene[k] for k in ("seed", "dummy", "attacker", "defender")}))


def verify_state(state):
    assert state["serialization_actions_unchanged"], "Serialization mutated legal actions"
    obs = encode_observation(state)
    assert np.isfinite(obs).all() and (np.abs(obs) <= 1).all()
    if not state["battle_over"]:
        assert state["valid_actions"][0]["type"] == "SKIP"
        assert int(action_masks(state).sum()) == len(state["valid_actions"])


def verify_transition(before, after, action, side):
    events = after["combat_events"]
    losses = Counter()
    for event in events:
        if event["type"] == "damage":
            assert event["hp_before"] >= event["hp_after"] >= 0
            losses[event["target_uid"]] += event["hp_before"] - event["hp_after"]
    next_units = {u["uid"]: u for u in after["units"]}
    for unit in before["units"]:
        assert unit["hp_total"] - next_units[unit["uid"]]["hp_total"] == losses[unit["uid"]], "Unattributed HP change"
    if action is None:
        return
    uid = before["current_unit_uid"]
    assert before["perspective_side"] == side
    assert after["last_action_feedback"]["status"] == "executed"
    own_events = [e for e in events if e["actor_uid"] == uid]
    if action["type"] == "MOVE":
        assert any(e["type"] == "move" and e["to"] == action["target_cell"] for e in own_events)
    elif action["type"] == "SKIP":
        assert any(e["type"] == "skip" and e["has_moved"] for e in own_events)
    elif action["type"] == "ATTACK":
        assert any(e["type"] == "damage" and e["phase"] == "attack" and e["target_uid"] == action["target_uid"] for e in own_events)
        if action.get("move_cell", -1) >= 0:
            assert any(e["type"] == "move" and e["to"] == action["move_cell"] for e in own_events)


def audit(model, scenes, directory, side, policy, control, trace_limit=4):
    name = f"{side}_{policy}" + (f"_{scenes[0]['group'].split('/')[0]}" if policy == "skip" else "")
    scene_file = directory / f"{name}_scenarios.json"
    write_json(scene_file, scenes)
    rows, traces = [], []
    trace_counts = Counter()
    started = time.monotonic()
    with engine(scene_file, side, control, diagnostics=True) as base:
        for episode_index, scene in enumerate(scenes):
            control.poll(name)
            if side == "observer":
                base._close_client()
                assert base._accept_client()
                state = base._receive_state()
                assert state is not None and not state["battle_over"]
            else:
                state, info = base.reset()
                assert not info["skipped_terminal_connections"]
            initial = state["battle_initial_state"]
            assert [u["monster_id"] for u in initial["units"]] == [t["monster"] for t in scene["attacker"] + scene["defender"]]
            assert [u["count"] for u in initial["units"]] == [t["count"] for t in scene["attacker"] + scene["defender"]]
            hashes = initial_fingerprints(state, scene)
            events = list(state["combat_events"])
            snapshots, action_counts, reward_parts = [], Counter(), Counter()
            initial_hp = {s: sum(u["hp_total"] for u in initial["units"] if u["side"] == s) for s in ("attacker", "defender")}
            for step in range(2000):
                control.poll(name)
                verify_state(state)
                before = state
                action = None
                if side == "observer":
                    state = base._receive_state()
                    assert state is not None
                    r, breakdown = 0, {}
                else:
                    if policy == "skip":
                        index = 0
                    elif policy == "evade":
                        # Mechanism probe only: a fast unit avoids a slow one
                        # long enough to exercise the native no-death guard.
                        current = next(u for u in state["units"] if u["uid"] == state["current_unit_uid"])
                        enemies = [u for u in state["units"] if u["side"] != side and u["count"]]
                        distance = lambda cell: min(hex_distance(cell, u["head_cell"]) for u in enemies)
                        moves = [(i, a) for i, a in enumerate(state["valid_actions"]) if a["type"] == "MOVE"]
                        index = max(moves, key=lambda pair: distance(pair[1]["target_cell"]))[0] if moves and distance(current["head_cell"]) < 6 else 0
                    elif policy in ("heuristic", "wait_attack"):
                        index = heuristic_action(state) if policy == "heuristic" or any(a["type"] == "ATTACK" for a in state["valid_actions"]) else 0
                    else:
                        index = int(model.predict(encode_observation(state), action_masks=action_masks(state), deterministic=True)[0])
                    assert 0 <= index < len(state["valid_actions"])
                    action = state["valid_actions"][index]
                    action_counts[action["type"]] += 1
                    state, r, done, truncated, info = base.step(action)
                    assert not truncated and not info["protocol_error"]
                    breakdown = info["reward_breakdown"]
                    reward_parts.update(breakdown)
                verify_transition(before, state, action, side)
                events.extend(state["combat_events"])
                snapshots.append(dict(turn=before["turn_number"], current_uid=before["current_unit_uid"],
                                      units=before["units"], turn_order=before["turn_order"],
                                      candidates=before["valid_actions"], features=before["action_features"],
                                      selected=action, events=state["combat_events"], reward=r, reward_breakdown=breakdown))
                if state["battle_over"]:
                    verify_state(state)
                    break
            else:
                row = dict(group=scene["group"], seed=scene["seed"], termination_reason="evaluation_timeout", **hashes)
                rows.append(row)
                write_json(directory / f"{name}.json", dict(status="failed", episodes=rows))
                raise RuntimeError("Evaluation exceeded 2000 controlled transitions")
            damage = [e for e in events if e["type"] == "damage"]
            first_side = damage[0]["actor_side"] if damage else None
            winner, reason = state["winner_side"], state["termination_reason"]
            assert winner in ("attacker", "defender", "draw")
            if reason == "army_defeated":
                loser = "defender" if winner == "attacker" else "attacker"
                assert sum(u["hp_total"] for u in state["units"] if u["side"] == loser) == 0
            row = dict(group=scene["group"], seed=scene["seed"], scenario=scene, agent_side=side,
                       winner=winner, win=winner == side and reason == "army_defeated", termination_reason=reason,
                       steps=step + 1, turns=state["turn_number"], first_strike=first_side,
                       actions=dict(action_counts), reward_breakdown=dict(reward_parts),
                       damage_events=len(damage), retaliations=sum(e["phase"] == "retaliation" for e in damage),
                       remaining_hp={s: sum(u["hp_total"] for u in state["units"] if u["side"] == s) / initial_hp[s]
                                     for s in ("attacker", "defender")}, **hashes)
            rows.append(row)
            trace_kind = "rule" if side == "observer" else "win" if row["win"] else "loss"
            key = scene["group"], trace_kind
            if trace_counts[key] < trace_limit:
                traces.append(dict(episode=row, initial_state=initial, transitions=snapshots, terminal=state))
                trace_counts[key] += 1
            if (episode_index + 1) % 32 == 0:
                print(f"{name}: {episode_index + 1}/{len(scenes)}", flush=True)
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    summary = {}
    for group, episodes in groups.items():
        summary[group] = dict(battles=len(episodes), wins=sum(r["win"] for r in episodes),
                             win_rate=float(np.mean([r["win"] for r in episodes])) if side != "observer" else None,
                             winner_counts=dict(Counter(r["winner"] for r in episodes)),
                             terminal_reasons=dict(Counter(r["termination_reason"] for r in episodes)),
                             first_strike=dict(Counter(r["first_strike"] for r in episodes)),
                             unique_layouts=len({r["layout_sha256"] for r in episodes}),
                             unique_initial_states=len({r["initial_state_sha256"] for r in episodes}),
                             mean_steps=float(np.mean([r["steps"] for r in episodes])))
    result = dict(policy=policy, agent_side=side, summary=summary, episodes=rows,
                  seconds=time.monotonic() - started, protocol_errors=0, invalid_actions=0, fallbacks=0)
    write_json(directory / f"{name}.json", result)
    write_json(directory / f"{name}_traces.json", traces)
    print(f"{name}: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--per-group", type=int, default=32)
    parser.add_argument("--model", type=Path, default=RL_DIR / "ppo_fheroes2_baseline_v002.zip")
    args = parser.parse_args()
    if args.per_group < 1:
        parser.error("--per-group must be positive")
    torch.set_num_threads(1)
    logging.getLogger("fheroes2_env").setLevel(logging.ERROR)
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    model_hash = sha256(args.model)
    manifest = dict(stage=0, status="diagnosing", started=datetime.now().isoformat(),
                    source_model=str(args.model.resolve()), model_sha256=model_hash,
                    executable_sha256=sha256(EXE), git_head="f0bd586e6499bb780021d8e9810e8d5c32e53c61",
                    evaluations={}, weights_updated=False)
    control = TrainingControl(directory)
    try:
        model = BattleBatchMaskablePPO.load(args.model, device="cpu")
        scenes = scenarios(30000, args.per_group * 2, "equal", 917)
        initial_hashes = None
        for side in ("attacker", "defender", "observer"):
            for policy in (("model", "wait_attack", "heuristic") if side != "observer" else ("native_rule",)):
                result = audit(model, scenes, directory, side, policy, control)
                hashes = [r["initial_state_sha256"] for r in result["episodes"]]
                assert initial_hashes is None or hashes == initial_hashes, "True initial states differ between sides or policies"
                initial_hashes = hashes
                manifest["evaluations"][f"{side}_{policy}"] = result["summary"]
                write_json(directory / "manifest.json", manifest)
        # Explicit guard tests: the dummy must last through turn 1000; native
        # no-death protection must be reported separately from normal wins.
        for side, stage, expected in (("defender", "dummy", "dummy_turn_guard"),
                                      ("defender", "no_deaths", "rule_no_deaths_guard")):
            guard_scenes = scenarios(31000, 2, "dummy", 1) if stage == "dummy" else [
                dict(seed=31001, dummy=False, attacker=[dict(monster=1, count=1)],
                     defender=[dict(monster=6, count=20)], group="no_deaths/swordsman")]
            guard = audit(model, guard_scenes, directory, side, "skip" if stage == "dummy" else "evade", control, trace_limit=1)
            assert all(r["termination_reason"] == expected for r in guard["episodes"]), guard["summary"]
            if stage == "dummy":
                assert all(r["turns"] == 1001 for r in guard["episodes"])
            else:
                assert all(r["turns"] == 51 and r["damage_events"] == 0 and not r["win"] for r in guard["episodes"])
            manifest["evaluations"][f"guard_{stage}"] = guard["summary"]
        manifest["status"] = "passed"
    except (TrainingStopped, KeyboardInterrupt):
        manifest["status"] = "stopped"
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        manifest["model_unchanged"] = sha256(args.model) == model_hash
        assert manifest["model_unchanged"], "Diagnostic changed source model"
        manifest["finished"] = datetime.now().isoformat()
        write_json(directory / "manifest.json", manifest)
        control.close("finished" if manifest["status"] == "passed" else manifest["status"])


if __name__ == "__main__":
    main()
