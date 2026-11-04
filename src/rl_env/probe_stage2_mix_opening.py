"""One-step Rule opening intervention; frozen PPO controls every later decision."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import torch

from train_curriculum import BattleBatchMaskablePPO, EXE, engine, sha256, write_json
from vt2_observation import action_masks, encode_observation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--teacher-states", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=False)
    scenes = json.loads(args.scenarios.read_text(encoding="utf-8"))
    teacher = {}
    with gzip.open(args.teacher_states, "rt", encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            state = record["state"]
            if state["perspective_side"] == "defender" and record["seed"] not in teacher:
                teacher[record["seed"]] = (state, state["valid_actions"][record["label"]])
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    baseline = {row["seed"]: row for row in baseline["battles"]}
    assert set(teacher) == {scene["seed"] for scene in scenes} == set(baseline)
    torch.set_num_threads(1)
    model = BattleBatchMaskablePPO.load(args.checkpoint, device="cpu")
    checkpoint_hash, exe_hash = sha256(args.checkpoint), sha256(EXE)
    scene_file = run / "scenarios.json"
    write_json(scene_file, scenes)
    write_json(run / "manifest.json", dict(status="running", diagnostic_only=True,
        weights_updated=False, checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=checkpoint_hash,
        executable_sha256=exe_hash, scenario_count=len(scenes), intervention="Rule first defender action; PPO thereafter"))
    rows, substitutions = [], Counter()
    try:
        with engine(scene_file, "defender", diagnostics=True) as env:
            for episode, scene in enumerate(scenes, start=1):
                state, reset_info = env.reset()
                assert not reset_info["skipped_terminal_connections"]
                rule_state, rule_action = teacher[scene["seed"]]
                physical = lambda units: [(u["uid"], u["side"], u["monster_id"], u["count"],
                                           u["hp_total"], u["head_cell"]) for u in units]
                assert physical(state["units"]) == physical(rule_state["units"])
                assert state["current_unit_uid"] == rule_state["current_unit_uid"]
                for step in range(2000):
                    mask = action_masks(state)
                    index = int(model.predict(encode_observation(state), action_masks=mask,
                                              deterministic=True)[0])
                    action = state["valid_actions"][index]
                    if step == 0:
                        assert rule_action in state["valid_actions"], (scene["seed"], rule_action)
                        substitutions["changed"] += action != rule_action
                        substitutions[f"{action['type']}->{rule_action['type']}"] += 1
                        action = rule_action
                    state, _, done, truncated, info = env.step(action)
                    assert not truncated and not info["protocol_error"]
                    assert info.get("action_was_valid", True)
                    assert info["last_action_feedback"].get("status") not in ("rejected", "fallback")
                    if done:
                        break
                else:
                    raise RuntimeError(f"battle timeout: {scene['seed']}")
                win = bool(info["agent_won"])
                ref = baseline[scene["seed"]]
                rows.append(dict(seed=scene["seed"], baseline_win=ref["win"], intervention_win=win,
                                 gain=int(win) - int(ref["win"]), steps=step + 1))
                if episode % 16 == 0:
                    print(f"{episode}/{len(scenes)} intervention battles", flush=True)
        summary = dict(battles=len(rows), wins=sum(r["intervention_win"] for r in rows),
                       win_rate=sum(r["intervention_win"] for r in rows) / len(rows),
                       baseline_wins=sum(r["baseline_win"] for r in rows),
                       paired=dict(gained=sum(r["gain"] == 1 for r in rows),
                                   lost=sum(r["gain"] == -1 for r in rows),
                                   unchanged=sum(r["gain"] == 0 for r in rows)),
                       substitutions=dict(substitutions))
        write_json(run / "manifest.json", dict(status="complete", diagnostic_only=True,
            weights_updated=False, checkpoint_sha256=checkpoint_hash, executable_sha256=exe_hash,
            summary=summary, battles=rows))
    except BaseException as error:
        write_json(run / "manifest.json", dict(status="failed", error=repr(error),
            checkpoint_sha256=checkpoint_hash, executable_sha256=exe_hash))
        raise
    assert sha256(args.checkpoint) == checkpoint_hash and sha256(EXE) == exe_hash


if __name__ == "__main__":
    main()
