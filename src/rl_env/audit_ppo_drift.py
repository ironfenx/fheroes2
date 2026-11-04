"""Compare checkpoint probabilities on identical live states, without labels or updates."""
import argparse
from collections import defaultdict
import json
import logging
from pathlib import Path

import numpy as np
import torch

from candidate_policy import route_distances
from train_curriculum import EXE, BattleBatchMaskablePPO, engine, sha256, write_json
from train_stage1 import validation_bank
from vt2_observation import (ACTION_OFFSET, BOARD_OFFSET, GLOBAL_OFFSET, RELATION_OFFSET,
                            UNIT_FEATURES, action_masks, encode_observation)


def movement_progress(obs, actions):
    """Diagnostic path change only; never used to select or train actions."""
    units = obs[:GLOBAL_OFFSET].reshape(40, UNIT_FEATURES)
    current = units[units[:, 3] > 0]
    assert len(current) == 1
    cell = int(round(float(current[0, 10]) * 99)) - 1
    board = obs[BOARD_OFFSET:RELATION_OFFSET].reshape(1, 8, 99)
    distances = route_distances(board, np.array([cell]))[0]
    if distances[cell] == 99:
        return None
    features = obs[ACTION_OFFSET:].reshape(256, 16)
    progress = np.zeros(len(actions))
    for index, action in enumerate(actions):
        if action['type'] == 'MOVE':
            target = int(round(float(features[index, 8]) * 99)) - 1
            assert 0 <= target < 99
            progress[index] = distances[cell] - distances[target]
    return progress


def distribution(model, state):
    obs, mask = encode_observation(state), action_masks(state)
    tensor, _ = model.policy.obs_to_tensor(obs)
    with torch.no_grad():
        p = model.policy.get_distribution(tensor, action_masks=mask).distribution.probs[0].cpu().numpy()
    assert np.isfinite(p).all() and np.isclose(p.sum(), 1) and not p[~mask].any()
    return p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True,
                        help="First checkpoint supplies the reference rollout actions")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--per-group", type=int, default=8)
    parser.add_argument("--seed-start", type=int, default=81000)
    parser.add_argument("--rollout-checkpoint", type=int, default=0,
                        help="Which frozen checkpoint supplies the live trajectory; all models see each same state")
    parser.add_argument("--capture-steps", nargs="*", type=int, default=[],
                        help="Save selected actual states for read-only input sensitivity checks")
    args = parser.parse_args()
    if args.per_group < 1:
        parser.error("per-group must be positive")
    if not 0 <= args.rollout_checkpoint < len(args.checkpoints):
        parser.error("rollout-checkpoint must index checkpoints")
    args.run_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    logging.getLogger("fheroes2_env").setLevel(logging.ERROR)
    auditor_hash = sha256(Path(__file__))
    hashes = [sha256(p) for p in args.checkpoints]
    engine_hash = sha256(EXE)
    models = [BattleBatchMaskablePPO.load(p, device="cpu") for p in args.checkpoints]
    rows, battles = [], []
    with (args.run_dir / "states.jsonl").open("x", encoding="utf-8") as stream:
        for side in ("attacker", "defender"):
            scenes = validation_bank(side, args.per_group, seed_start=args.seed_start)
            scenes = [s for s in scenes if s["group"].startswith("dummy/") or s["group"] == "equal/swordsman"]
            file = args.run_dir / f"{side}_scenarios.json"
            write_json(file, scenes)
            with engine(file, side, diagnostics=True) as env:
                for scene in scenes:
                    state, info = env.reset()
                    assert not info["skipped_terminal_connections"]
                    for step in range(2000):
                        if step in args.capture_steps:
                            write_json(args.run_dir / f'{side}_{scene["seed"]}_step{step}_state.json', state)
                        probabilities = [distribution(model, state) for model in models]
                        progress = movement_progress(encode_observation(state), state['valid_actions'])
                        current = next(u for u in state['units'] if u['uid'] == state['current_unit_uid'])
                        for index, p in enumerate(probabilities):
                            actions = state["valid_actions"]
                            best = int(p.argmax())
                            positive = p[p > 0]
                            row = dict(side=side, group=scene["group"], seed=scene["seed"], step=step,
                                       checkpoint=index, contact=any(a["type"] == "ATTACK" for a in actions),
                                       turn_number=state['turn_number'], current_cell=current['head_cell'],
                                       argmax_action=actions[best],
                                       argmax_type=actions[best]["type"],
                                       argmax_changed=best != int(probabilities[0].argmax()),
                                       max_probability=float(p[best]), entropy=float(-(positive * np.log(positive)).sum()),
                                       probability_l1=float(np.abs(p - probabilities[0]).sum()),
                                       route_reachable=progress is not None,
                                       argmax_move_progress=float(progress[best]) if progress is not None and actions[best]['type'] == 'MOVE' else None,
                                       forward_move_mass=float(p[:len(actions)][progress > 0].sum()) if progress is not None else None,
                                       family_mass={kind: float(sum(p[i] for i, a in enumerate(actions) if a["type"] == kind))
                                                    for kind in ("SKIP", "MOVE", "ATTACK")})
                            rows.append(row)
                            stream.write(json.dumps(row) + "\n")
                        state, _, done, truncated, info = env.step(state["valid_actions"][int(probabilities[args.rollout_checkpoint].argmax())])
                        assert not truncated and not info["protocol_error"] and info.get("action_was_valid", True)
                        assert info["last_action_feedback"].get("status") not in ("fallback", "rejected")
                        if done:
                            assert info['termination_reason'] == 'army_defeated', info
                            battles.append(dict(side=side, group=scene['group'], seed=scene['seed'],
                                steps=step + 1, winner=state['winner_side'],
                                termination_reason=info['termination_reason']))
                            break
                    else:
                        raise RuntimeError("Reference rollout failed to terminate")
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["checkpoint"], row["group"], row["contact"])].append(row)
    summaries = []
    for (index, group, contact), states in sorted(grouped.items()):
        summaries.append(dict(checkpoint=index, group=group, contact=contact, states=len(states),
                              argmax_change_rate=float(np.mean([s["argmax_changed"] for s in states])),
                              entropy=float(np.mean([s["entropy"] for s in states])),
                              probability_l1=float(np.mean([s["probability_l1"] for s in states])),
                              forward_move_mass=float(np.mean([s['forward_move_mass'] for s in states if s['route_reachable']])) if any(s['route_reachable'] for s in states) else None,
                              chosen_forward_moves=sum(s['argmax_move_progress'] is not None and s['argmax_move_progress'] > 0 for s in states),
                              chosen_nonforward_moves=sum(s['argmax_move_progress'] is not None and s['argmax_move_progress'] <= 0 for s in states),
                              family_mass={kind: float(np.mean([s["family_mass"][kind] for s in states]))
                                           for kind in ("SKIP", "MOVE", "ATTACK")}))
    assert hashes == [sha256(p) for p in args.checkpoints]
    assert sha256(EXE) == engine_hash
    assert sha256(Path(__file__)) == auditor_hash
    write_json(args.run_dir / "summary.json", dict(
        checkpoints=[dict(path=str(p.resolve()), sha256=h) for p, h in zip(args.checkpoints, hashes)],
        weights_unchanged=True, engine_unchanged=True, executable_sha256=engine_hash,
        auditor_sha256=auditor_hash,
        seed_start=args.seed_start, per_group=args.per_group,
        rollout_checkpoint=args.rollout_checkpoint, reference_state_distribution_only=True,
        battles=battles, capture_steps=args.capture_steps,
        limitation='Frozen common-state comparison, not causal action values. Route change is measured only for narrow walking units; no training or action filtering.',
        summaries=summaries))
    print(f"Audited {len(rows) // len(models)} identical states; weights unchanged; {args.run_dir}")


if __name__ == "__main__":
    main()
