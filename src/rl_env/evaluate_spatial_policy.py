"""Frozen, same-snapshot paired evaluation; no search is used to select actions."""
import argparse
import hashlib
import json
import logging
import os
from collections import Counter
from pathlib import Path

import numpy as np

from training_resources import ResourceBudget, memory_bytes


def rollout(arena, state, model, side, budget, samples, max_steps=2000):
    from vt2_observation import encode_observation, action_masks
    trace, moves, post_moves, counts = [], [], [], Counter()
    initial = state.get("battle_initial_state", state)
    initial_ids = [u["uid"] for u in initial["units"] if u["side"] == side and u["count"] > 0]
    alive_counts = Counter()
    previous_hp = {s: sum(u["hp_total"] for u in state["units"] if u["side"] == s)
                   for s in ("attacker", "defender")}
    damage = Counter()
    first_hash = hashlib.sha256(encode_observation(state).tobytes()).hexdigest()
    for step in range(max_steps):
        if state.get("battle_over"):
            break
        obs, mask = encode_observation(state), action_masks(state)
        if len(samples) < 64:
            samples.append(obs)
        index = int(model.predict(obs, action_masks=mask, deterministic=True)[0])
        assert mask[index] and index < len(state["valid_actions"])
        action = state["valid_actions"][index]
        counts[action["type"]] += 1
        for unit in state["units"]:
            if unit["uid"] in initial_ids and unit["count"] > 0:
                alive_counts[unit["uid"]] += 1
        trace.append(dict(observation_sha256=hashlib.sha256(obs.tobytes()).hexdigest(), action=action))
        uid = state["current_unit_uid"]
        if action["type"] == "MOVE":
            cells = {cell["index"]: cell for cell in state["board_cells"]}
            moves.append(cells[action["target_cell"]]["enemy_threat_count"])
        # probe advances a frozen branch only. Restoring before each arm gives
        # identical initialization/RNG, without relying on cross-process seeds.
        state = arena.probe(action)
        feedback = state.get("last_action_feedback", {})
        assert feedback.get("status") not in ("fallback", "rejected"), feedback
        if action["type"] == "MOVE":
            moved = next((u for u in state["units"] if u["uid"] == uid and u["count"] > 0), None)
            if moved is not None:
                post_moves.append(moved["enemy_threat_count"])
        hp = {s: sum(u["hp_total"] for u in state["units"] if u["side"] == s)
              for s in ("attacker", "defender")}
        for s in hp:
            damage[s] += max(0, previous_hp[s] - hp[s])
        previous_hp = hp
        budget.poll()
    assert state.get("battle_over"), "Frozen rollout timed out; do not silently discard it"
    assert state.get("termination_reason") == "army_defeated", state.get("termination_reason")
    surviving = sum(u["uid"] in initial_ids and u["count"] > 0 for u in state["units"])
    encoded_terminal = encode_observation(state)
    return dict(win=state.get("winner_side") == side, winner=state.get("winner_side"),
                steps=len(trace), turns=state.get("turn_number"), initial_obs_sha256=first_hash,
                terminal_obs_sha256=hashlib.sha256(encoded_terminal.tobytes()).hexdigest(),
                termination_reason=state.get("termination_reason"), actions=dict(counts),
                move_destination_threat_sum=sum(moves), move_count=len(moves),
                post_transition_moved_stack_threat_sum=sum(post_moves),
                post_transition_surviving_move_count=len(post_moves),
                restricted_alive_decisions=sum(alive_counts.values()), initial_stacks=len(initial_ids),
                surviving_initial_stacks=surviving, hp_lost=dict(damage), trace=trace)


def summarize(rows):
    return dict(battles=len(rows), wins=sum(r["win"] for r in rows),
                win_rate=float(np.mean([r["win"] for r in rows])),
                mean_steps=float(np.mean([r["steps"] for r in rows])),
                mean_win_steps=float(np.mean([r["steps"] for r in rows if r["win"]])) if any(r["win"] for r in rows) else None,
                mean_loss_steps=float(np.mean([r["steps"] for r in rows if not r["win"]])) if any(not r["win"] for r in rows) else None,
                mean_turns=float(np.mean([r["turns"] for r in rows])),
                move_destination_threat_pre_action_mean=sum(r["move_destination_threat_sum"] for r in rows) / max(1, sum(r["move_count"] for r in rows)),
                post_transition_moved_stack_threat_mean=sum(r["post_transition_moved_stack_threat_sum"] for r in rows) / max(1, sum(r["post_transition_surviving_move_count"] for r in rows)),
                restricted_alive_decisions_per_initial_stack=sum(r["restricted_alive_decisions"] for r in rows) / max(1, sum(r["initial_stacks"] for r in rows)),
                surviving_initial_stacks=sum(r["surviving_initial_stacks"] for r in rows),
                actions=dict(sum((Counter(r["actions"]) for r in rows), Counter())),
                terminal_reasons=dict(Counter(r["termination_reason"] for r in rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--candidate-spatial", action="store_true", help="migrate an old source with a zero residual")
    parser.add_argument("--battles", type=int, default=120, help="per side")
    parser.add_argument("--bank-index", type=int, default=800)
    parser.add_argument("--require-identical", action="store_true")
    parser.add_argument("--max-cpus", type=int, default=8)
    parser.add_argument("--max-memory", type=memory_bytes, default="6G")
    args = parser.parse_args()
    if args.battles < 1:
        parser.error("battles must be positive")
    budget = ResourceBudget(args.max_cpus, args.max_memory, 1)
    budget.apply()
    os.environ.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER="20", FHEROES2_RL_HERO_EXTRA_SPELLS="1")
    logging.getLogger("fheroes2_env").setLevel(logging.WARNING)
    from large_candidate_policy import build_large_model
    from train_curriculum import engine, write_json, sha256, EXE
    from train_large_policy import batch
    from vt2_observation import encode_observation
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    models = dict(reference=build_large_model(args.reference),
                  candidate=build_large_model(args.candidate, spatial=args.candidate_spatial))
    for model in models.values():
        model.policy.set_training_mode(False)
    scenes = batch(args.bank_index, args.battles)
    scene_file = directory / "scenarios.json"
    write_json(scene_file, scenes)
    write_json(directory / "manifest.json", dict(arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
               source_sha256=sha256(args.reference), candidate_sha256=sha256(args.candidate),
               engine_sha256=sha256(EXE), same_process_snapshot_pairs=True, search_used=False,
               schema=9768, resource_spec=budget.spec, publication=False))
    all_rows, samples = {}, []
    evidence = dict(status="running", sides={})
    try:
        for side in ("defender", "attacker"):
            rows = {name: [] for name in models}
            with engine(scene_file, side, diagnostics=True, reward_version="melee_v2", resource_spec=budget.spec) as arena:
                arena.return_terminal_on_reset = True
                for episode, scene in enumerate(scenes):
                    state, info = arena.reset()
                    assert not info.get("skipped_terminal_connections"), info
                    assert [u["monster_id"] for u in state["units"]] == [t["monster"] for t in scene["attacker"] + scene["defender"]]
                    token = arena.snapshot() if not state.get("battle_over") else None
                    pair = {}
                    # Alternating order avoids systematically giving one arm
                    # the first probe; restore always resets the same RNG.
                    names = list(models) if episode % 2 == 0 else list(reversed(models))
                    for name in names:
                        restored = arena.restore(token) if token is not None else state
                        assert np.array_equal(encode_observation(restored), encode_observation(state))
                        row = rollout(arena, restored, models[name], side, budget, samples)
                        row.update(seed=scene["seed"], agent_side=side, episode=episode)
                        pair[name] = row
                    if args.require_identical:
                        assert pair["reference"] == pair["candidate"], (side, episode)
                    for name, row in pair.items():
                        rows[name].append(row)
                        with (directory / f"{side}_{name}.jsonl").open("a", encoding="utf-8") as stream:
                            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    if (episode + 1) % 30 == 0:
                        print(f"{side}: {episode + 1}/{len(scenes)} same-snapshot pairs", flush=True)
            all_rows[side] = rows
            summary = {name: summarize(value) for name, value in rows.items()}
            r, c = rows["reference"], rows["candidate"]
            summary["paired"] = dict(both_win=sum(a["win"] and b["win"] for a, b in zip(r, c)),
                                     reference_only=sum(a["win"] and not b["win"] for a, b in zip(r, c)),
                                     candidate_only=sum(b["win"] and not a["win"] for a, b in zip(r, c)),
                                     both_lose=sum(not a["win"] and not b["win"] for a, b in zip(r, c)),
                                     initial_hashes_equal=all(a["initial_obs_sha256"] == b["initial_obs_sha256"] for a, b in zip(r, c)),
                                     identical_traces=sum(a["trace"] == b["trace"] for a, b in zip(r, c)))
            evidence["sides"][side] = summary
            write_json(directory / "verification.json", evidence)
        evidence["combined"] = {name: summarize([row for side_rows in all_rows.values() for row in side_rows[name]]) for name in models}
        evidence.update(status="completed", protocol_errors=0, fallbacks=0)
    except BaseException as error:
        evidence.update(status="failed", error=repr(error))
        raise
    finally:
        np.savez_compressed(directory / "observations.npz", observations=np.asarray(samples, dtype=np.float32))
        write_json(directory / "resources.json", budget.samples)
        write_json(directory / "verification.json", evidence)
    print(json.dumps(evidence, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
