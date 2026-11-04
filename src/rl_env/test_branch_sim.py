"""Branch-simulation acceptance: snapshot -> probe candidates -> restore -> commit.

Run from the repository root (no required arguments):

    src/rl_env/.venv/Scripts/python.exe src/rl_env/test_branch_sim.py

The test uses the same decision-point snapshot/restore protocol as
``test_rl_snapshot.py`` but exercises the Python convenience API on the
training env: ``MeleeTrainingEnv.snapshot/restore/probe/commit``.

Acceptance:
  1. snapshot/restore leaves the raw decision state unchanged;
  2. the same snapshot + the same action always yields the same next state;
  3. different candidate actions produce different next states;
  4. after all probes, restoring the root and committing one action still
     finishes the battle normally (no protocol error / fallback).
"""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import logging
from pathlib import Path
import statistics
import time

from test_query_teacher import without_timings
from train_curriculum import EXE, engine, heuristic_action, sha256, write_json

CONTROL_KEYS = ("snapshot", "teacher_query", "status", "reason")


def clean(state):
    return without_timings({k: v for k, v in state.items() if k not in CONTROL_KEYS})


def digest(state):
    return hashlib.sha256(json.dumps(clean(state), sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def candidates(state, limit=5):
    """Distinct MOVE destinations first, then any remaining legal actions."""
    actions = state.get("valid_actions", [])
    picked, seen = [], set()
    for action in actions:
        if action.get("type") != "MOVE":
            continue
        cell = action.get("target_cell")
        if cell in seen:
            continue
        seen.add(cell)
        picked.append(action)
        if len(picked) == limit:
            return picked
    for action in actions:
        if action not in picked:
            picked.append(action)
        if len(picked) == limit:
            break
    return picked


def scene(seed):
    attacker = [dict(monster=m, count=80) for m in (6, 3, 30)]
    defender = [dict(monster=m, count=80) for m in (4, 2, 15)]
    return [dict(seed=seed, dummy=False, attacker=attacker, defender=defender,
                 group="branch_sim")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path(__file__).parent / "runs" /
                        datetime.now().strftime("branch_sim_%Y%m%d_%H%M%S"))
    parser.add_argument("--seed", type=int, default=8_400_001)
    parser.add_argument("--executable", type=Path, default=EXE)
    args = parser.parse_args()
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    logging.getLogger("fheroes2_env").setLevel(logging.ERROR)
    scene_file = directory / "scene.json"
    write_json(scene_file, scene(args.seed))

    counts = Counter()
    trials = []
    restore_us = []
    snapshot_us = []
    with engine(scene_file, "defender", diagnostics=False,
                executable=args.executable) as arena:
        state, _ = arena.reset()
        root = clean(state)

        begin = time.perf_counter()
        token = arena.snapshot()
        snapshot_us.append((time.perf_counter() - begin) * 1e6)
        assert token

        begin = time.perf_counter()
        restored = arena.restore(token)
        restore_us.append((time.perf_counter() - begin) * 1e6)
        assert clean(restored) == root, "restore changed the decision state"

        # Snapshot -> restore -> snapshot must describe the same state.
        second_token = arena.snapshot()
        assert clean(arena.restore(second_token)) == root, "second restore changed state"

        chosen = candidates(state)
        assert len(chosen) >= 3, ("not enough legal candidates", len(chosen))
        for action in chosen:
            first = arena.probe(action, token)
            second = arena.probe(action, token)
            first_hash, second_hash = digest(first), digest(second)
            assert first_hash == second_hash, ("non-deterministic branch", action)
            trials.append(dict(action=action, digest=first_hash,
                               battle_over=bool(first.get("battle_over")),
                               feedback=first.get("last_action_feedback", {}).get("status")))
            counts["deterministic_branches"] += 1
        distinct = len({trial["digest"] for trial in trials})
        assert distinct >= min(3, len(trials)), ("candidates did not diverge", distinct)

        # Invalid token must not consume the decision.
        try:
            arena.restore("not-a-real-token")
        except ValueError:
            counts["invalid_token_rejected"] += 1
        else:
            raise AssertionError("invalid snapshot token was accepted")
        assert clean(arena.restore(token)) == root, "invalid restore changed state"

        # Commit exactly one real action after all probes, then finish normally.
        committed = trials[0]["action"]
        next_state, reward, done, truncated, info = arena.commit(committed, token)
        assert not info["protocol_error"], info
        steps = 1
        while not next_state["battle_over"] and steps < 300:
            next_state, reward, done, truncated, info = arena.step(
                next_state["valid_actions"][heuristic_action(next_state)])
            assert not info["protocol_error"], info
            steps += 1
        assert next_state["battle_over"], ("battle did not finish", steps)
        counts["battle_finished"] += 1

    evidence = dict(
        executable=str(args.executable), executable_sha256=sha256(args.executable),
        scene=str(scene_file), seed=args.seed,
        root_digest=digest(root), token=token,
        candidates=chosen, trials=trials, distinct_branches=distinct,
        restore_us_median=statistics.median(restore_us),
        snapshot_us_median=statistics.median(snapshot_us),
        committed_action=committed, steps_after_commit=steps,
        counts=dict(counts), passed=True,
    )
    write_json(directory / "verification.json", evidence)
    print(json.dumps(dict(passed=True, candidates=len(chosen),
                          distinct_branches=distinct,
                          restore_us_median=round(statistics.median(restore_us), 3),
                          steps_after_commit=steps,
                          evidence=str(directory / "verification.json")),
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
