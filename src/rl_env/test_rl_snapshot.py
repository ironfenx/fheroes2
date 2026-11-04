"""Live snapshot/restore acceptance. Run with project .venv Python, no arguments needed.

No training, model changes or fake records. All comparisons use raw engine states.
Only top-level control-reply metadata and recursive serialization *_us timings are
excluded; units, actions, feedback, events and embedded initial states are checked.
"""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import logging
import os
from pathlib import Path
import statistics
import time

from fheroes2_env import _send_message
from test_query_teacher import without_timings
from train_curriculum import EXE, engine, heuristic_action, sha256, write_json


def clean(state):
    return without_timings({k: v for k, v in state.items()
                            if k not in ("snapshot", "teacher_query", "status", "reason")})


def digest(state):
    return hashlib.sha256(json.dumps(clean(state), sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def request(arena, message):
    assert _send_message(arena._client_sock, json.dumps(message).encode())
    state = arena._receive_state()
    assert state is not None, ("disconnected", message)
    return state


def act(arena, action):
    return request(arena, dict(type="action", action=action))


def snapshot(arena, state):
    answer = request(arena, dict(type="snapshot"))
    assert clean(answer) == clean(state), "snapshot consumed or changed decision"
    assert answer["last_action_feedback"].get("status") != "fallback"
    return answer["snapshot"]["token"]


def restore(arena, token, state):
    answer = request(arena, dict(type="restore", token=token))
    assert clean(answer) == clean(state), "restored raw state changed"
    assert answer.get("status") != "restore_failed"
    return answer


def hero_mode(enabled):
    for name in ("FHEROES2_RL_HERO", "FHEROES2_RL_HERO_POWER",
                 "FHEROES2_RL_HERO_EXTRA_SPELLS", "FHEROES2_RL_HERO_ALL_SPELLS"):
        os.environ.pop(name, None)
    if enabled:
        os.environ.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER="20",
                          FHEROES2_RL_HERO_EXTRA_SPELLS="1")


def scene(seed, monsters=(6, 3, 30, 41, 15)):
    troops = [dict(monster=m, count=100) for m in monsters]
    return dict(seed=seed, dummy=False, attacker=troops, defender=troops, group="snapshot")


def finish(arena, state, limit=2000):
    connection = arena._client_sock
    for step in range(limit):
        if state["battle_over"]:
            assert arena._client_sock is connection, "socket reopened during branch"
            return state, step
        state = act(arena, state["valid_actions"][heuristic_action(state)])
    raise AssertionError("battle did not finish")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path(__file__).parent / "runs" /
                        datetime.now().strftime("snapshot_test_%Y%m%d_%H%M%S"))
    parser.add_argument("--executable", type=Path, default=EXE)
    args = parser.parse_args()
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    logging.getLogger("fheroes2_env").setLevel(logging.ERROR)
    counts = Counter()
    evidence = []
    hero_env = {k: v for k, v in os.environ.items() if k.startswith("FHEROES2_RL_HERO")}
    try:
        # A/C: every battle MUST actually reach all three checkpoints. Each
        # chosen action is repeated, then rolled back to continue on SKIP.
        families = ((6, 3, 30, 41, 15), (48, 53, 16, 22, 24), (37, 35, 65, 20, 10))
        for number in range(50):
            hero_mode(number % 2 == 1)
            path = directory / f"a_{number:02d}.json"
            write_json(path, [scene(8390000 + number, families[number % 3])])
            with engine(path, "defender", diagnostics=True, executable=args.executable) as arena:
                state, _ = arena.reset()
                for k in range(1, 11):
                    assert not state["battle_over"], ("missing checkpoint", number, k)
                    if k in (1, 5, 10):
                        token = snapshot(arena, state)
                        action = state["valid_actions"][heuristic_action(state)]
                        first = act(arena, action)
                        restore(arena, token, state)
                        second = act(arena, action)
                        if clean(first) != clean(second):
                            write_json(directory / "divergence.json", dict(
                                battle=number, k=k, action=action, first=first, second=second))
                            raise AssertionError(("replay diverged", number, k))
                        evidence.append(dict(battle=number, hero=number % 2 == 1, k=k,
                                             action=action, result_sha256=digest(first)))
                        counts["deterministic_checkpoints"] += 1
                        restore(arena, token, state)
                    state = act(arena, dict(type="SKIP"))
                counts["defender_battles"] += 1
            if (number + 1) % 10 == 0:
                print(f"A/C: {number + 1}/50 battles, {counts['deterministic_checkpoints']} checkpoints", flush=True)

        # B: five genuinely different move destinations; arbitrary candidate
        # order, persistent B then A tokens, eight restores and eventual finish.
        hero_mode(True)
        path = directory / "branch.json"
        write_json(path, [scene(8391000, (6, 3, 30))])
        with engine(path, "defender", diagnostics=True, executable=args.executable) as arena:
            state, _ = arena.reset()
            token_a = snapshot(arena, state)
            moves = [a for a in state["valid_actions"] if a["type"] == "MOVE"][:5]
            assert len(moves) == 5
            outcomes = {}
            for order in ((0, 1, 2, 3, 4), (4, 2, 0, 3, 1), (1, 3, 4, 0, 2)):
                for index in order:
                    restore(arena, token_a, state)
                    result = act(arena, moves[index])
                    value = digest(result)
                    assert outcomes.setdefault(index, value) == value, ("branch order changed result", index)
                    counts["branch_trials"] += 1
            assert len(set(outcomes.values())) == 5, "different destinations collapsed"
            state_b = result
            token_b = snapshot(arena, state_b)
            action_b = state_b["valid_actions"][heuristic_action(state_b)]
            result_b = act(arena, action_b)
            for _ in range(8):
                restore(arena, token_a, state)
                restore(arena, token_b, state_b)
                assert clean(act(arena, action_b)) == clean(result_b)
                counts["arbitrary_token_order"] += 1
            restore(arena, token_a, state)
            terminal, steps = finish(arena, state)
            counts["finished_after_repeated_restores"] += 1
            counts["completion_steps"] += steps
            old_token = token_a
            # Tokens must expire at the next battle, including the same scene.
            fresh, _ = arena.reset()
            rejected = request(arena, dict(type="restore", token=old_token))
            assert rejected["status"] == "restore_failed" and clean(rejected) == clean(fresh)
            counts["expired_tokens"] += 1

        # D: 200 real rollbacks after advancing a candidate, distributed over
        # prefixes of 1/10/25/50/100 decisions. Measure request→validated JSON,
        # including TCP, rebuild/replay, JSON and Python strict validation.
        hero_mode(True)
        path = directory / "latency.json"
        write_json(path, [scene(8392000, (6, 3, 30))])
        latency = []
        with engine(path, "both", diagnostics=False, executable=args.executable) as arena:
            state, _ = arena.reset()
            for k in range(1, 101):
                if k in (1, 10, 25, 50, 100):
                    token = snapshot(arena, state)
                    for repeat in range(40):
                        options = state["valid_actions"]
                        action = options[repeat % min(5, len(options))]
                        act(arena, action)
                        started = time.perf_counter_ns()
                        back = request(arena, dict(type="restore", token=token))
                        elapsed = (time.perf_counter_ns() - started) / 1e6
                        assert clean(back) == clean(state)
                        latency.append(dict(depth=k, ms=elapsed))
                state = act(arena, dict(type="SKIP"))
                assert not state["battle_over"]
        values = sorted(row["ms"] for row in latency)
        median = statistics.median(values)
        p99 = values[197]  # nearest-rank P99 of exactly 200 samples
        write_json(directory / "latency.json", dict(samples=latency, median_ms=median, p99_ms=p99))
        assert len(values) == 200 and median <= 5 and p99 <= 20, (median, p99)
        print(f"D: median={median:.3f}ms P99={p99:.3f}ms", flush=True)

        # E: invalid controls do not move state or consume the query budget.
        path = directory / "compatibility.json"
        write_json(path, [scene(8393000, (6, 3, 30))])
        with engine(path, "both", diagnostics=True, executable=args.executable) as arena:
            state, _ = arena.reset()
            for bad in ({}, {"token": None}, {"token": 1}, {"token": "unknown"}):
                reply = request(arena, dict(type="restore", **bad))
                assert reply["status"] == "restore_failed" and reply["reason"]
                assert clean(reply) == clean(state)
                counts["invalid_tokens"] += 1
            first_teacher = request(arena, dict(type="query_teacher"))
            token = snapshot(arena, state)  # saves budget=1 and cached teacher commands
            request(arena, dict(type="query_teacher"))
            act(arena, dict(type="SKIP"))
            restore(arena, token, state)
            for _ in range(2):
                answer = request(arena, dict(type="query_teacher"))
                assert answer["teacher_query"] == first_teacher["teacher_query"]
                assert clean(answer) == clean(state)
            following = request(arena, dict(type="query_teacher"))
            assert following["last_action_feedback"]["status"] == "teacher_query_throttled"
            assert following["last_action_feedback"]["actual"] == dict(type="SKIP")
            restore(arena, token, state)
            following = request(arena, dict(type="nonsense"))
            assert following["last_action_feedback"]["status"] == "fallback"
            assert following["last_action_feedback"]["actual"] == dict(type="SKIP")
            counts["unknown_type_fallback"] += 1
            counts["teacher_budget_restored"] += 1

        # Replay must also reconstruct newly allocated units and the empty
        # command batches of blinded/paralyzed troops across turn boundaries.
        os.environ.update(FHEROES2_RL_HERO_ALL_SPELLS="1", FHEROES2_RL_HERO_MANA="200")
        path = directory / "spell_branches.json"
        write_json(path, [scene(8393500)])
        for spell_id in (44, 41, 14, 31, 5, 28):
            with engine(path, "both", diagnostics=True, executable=args.executable,
                        observation_schema="vt2_spell_v1") as arena:
                state, _ = arena.reset()
                cast = next(a for a in state["valid_actions"] if a.get("spell_id") == spell_id)
                token = snapshot(arena, state)
                first = [act(arena, cast)]
                for _ in range(16):
                    first.append(act(arena, dict(type="SKIP")))
                later = snapshot(arena, first[-1])
                restore(arena, token, state)
                second = [act(arena, cast)]
                for _ in range(16):
                    second.append(act(arena, dict(type="SKIP")))
                assert list(map(clean, first)) == list(map(clean, second)), ("spell prefix diverged", spell_id)
                restore(arena, later, first[-1])
                following = act(arena, dict(type="SKIP"))
                restore(arena, later, first[-1])
                assert clean(act(arena, dict(type="SKIP"))) == clean(following)
                counts["spell_mechanism_branches"] += 1
        os.environ.pop("FHEROES2_RL_HERO_ALL_SPELLS", None)
        os.environ.pop("FHEROES2_RL_HERO_MANA", None)

        # Terminal branch: restore and finish the same winning/losing action
        # nine times, keeping the actual socket. No episode aftermath may run.
        path = directory / "terminal.json"
        write_json(path, [scene(8394000, (6, 3, 30))])
        with engine(path, "defender", diagnostics=True, executable=args.executable) as arena:
            state, _ = arena.reset()
            connection = arena._client_sock
            for _ in range(2000):
                token = snapshot(arena, state)
                action = state["valid_actions"][heuristic_action(state)]
                result = act(arena, action)
                if result["battle_over"]:
                    break
                state = result
            else:
                raise AssertionError("terminal scene did not finish")
            rejected = request(arena, dict(type="restore", token="invalid-terminal-token"))
            assert rejected["status"] == "restore_failed" and clean(rejected) == clean(result)
            for _ in range(9):
                restore(arena, token, state)
                repeated = act(arena, action)
                assert clean(repeated) == clean(result) and repeated["battle_over"]
                assert arena._client_sock is connection
                counts["terminal_branch_restores"] += 1
        write_json(directory / "determinism.json", evidence)
        write_json(directory / "verification.json", dict(status="passed", counts=dict(counts),
            median_ms=median, p99_ms=p99, executable=str(args.executable.resolve()),
            executable_sha256=sha256(args.executable), training=False))
        print(json.dumps(dict(counts), ensure_ascii=False), flush=True)
    finally:
        hero_mode(False)
        os.environ.update(hero_env)


if __name__ == "__main__":
    main()
