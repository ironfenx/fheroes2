"""Live, read-only teacher-query acceptance probe (no training / no env API changes).

Run: .venv/Scripts/python.exe test_query_teacher.py --run-dir runs/<new-directory>
"""
import argparse
from collections import Counter
import hashlib
import json
import logging
import os
from pathlib import Path

from fheroes2_env import _send_message
from train_curriculum import EXE, engine, heuristic_action, sha256, write_json
from vt2_observation import encode_observation


def fingerprint(state):
    obs = encode_observation(state)
    assert obs.shape == (9768,)
    return hashlib.sha256(obs.tobytes()).hexdigest()


def without_timings(value):
    if isinstance(value, dict):
        return {k: without_timings(v) for k, v in value.items() if not k.endswith("_us")}
    if isinstance(value, list):
        return [without_timings(v) for v in value]
    return value


def query(base, state):
    # Deliberately send the raw control request, not an action or an env step.
    assert _send_message(base._client_sock, b'{"type":"query_teacher"}')
    reply = base._receive_state()
    assert reply is not None
    answer = reply.get("teacher_query", {})
    assert answer.get("status") == "teacher_query", reply
    assert answer.get("commands"), answer
    assert fingerprint(reply) == fingerprint(state), "observation changed"
    assert {k: v for k, v in reply.items() if k != "teacher_query"} == {
        k: v for k, v in state.items() if k != "teacher_query"
    }, "raw decision state changed"
    for command in answer["commands"]:
        kind, args = command["type"], command["parameters"]
        assert isinstance(kind, int) and all(isinstance(p, int) for p in args)
        if kind in (0, 1, 8):
            assert args[0] == state["current_unit_uid"]
            assert len(args) == {0: 2, 1: 5, 8: 1}[kind]
        if kind == 2:
            assert len(args) in (2, 3)
    return reply


def teacher_action(state, commands):
    """Exact field mapping only; absent legacy spell labels stay absent."""
    command = next((c for c in commands if c["type"] != 3), None)
    if command is None:
        return None
    kind, args = command["type"], command["parameters"]
    if kind == 0:
        desired = dict(type="MOVE", target_cell=args[1])
    elif kind == 1:
        desired = dict(type="ATTACK", target_uid=args[1], move_cell=args[2])
    elif kind == 2:
        desired = dict(type="SPELLCAST", spell_id=args[0], target_cell=args[1])
        if len(args) == 3:
            desired["destination_cell"] = args[2]
    elif kind == 8:
        desired = dict(type="SKIP")
    else:
        return None
    return next((a for a in state["valid_actions"]
                 if all(a.get(k) == v for k, v in desired.items())), None)


def observer_states(path, executable):
    rows = {}
    with engine(path, "observer", teacher=True, diagnostics=True, executable=executable) as base:
        assert base._accept_client()
        for _ in range(2000):
            state = base._receive_state()
            assert state is not None
            if state["battle_over"]:
                return rows
            rows[fingerprint(state)] = state["teacher_commands"]
    raise AssertionError("observer did not terminate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--executable", type=Path, default=EXE)
    args = parser.parse_args()
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    logging.getLogger("fheroes2_env").setLevel(logging.ERROR)
    for key in ("FHEROES2_RL_HERO_ALL_SPELLS",):
        os.environ.pop(key, None)
    os.environ.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER="20",
                      FHEROES2_RL_HERO_EXTRA_SPELLS="1")
    scenes = [dict(seed=9971000 + i, dummy=False,
                   attacker=[dict(monster=m, count=10) for m in (6, 3, 30)],
                   defender=[dict(monster=m, count=10) for m in (4, 2, 15)], group="probe")
              for i in range(4)]
    counts = Counter()
    evidence = []
    for i, scene in enumerate(scenes):
        path = directory / f"scene_{i}.json"
        write_json(path, [scene])
        reference = observer_states(path, args.executable)
        # All three control-side modes, every step queried, at most 40 steps per scene.
        for side in ("defender", "attacker", "both"):
            with engine(path, side, diagnostics=True, executable=args.executable) as base:
                state, _ = base.reset()
                for step in range(40):
                    before = fingerprint(state)
                    state = query(base, state)
                    commands = state["teacher_query"]["commands"]
                    counts["queries"] += 1
                    if before in reference:
                        assert commands == reference[before], (side, scene, commands, reference[before])
                        counts["observer_matches"] += 1
                        counts.update(f"matched_command_{c['type']}" for c in commands)
                    # Follow exactly represented teacher choices to cover later aligned states.
                    action = teacher_action(state, commands)
                    if action is None:
                        action = state["valid_actions"][heuristic_action(state)]
                    evidence.append(dict(seed=scene["seed"], side=side, step=step,
                                         fingerprint=before, commands=commands,
                                         observer_aligned=before in reference))
                    state, _, done, truncated, info = base.step(action)
                    assert not truncated and not info.get("protocol_error"), info
                    assert info["last_action_feedback"].get("status") != "fallback", info
                    assert "teacher_query" not in state, "query metadata leaked into next decision"
                    if done:
                        counts["completed_battles"] += 1
                        break
                counts["stress_battles"] += 1
        # Query-free and queried executions must have identical entire future trajectories.
        traces = []
        for queried in (False, True):
            for attempt in range(20):
                trace = []
                with engine(path, "both", diagnostics=True, executable=args.executable) as base:
                    state, _ = base.reset()
                    # Hero startup currently has two morale variants, before any query.
                    # Pair on identical initial state, never waive a later mismatch.
                    if queried and fingerprint(state) != fingerprint(traces[0][0]):
                        counts["startup_state_mismatches"] += 1
                        continue
                    for step in range(40):
                        trace.append(without_timings(state))
                        if state["battle_over"]:
                            break
                        if queried:
                            answer = query(base, state)
                            if step == 0:
                                assert query(base, answer)["teacher_query"] == answer["teacher_query"]
                                assert query(base, answer)["teacher_query"] == answer["teacher_query"]
                        action = state["valid_actions"][heuristic_action(state)]
                        state, _, _, truncated, info = base.step(action)
                        assert not truncated, info
                traces.append(trace)
                break
            else:
                raise AssertionError("could not pair identical initial hero state")
        write_json(directory / f"trajectories_{i}.json", traces)
        assert traces[0] == traces[1], f"query changed gameplay/RNG for seed {scene['seed']}"
        counts["identical_trajectory_pairs"] += 1
        # Fourth query consumes precisely one SKIP, exposes throttle feedback, then resets budget.
        with engine(path, "both", diagnostics=True, executable=args.executable) as base:
            state, _ = base.reset()
            for _ in range(3):
                state = query(base, state)
            assert _send_message(base._client_sock, b'{"type":"query_teacher"}')
            following = base._receive_state()
            assert following["last_action_feedback"]["status"] == "teacher_query_throttled", following
            assert following["last_action_feedback"]["actual"] == {"type": "SKIP"}
            if not following["battle_over"]:
                query(base, following)
        counts["throttle_checks"] += 1
    # Cross the native 50-turn no-deaths guard. A query must not advance the
    # singleton's counters or let its direct Result writes end this RL battle.
    os.environ.pop("FHEROES2_RL_HERO", None)
    path = directory / "no_deaths_guard.json"
    write_json(path, [dict(seed=9972000, dummy=False,
                           attacker=[dict(monster=1, count=12)],
                           defender=[dict(monster=1, count=12)], group="guard")])
    traces = []
    for queried in (False, True):
        trace = []
        with engine(path, "both", diagnostics=True, executable=args.executable) as base:
            state, _ = base.reset()
            for _ in range(120):
                trace.append(without_timings(state))
                assert not state["battle_over"], "teacher query applied native no-deaths result"
                if queried:
                    query(base, state)
                    counts["no_deaths_guard_queries"] += 1
                state, _, done, truncated, info = base.step({"type": "SKIP"})
                assert not done and not truncated, info
        traces.append(trace)
    assert traces[0] == traces[1], "query altered long no-damage battle"
    assert traces[0][-1]["turn_number"] >= 60
    counts["identical_trajectory_pairs"] += 1
    write_json(directory / "guard_trajectories.json", traces)
    assert counts["observer_matches"] >= 12, counts
    for kind in (0, 1, 2):
        assert counts[f"matched_command_{kind}"] > 0, counts
    write_json(directory / "queries.json", evidence)
    write_json(directory / "verification.json", dict(status="passed", counts=dict(counts),
               executable=str(args.executable.resolve()), executable_sha256=sha256(args.executable),
               training=False, observation_dim=9768))
    print(json.dumps(dict(counts), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
