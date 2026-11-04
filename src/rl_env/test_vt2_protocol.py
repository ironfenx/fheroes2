"""VT2 wire contract and real battle benchmark: --battles 100 [--legacy]."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import unittest

from fheroes2_env import _recv_message, _send_message
from test_integration import choose_action


class ProtocolTests(unittest.TestCase):
    def test_rejected_packet_truncates_and_closes(self):
        from fheroes2_env import Fheroes2Env
        from test_vt2_encode import fixture
        from vt2_observation import VT2ProtocolError
        for problem in ("schema_version", "unit_capacity_exceeded", "action_capacity_exceeded", "spell_capacity_exceeded"):
            env = Fheroes2Env(port=0)
            sender, receiver = socket.socketpair()
            try:
                state = fixture()
                if problem == "schema_version":
                    del state[problem]
                else:
                    state["capacity_error"] = problem
                env._client_sock = receiver
                _send_message(sender, json.dumps(state).encode())
                with self.assertRaises(VT2ProtocolError) as raised:
                    env._receive_state()
                self.assertTrue(raised.exception.truncated)
                self.assertTrue(env._episode_truncated)
                self.assertIsNone(env._client_sock)
                self.assertEqual(env._protocol_errors, 1)
            finally:
                sender.close()
                receiver.close()
                env.close()

    def test_strict_contract(self):
        from test_vt2_encode import fixture
        from vt2_observation import validate_state, VT2ProtocolError
        state = fixture()
        validate_state(state, strict=True)
        state["board_cells"].pop()
        with self.assertRaisesRegex(VT2ProtocolError, "99"):
            validate_state(state, strict=True)


def run_battles(battles=1, legacy=False, side="defender", output=None):
    exe = Path(os.environ.get("FHEROES2_EXE", Path(__file__).resolve().parents[2] / "build/Release/fheroes2.exe"))
    steps = 0
    active_seconds = 0.0
    timings = {k: [] for k in ("serialization_us", "serialization_actions_us", "serialization_paths_us")}
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        server.settimeout(60)
        child_env = os.environ.copy()
        child_env.update(FHEROES2_RL_PORT=str(server.getsockname()[1]), FHEROES2_RL_SIDE=side,
                         FHEROES2_RL_AUTO_LOOP="1", FHEROES2_RL_VERIFY_OBSERVATION="1")
        proc = subprocess.Popen([str(exe)], cwd=exe.parent, env=child_env,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for battle in range(battles):
                client, _ = server.accept()
                with client:
                    client.settimeout(30)
                    started = time.perf_counter()
                    for _ in range(5000):
                        state = _recv_message(client)
                        assert state is not None, "socket closed before terminal packet"
                        for key in timings:
                            if key in state:
                                timings[key].append(state[key])
                        if not legacy:
                            from vt2_observation import validate_state, encode_observation, action_masks
                            validate_state(state, strict=True)
                            obs = encode_observation(state)
                            assert obs.shape == (9768,)
                            assert action_masks(state).sum() == len(state["valid_actions"])
                            assert state["serialization_actions_unchanged"]
                        assert state.get("last_action_feedback", {}).get("status") not in ("fallback", "rejected"), state
                        if state.get("battle_over"):
                            assert state["valid_actions"] == []
                            assert state["winner_side"] in ("attacker", "defender", "draw")
                            assert _recv_message(client) is None, "terminal must be the final packet"
                            break
                        action = choose_action(state)
                        assert _send_message(client, json.dumps({"type": "action", "action": action}).encode())
                        steps += 1
                    else:
                        raise AssertionError("battle did not finish in 5000 steps")
                    active_seconds += time.perf_counter() - started
                if (battle + 1) % 10 == 0:
                    print(f"{battle + 1}/{battles} battles, {steps} steps", flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    result = dict(schema="vt1" if legacy else "vt2", battles=battles, steps=steps,
                  seconds=active_seconds, steps_per_second=steps / active_seconds)
    result["mean_timings_us"] = {k: sum(values) / len(values) for k, values in timings.items() if values}
    print(json.dumps(result), flush=True)
    if output:
        Path(output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--battles", type=int, default=1)
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--side", choices=("attacker", "defender", "both"), default="defender")
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.side == "both":
        args.side = "defender"
    run_battles(**vars(args))
