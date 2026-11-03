"""Regression test for terminal-only connections received during reset()."""

import json
import socket
import threading

from fheroes2_env import Fheroes2Env, _send_message
from test_vt2_encode import fixture


def _send_state(port, state):
    with socket.create_connection(("127.0.0.1", port), timeout=2) as client:
        payload = json.dumps(state).encode("utf-8")
        assert _send_message(client, payload)


def main():
    env = Fheroes2Env(port=0, accept_timeout=2, recv_timeout=2)
    port = env._server_sock.getsockname()[1]
    initial = fixture()
    terminal = fixture()
    terminal.update(battle_over=True, turn_number=51, current_unit_uid=-1,
                    valid_actions=[], action_features=[])

    def game_client():
        _send_state(port, terminal)
        _send_state(port, initial)

    client_thread = threading.Thread(target=game_client)
    client_thread.start()
    try:
        state, info = env.reset()
        assert state == initial
        assert info["skipped_terminal_connections"] == 1
        assert info["observation_phase"] == "agent_decision"
        assert info["battle_initial_state"] is None  # Never label the current state as an unavailable initial snapshot.
        assert env._protocol_errors == 0
        print("PASS: reset skipped terminal-only connection and accepted the next battle")
    finally:
        env.close()
        client_thread.join(timeout=2)
        assert not client_thread.is_alive()

    # Finite parallel batches explicitly opt into receiving zero-decision
    # terminal battles, without consuming the next scene.
    env = Fheroes2Env(port=0, accept_timeout=2, recv_timeout=2)
    env.return_terminal_on_reset = True
    port = env._server_sock.getsockname()[1]
    client_thread = threading.Thread(target=game_client)
    client_thread.start()
    try:
        state, info = env.reset()
        assert state == terminal and info["terminal_only"]
        assert info["skipped_terminal_connections"] == 0
        state, info = env.reset()
        assert state == initial and not info.get("terminal_only")
        assert info["skipped_terminal_connections"] == 0
        print("PASS: opt-in terminal-only reset preserves the following scene")
    finally:
        env.close()
        client_thread.join(timeout=2)
        assert not client_thread.is_alive()


if __name__ == "__main__":
    main()
