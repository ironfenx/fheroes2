"""Protocol smoke test for rejected actions and explicit SKIP fallback."""

import json
import os
import socket
import struct
import subprocess

from test_integration import EXE, recv_message, send_message

PORT = 8081


def main():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", PORT))
    server.listen(1)
    server.settimeout(90)
    env = os.environ.copy()
    env.update({"FHEROES2_RL_PORT": str(PORT), "FHEROES2_RL_SIDE": "defender", "FHEROES2_RL_AUTO_LOOP": "1"})
    proc = subprocess.Popen([EXE], cwd=os.path.dirname(EXE), env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    client = None
    try:
        client, _ = server.accept()
        client.settimeout(30)
        state = recv_message(client)
        send_message(client, {"type": "action", "action": {"type": "MOVE", "target_cell": 999}})
        feedback_state = recv_message(client)
        feedback = feedback_state.get("last_action_feedback", {})
        assert feedback.get("status") == "fallback", feedback
        assert "reachable" in feedback.get("reason", "")
        print("PASS: illegal MOVE produced explicit fallback feedback")
    finally:
        if client is not None:
            client.close()
        server.close()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
