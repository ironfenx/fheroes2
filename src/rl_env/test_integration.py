"""End-to-end protocol test for one AUTO_LOOP battle."""

import json
import os
import socket
import struct
import subprocess

PORT = 8080
EXE = r"C:\Users\Windows\fheroes2\build\Release\fheroes2.exe"


def recv_message(sock):
    prefix = sock.recv(4)
    if len(prefix) != 4:
        raise RuntimeError("socket closed before a complete message prefix")
    length = struct.unpack(">I", prefix)[0]
    payload = b""
    while len(payload) < length:
        chunk = sock.recv(length - len(payload))
        if not chunk:
            raise RuntimeError("socket closed before a complete message payload")
        payload += chunk
    return json.loads(payload.decode("utf-8"))


def send_message(sock, payload):
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    sock.sendall(struct.pack(">I", len(raw)) + raw)


def choose_action(state):
    actions = state.get("valid_actions", [])
    if not actions:
        return {"type": "SKIP"}
    for action_type in ("ATTACK", "MOVE", "SKIP"):
        for action in actions:
            if action.get("type") == action_type:
                return action
    return actions[0]


def main():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", PORT))
    server.listen(1)
    server.settimeout(90)

    env = os.environ.copy()
    env["FHEROES2_RL_PORT"] = str(PORT)
    env["FHEROES2_RL_SIDE"] = "defender"
    env["FHEROES2_RL_AUTO_LOOP"] = "1"
    proc = subprocess.Popen([EXE], cwd=os.path.dirname(EXE), env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    client = None
    terminal = None
    steps = 0
    try:
        client, _ = server.accept()
        client.settimeout(30)
        while steps < 5000:
            state = recv_message(client)
            steps += 1
            if state.get("battle_over"):
                terminal = state
                break
            send_message(client, {"type": "action", "action": choose_action(state)})
        if terminal is None:
            raise AssertionError(f"no terminal packet after {steps} state messages")
        assert terminal.get("battle_over") is True
        assert terminal.get("winner_side") in {"attacker", "defender", "draw"}
        assert terminal.get("valid_actions") == []
        print(f"PASS: terminal state received after {steps} steps; winner={terminal['winner_side']}")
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
