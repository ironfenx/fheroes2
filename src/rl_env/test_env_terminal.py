"""Gym environment integration test including the terminal reward transition."""

import os
import subprocess

from fheroes2_env import Fheroes2Env


PORT = 8082
EXE = r"C:\Users\Windows\fheroes2\build\Release\fheroes2.exe"


def main():
    child_env = os.environ.copy()
    child_env.update({"FHEROES2_RL_PORT": str(PORT), "FHEROES2_RL_SIDE": "defender", "FHEROES2_RL_AUTO_LOOP": "1"})
    proc = subprocess.Popen([EXE], cwd=os.path.dirname(EXE), env=child_env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    env = Fheroes2Env(port=PORT, agent_side="defender", accept_timeout=30, recv_timeout=30)
    try:
        state, _ = env.reset()
        terminated = truncated = False
        final_reward = 0.0
        for _ in range(1000):
            actions = state.get("valid_actions", [])
            action = next((a for a in actions if a.get("type") == "ATTACK"), None)
            action = action or next((a for a in actions if a.get("type") == "MOVE"), None)
            action = action or {"type": "SKIP"}
            state, reward, terminated, truncated, info = env.step(action)
            final_reward = reward
            if terminated or truncated:
                break
        assert terminated and not truncated, info
        assert state.get("battle_over") is True, state
        assert info.get("winner_side") == "defender", info
        assert info["reward_breakdown"]["terminal"] > 0, info
        assert final_reward > 0, final_reward
        print(f"PASS: terminal reward={final_reward:.2f}, winner={info['winner_side']}")
    finally:
        env.close()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
