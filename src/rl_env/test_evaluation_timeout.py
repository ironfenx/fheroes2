"""A stalled policy must fail one episode without losing the next result."""
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import train_curriculum as curriculum
from test_vt2_encode import fixture


class FakeEngine:
    def __init__(self):
        self.episode = -1
        self.closed = 0
        self.initial_hp = {"attacker": 1, "defender": 1}

    def reset(self):
        self.episode += 1
        self.state = fixture()
        self.state.update(battle_over=False, turn_number=1)
        self.state["valid_actions"] = [dict(type="SKIP")]
        self.state["action_features"] = self.state["action_features"][:1]
        for cell in self.state["board_cells"]:
            cell.update(blocked=False, is_moat=False, defense_condition=0, gate_passable=True)
        return self.state, {"skipped_terminal_connections": 0}

    def step(self, action):
        state = deepcopy(self.state)
        done = self.episode == 1
        state.update(battle_over=done, termination_reason="army_defeated" if done else "unknown")
        return state, 10 if done else 0, done, False, dict(
            protocol_error=False, invalid_action=False,
            last_action_feedback={"status": "executed"},
            agent_won=done, winner_side="defender" if done else None)

    def _close_client(self):
        self.closed += 1


def main():
    base = FakeEngine()

    @contextmanager
    def engine(*args, **kwargs):
        yield base

    units = fixture()["units"]
    scenes = [dict(group="equal/swordsman", seed=i,
                   attacker=[{"monster": u["monster_id"]} for u in units if u["side"] == "attacker"],
                   defender=[{"monster": u["monster_id"]} for u in units if u["side"] == "defender"])
              for i in range(2)]
    with TemporaryDirectory() as temp, patch.object(curriculum, "engine", engine):
        directory = Path(temp)
        result = curriculum.evaluate(None, scenes, directory, "test", policy="wait_attack", max_steps=2)
        assert [row["win"] for row in result["episodes"]] == [False, True]
        assert result["episodes"][0]["winner"] is None
        assert result["timeouts"] == 1 and result["protocol_errors"] == 0
        assert result["summary"]["equal/swordsman"]["timeouts"] == 1
        assert base.closed == 1
        saved = [json.loads(line) for line in (directory / "test_episodes.jsonl").read_text(encoding="utf-8").splitlines()]
        assert saved == result["episodes"]
        assert saved[1]["seed"] == 1 and saved[1]["reward"] == 10
    print("PASS: timeout loss, next episode, separate counters and incremental evidence")


if __name__ == "__main__":
    main()
