"""Verify contact PPO traces and stored complete-battle rollout targets."""
import gzip
import json
from pathlib import Path

import numpy as np

from train_contact_ppo import ROOT, HEADS
from train_value_ppo import read
from train_curriculum import sha256
from vt2_observation import action_masks, encode_observation


def audit_update(directory, update):
    name = f"round{update['round']}_{update['side']}"
    trace_path = directory / f"{name}_states.jsonl.gz"
    bank = read(directory / f"{name}_scenarios.json")
    with gzip.open(trace_path, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    rollout = dict(np.load(directory / f"{name}_rollout.npz"))
    count = len(rows)
    assert count == update["states"] == rollout["observations"].shape[0]
    assert len(bank) == update["battles"] == 128
    assert rollout["actions"].reshape(-1).shape == (count,)
    assert rollout["action_masks"].shape == (count, 256)
    assert all(np.isfinite(rollout[key]).all() for key in
               ("observations", "rewards", "returns", "values", "log_probs", "advantages"))

    episodes = {}
    for index, row in enumerate(rows):
        state = row["state"]
        episode = row["episode"]
        assert episode == len(episodes) or episode in episodes
        expected_obs = encode_observation(state)
        expected_mask = action_masks(state)
        action = row["action"]
        assert np.array_equal(rollout["observations"][index], expected_obs)
        assert np.array_equal(rollout["action_masks"][index], expected_mask)
        assert action == int(rollout["actions"][index, 0])
        assert 0 <= action < len(state["valid_actions"]) and expected_mask[action]
        assert row["feedback"]["status"] == "executed" and not row["truncated"]
        assert bool(rollout["episode_starts"][index, 0]) == (episode not in episodes)
        entry = episodes.setdefault(episode, {"indices": [], "seed": row["seed"], "terminal": None})
        assert entry["seed"] == row["seed"]
        entry["indices"].append(index)
        if row["done"]:
            assert entry["terminal"] is None and row["termination_reason"] == "army_defeated"
            entry["terminal"] = index
        else:
            assert row["termination_reason"] is None and row["reward"] == 0

    assert len(episodes) == 128
    for episode, entry in episodes.items():
        indices = entry["indices"]
        assert indices == list(range(indices[0], indices[-1] + 1))
        assert entry["terminal"] == indices[-1]
        assert rows[indices[-1]]["done"]
        assert entry["seed"] == bank[episode]["seed"]
        outcome = rows[indices[-1]]["reward"]
        assert outcome in (-1, 1)
        expected_returns = np.zeros(len(indices), dtype=np.float64)
        running_advantage = 0.0
        for offset in range(len(indices) - 1, -1, -1):
            i = indices[offset]
            next_value = 0.0 if offset == len(indices) - 1 else float(rollout["values"][indices[offset + 1], 0])
            delta = float(rollout["rewards"][i, 0]) + .99 * next_value - float(rollout["values"][i, 0])
            running_advantage = delta + .99 * .95 * running_advantage
            expected_returns[offset] = running_advantage + float(rollout["values"][i, 0])
        actual = rollout["returns"][indices, 0]
        np.testing.assert_allclose(actual, expected_returns, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(rollout["advantages"][indices, 0],
                                  actual - rollout["values"][indices, 0], rtol=1e-5, atol=1e-6)
        assert np.isclose(actual[-1], outcome, rtol=1e-5, atol=1e-6)
    return dict(update=name, battles=len(episodes), states=count,
                wins=sum(bool(rows[e["terminal"]]["reward"] > 0) for e in episodes.values()))


def main():
    manifest = read(ROOT / "manifest.json")
    assert manifest["status"] == "complete" and manifest["inputs_unchanged"]
    posthoc = read(ROOT / "posthoc_validation.json")
    for path, digest in manifest["inputs_sha256"].items():
        actual = sha256(Path(path))
        if actual != digest:
            assert path in posthoc and actual == posthoc[path]["after_sha256"], path
    updates = []
    for head in HEADS:
        for arm in ("shared", "isolated"):
            directory = ROOT / f"{arm}{head}"
            records = read(directory / "updates.json")
            assert len(records) == 4 and sum(r["battles"] for r in records) == 512
            updates.extend(audit_update(directory, record) for record in records)
    print(json.dumps(dict(updates=updates, audited_battles=sum(x["battles"] for x in updates)),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
