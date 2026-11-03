"""Check frozen-policy retention on real engine states and PPO boundaries."""
import json
import logging
from pathlib import Path
import random
import tempfile

import numpy as np
import torch
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv

from candidate_policy import migrate_independent_side_policy
from contact_pretrain import collect_dummy_retention, retain_dummy_policy, pretrain_contact, DummyRetentionLog
from train_curriculum import RL_DIR, BattleBatchMaskablePPO, Fheroes2SB3Wrapper, engine, sha256
from train_stage1 import soften_actor
from training_control import TrainingControl


def main():
    torch.set_num_threads(1)
    logging.getLogger("fheroes2_env").setLevel(logging.ERROR)
    source = RL_DIR / "ppo_fheroes2_baseline_v002.zip"
    source_hash = sha256(source)
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        control = TrainingControl(directory)
        try:
            model = BattleBatchMaskablePPO.load(source, device="cpu", learning_rate=.0003)
            migrate_independent_side_policy(model)
            soften_actor(model, .2)
            model.set_random_seed(41)
            states = torch.get_rng_state(), np.random.get_state(), random.getstate()
            data = collect_dummy_retention(source, directory, control, 910000, 8, (4, 12))
            assert torch.equal(states[0], torch.get_rng_state())
            current = np.random.get_state()
            assert states[1][0] == current[0] and np.array_equal(states[1][1], current[1]) and states[1][2:] == current[2:]
            assert states[2] == random.getstate()
            obs, masks, reference, report = data
            assert (reference[~torch.as_tensor(masks)] == 0).all()
            untouched = {name: parameter.detach().clone() for name, parameter in model.policy.named_parameters()
                         if "critic" in name or name.startswith("value_net") or "attacker" in name}
            result = retain_dummy_policy(model, data, control, np.random.default_rng(41), 80)
            assert result["after_kl"] < result["before_kl"] * .5, result
            parameters = dict(model.policy.named_parameters())
            assert all(torch.equal(previous, parameters[name]) for name, previous in untouched.items())
            with torch.no_grad():
                probabilities = model.policy.get_distribution(obs, action_masks=masks).distribution.probs
            assert (probabilities[~torch.as_tensor(masks)] == 0).all()

            warm_report, contact_data = pretrain_contact(model, source, directory, control, 41,
                updates=3, counts=(4,), balanced_contact=True, strict_contact=True,
                loss_version="candidate_value", return_data=True)
            contact_report = contact_data["report"]
            assert sha256(contact_report["pool_file"]) == contact_report["pool_sha256"]
            assert len(contact_data["better_skip"]) and len(contact_data["better_attack"])
            assert not np.intersect1d(contact_data["retention"],
                np.concatenate([contact_data["better_skip"], contact_data["better_attack"]])).size

            original_train = model.train
            def check_rollout_then_train():
                buffer = model.rollout_buffer
                observations = torch.as_tensor(buffer.observations.reshape(-1, model.observation_space.shape[0]))
                actions = torch.as_tensor(buffer.actions.flatten(), dtype=torch.long)
                with torch.no_grad():
                    _, log_probs, _ = model.policy.evaluate_actions(observations, actions,
                        action_masks=buffer.action_masks.reshape(-1, model.action_space.n))
                assert np.allclose(log_probs.numpy(), buffer.log_probs.flatten(), atol=1e-6), "Retention ran inside a PPO rollout"
                original_train()
            model.train = check_rollout_then_train

            with engine(Path(report["scenario_file"]), "defender", control, diagnostics=True) as base:
                vec = DummyVecEnv([lambda: Fheroes2SB3Wrapper(base)])
                try:
                    model.set_env(vec, force_reset=True)
                    model.battles_per_update, model.n_epochs, model.batch_size = 2, 1, 16
                    model.set_logger(configure(str(directory), []))
                    first_update = model.battle_batch_update
                    for _ in range(2):
                        callback = DummyRetentionLog(directory / "training_episodes.jsonl", 1, control, data, 2, 41,
                            contact_data=contact_data, contact_updates=2)
                        model.learn(total_timesteps=1, callback=callback, reset_num_timesteps=False)
                        callback._on_rollout_start()
                    assert [row["ppo_update"] for row in report["updates"]] == [first_update + 1, first_update + 2], report["updates"]
                    assert [row["ppo_update"] for row in contact_report["updates"]] == [first_update + 1, first_update + 2]
                    saved_report = json.loads(Path(report["report_file"]).read_text(encoding="utf-8"))
                    assert saved_report["updates"] == report["updates"]
                    assert json.loads(Path(contact_report["report_file"]).read_text(encoding="utf-8"))["updates"] == contact_report["updates"]
                finally:
                    vec.close()
                    model.train = original_train

            checkpoint = directory / "retained.zip"
            model.save(checkpoint)
            loaded = BattleBatchMaskablePPO.load(checkpoint, device="cpu")
            with torch.no_grad():
                expected = model.policy.get_distribution(obs, action_masks=masks).distribution.probs
                actual = loaded.policy.get_distribution(obs, action_masks=masks).distribution.probs
            assert torch.equal(expected, actual)
            with torch.no_grad():
                expected = model.policy.get_distribution(contact_data["obs"][:128], action_masks=contact_data["masks"][:128]).distribution.probs
                actual = loaded.policy.get_distribution(contact_data["obs"][:128], action_masks=contact_data["masks"][:128]).distribution.probs
            assert torch.equal(expected, actual)
            assert sha256(source) == source_hash
            print(f"PASS: real-state KL {result['before_kl']:.6f}->{result['after_kl']:.6f}; "
                  "RNG, source, critic, attacker, full mask, frozen contact pool, PPO log probabilities, update boundaries and reload verified")
        finally:
            control.close()


if __name__ == "__main__":
    main()
