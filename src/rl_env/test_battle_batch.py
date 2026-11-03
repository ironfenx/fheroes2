"""Verify that policy updates are grouped by ten complete battles."""

import numpy as np
import gymnasium as gym
import torch as th
from gymnasium import spaces
from stable_baselines3.common.vec_env import DummyVecEnv

from train_ppo import BattleBatchMaskablePPO, EpisodeInfoCallback, _model_state_is_finite


class TinyBattle(gym.Env):
    observation_space = spaces.Box(-1, 1, shape=(4,), dtype=np.float32)
    action_space = spaces.Discrete(2)

    def __init__(self):
        self.turn = 0

    def action_masks(self):
        return np.ones(2, dtype=bool)

    def reset(self, *, seed=None, options=None):
        self.turn = 0
        return np.zeros(4, dtype=np.float32), {}

    def step(self, action):
        self.turn += 1
        done = self.turn == 2
        info = {
            "reward_breakdown": {"total": 1.0},
            "action_taken": "MOVE",
            "valid_action_count": 2,
            "agent_won": done,
        }
        return np.zeros(4, dtype=np.float32), 1.0, done, False, info


class VariableLengthBattle(TinyBattle):
    """Ten episodes totaling 129 samples, which used to leave a batch of one."""

    def __init__(self):
        super().__init__()
        self.episode = -1
        self.lengths = [13] * 9 + [12]

    def reset(self, *, seed=None, options=None):
        self.episode += 1
        self.turn = 0
        return np.zeros(4, dtype=np.float32), {}

    def step(self, action):
        self.turn += 1
        done = self.turn == self.lengths[self.episode % len(self.lengths)]
        info = {
            "reward_breakdown": {"total": 1.0},
            "action_taken": "MOVE",
            "valid_action_count": 2,
            "agent_won": done,
        }
        return np.zeros(4, dtype=np.float32), 1.0, done, False, info


def main():
    model = BattleBatchMaskablePPO(
        "MlpPolicy",
        DummyVecEnv([TinyBattle]),
        n_steps=2,
        batch_size=2,
        n_epochs=1,
        battles_per_update=10,
        verbose=0,
    )
    model.learn(total_timesteps=1, callback=EpisodeInfoCallback())
    assert model.num_timesteps == 20, model.num_timesteps
    assert model.battle_batch_update == 1, model.battle_batch_update

    singleton_model = BattleBatchMaskablePPO(
        "MlpPolicy",
        DummyVecEnv([VariableLengthBattle]),
        n_steps=2,
        batch_size=64,
        n_epochs=1,
        battles_per_update=10,
        verbose=0,
    )
    singleton_model.learn(total_timesteps=1)
    assert singleton_model.num_timesteps == 129, singleton_model.num_timesteps
    assert singleton_model._safe_batch_size(129, 64) == 63
    assert _model_state_is_finite(singleton_model)

    with th.no_grad():
        next(singleton_model.policy.parameters()).view(-1)[0] = float("nan")
    assert not _model_state_is_finite(singleton_model)
    print("PASS: ten-battle updates avoid singleton minibatches and NaN parameters")


if __name__ == "__main__":
    main()
