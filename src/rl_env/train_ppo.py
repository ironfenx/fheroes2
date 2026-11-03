#!/usr/bin/env python
"""
PPO Training Script for fheroes2 RL Environment
=================================================

This script trains a PPO agent on the fheroes2 battle environment using
stable-baselines3. It includes a wrapper that converts the JSON-based
state/action protocol into SB3-compatible Box observations and Discrete
actions.

Architecture:
    Fheroes2Env (JSON dict, TCP socket)
        ↓
    Fheroes2SB3Wrapper (Box observation, Discrete action)
        ↓
    PPO (stable-baselines3)

Observation encoding (VT2, 9768-dim float32 vector):
    40 x 96 units, 48 globals, 99 x 8 board channels,
    40 x 12 relations, 128 x 4 spells, 256 x 16 candidate actions.
    See vt2_observation.py for named feature indices and offsets.

Action encoding:
    Discrete(256) — index into valid_actions list.
    Out-of-range indices map to SKIP (always valid, index 0).

Usage:
    1. Run this script (or click Desktop\\启动RL训练.cmd):
           python train_ppo.py
       The menu shows left/right roles: user vs RL, rule AI vs RL,
       RL self-play, and one-time-configured Battle Only dummy training.
       After selecting the battle mode, choose whether to overwrite an
       inherited model, keep it and create a new version, or start fresh.
    2. Monitor training with Desktop\\启动训练监控.cmd or:
           tensorboard --logdir ./ppo_fheroes2_tensorboard_zh/

Each PPO step is one RL action. A battle is logged and flushed at its terminal
state; the policy and state-space metrics are updated every ten battles.
"""

import argparse
import copy
import glob
import json
import logging
import os
import random
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch as th

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    import gym
    from gym import spaces

from stable_baselines3 import PPO
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks, is_masking_supported
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import KVWriter, Logger, TensorBoardOutputFormat
from stable_baselines3.common.utils import configure_logger, obs_as_tensor
from stable_baselines3.common.vec_env import DummyVecEnv

from fheroes2_env import Fheroes2Env
from training_control import TrainingControl, TrainingStopped
from vt2_observation import (OBS_SCHEMA, OBS_DIM, MAX_UNITS, UNIT_FEATURES, GLOBAL_FEATURES,
    BOARD_CELLS, BOARD_CHANNELS, RELATION_FEATURES, MAX_SPELL_IDS, SPELL_FEATURES, MAX_ACTIONS,
    ACTION_FEATURES, encode_observation, action_masks, VT2ProtocolError)


# ===========================================================================
# Logging
# ===========================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)-20s] %(levelname)-5s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_ppo")


TENSORBOARD_TAGS_ZH = {
    "episode/reward": "局统计/总奖励",
    "episode/length": "局统计/智能体行动步数",
    "episode/index": "局统计/编号",
    "episode/time_seconds": "局统计/用时_秒",
    "episode/win": "局统计/是否胜利",
    "episode/win_rate_100": "局统计/最近100局胜率",
    "reward/hp_efficiency": "奖励分量/生命值效率",
    "reward/kill_value": "奖励分量/击杀价值",
    "reward/position_value": "奖励分量/位置价值",
    "reward/threat_management": "奖励分量/威胁管理",
    "reward/action_quality": "奖励分量/动作质量",
    "reward/terminal": "奖励分量/终局奖励",
    "reward/total": "奖励分量/总和",
    "reward/hp_diff": "奖励分量/生命值差",
    "reward/kill_bonus": "奖励分量/击杀奖励",
    "reward/time_penalty": "奖励分量/时间惩罚",
    "actions/skip_rate": "动作统计/跳过率",
    "actions/invalid_rate": "动作统计/非法动作率",
    "actions/fallback_rate": "动作统计/回退率",
    "actions/valid_count_mean": "动作统计/平均合法动作数",
    "actions/attack_rate": "动作统计/攻击率",
    "actions/move_rate": "动作统计/移动率",
    "protocol/error_count": "通信协议/异常次数",
    "protocol/actions_dropped": "候选动作预算/平均省略动作数",
    "protocol/spell_actions_dropped": "候选动作预算/平均省略法术动作数",
    "protocol/spell_actions_truncated": "候选动作预算/法术动作截断率",
    "actions/spellcast_rate": "动作统计/施法率",
    "actions/retreat_rate": "动作统计/撤退率",
    "actions/surrender_rate": "动作统计/投降率",
    "state/observation_dim": "状态空间/观测维度",
    "state/action_space_dim": "状态空间/动作维度",
    "state/valid_actions_mean": "状态空间/平均合法动作数",
    "rollout/ep_rew_mean": "采样统计/平均局奖励",
    "rollout/ep_len_mean": "采样统计/平均局步数",
    "rollout/success_rate": "采样统计/成功率",
    "time/fps": "训练性能/每秒步数",
    "train/approx_kl": "训练指标/近似相对熵",
    "train/clip_fraction": "训练指标/裁剪比例",
    "train/clip_range": "训练指标/裁剪范围",
    "train/clip_range_vf": "训练指标/价值函数裁剪范围",
    "train/entropy_loss": "训练指标/熵损失",
    "train/explained_variance": "训练指标/解释方差",
    "train/learning_rate": "训练指标/学习率",
    "train/loss": "训练指标/总损失",
    "train/n_updates": "训练指标/参数更新次数",
    "train/battle_batch_update": "训练指标/每十局参数更新次数",
    "train/policy_gradient_loss": "训练指标/策略梯度损失",
    "train/std": "训练指标/动作标准差",
    "train/value_loss": "训练指标/价值函数损失",
    "train/approach_samples": "接敌更新/合格决策数",
    "train/approach_fraction": "接敌更新/合格决策占比",
    "train/approach_categorical_kl": "接敌更新/完整动作分布相对熵",
    "train/raw_gradient_norm_mean": "训练指标/裁剪前梯度范数均值",
    "train/clipped_gradient_norm_mean": "训练指标/裁剪后梯度范数均值",
    "train/clipped_gradient_norm_max": "训练指标/裁剪后梯度范数最大值",
    "train/parameter_delta_l2": "训练指标/参数变化范数",
    "train/scorer_delta_l2": "训练指标/动作评分网络参数变化",
    "train/context_net_delta_l2": "训练指标/全局网络参数变化",
    "train/unit_encoder_delta_l2": "训练指标/单位编码网络参数变化",
    "train/optimizer_steps": "训练指标/优化器步数",
    "train/samples": "训练指标/有效决策样本数",
    "train/padding_removed": "训练指标/剔除等待样本数",
    "train/zero_decision_removed": "训练指标/剔除零行动战斗占位数",
}


def translate_tensorboard_tag(tag: str) -> str:
    return TENSORBOARD_TAGS_ZH.get(tag, tag)


class ChineseTensorBoardOutput(KVWriter):
    """Translate TensorBoard tags while leaving console logging unchanged."""

    def __init__(self, output: TensorBoardOutputFormat):
        self.output = output

    def write(self, key_values, key_excluded, step=0):
        translated_values = {translate_tensorboard_tag(key): value for key, value in key_values.items()}
        translated_excluded = {translate_tensorboard_tag(key): value for key, value in key_excluded.items()}
        self.output.write(translated_values, translated_excluded, step)

    def close(self):
        self.output.close()


def configure_chinese_tensorboard(tensorboard_log: str, name: str = "ppo_fheroes2") -> Logger:
    sb3_logger = configure_logger(1, tensorboard_log, name, True)
    sb3_logger.output_formats = [
        ChineseTensorBoardOutput(output) if isinstance(output, TensorBoardOutputFormat) else output
        for output in sb3_logger.output_formats
    ]
    return sb3_logger


class BattleBatchMaskablePPO(MaskablePPO):
    """Collect complete battles and update the policy every fixed batch."""

    def __init__(self, *args, battles_per_update: int = 10, approach_only_updates: bool = False, **kwargs):
        self.battles_per_update = battles_per_update
        self.battle_batch_update = 0
        self.approach_only_updates = approach_only_updates
        super().__init__(*args, **kwargs)

    @staticmethod
    def _grow_rollout_buffer(buffer) -> None:
        old_size = buffer.buffer_size
        new_size = old_size * 2
        for name in ("observations", "actions", "rewards", "returns", "episode_starts", "values", "log_probs", "advantages", "action_masks"):
            values = getattr(buffer, name)
            padding = np.zeros((new_size - old_size, *values.shape[1:]), dtype=values.dtype)
            setattr(buffer, name, np.concatenate((values, padding), axis=0))
        buffer.buffer_size = new_size
        buffer.full = False

    @staticmethod
    def _trim_rollout_buffer(buffer, size: int) -> None:
        for name in ("observations", "actions", "rewards", "returns", "episode_starts", "values", "log_probs", "advantages", "action_masks"):
            setattr(buffer, name, getattr(buffer, name)[:size].copy())
        buffer.buffer_size = size
        buffer.pos = size
        buffer.full = True

    @staticmethod
    def _safe_batch_size(sample_count: int, requested_batch_size: int) -> int:
        """Choose a minibatch size that cannot leave a one-sample tail."""
        if sample_count < 2:
            raise RuntimeError("PPO update requires at least two rollout samples")

        batch_size = min(sample_count, requested_batch_size)
        while batch_size > 2 and sample_count % batch_size == 1:
            batch_size -= 1
        if sample_count % batch_size == 1:
            batch_size = sample_count
        return batch_size

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps, use_masking: bool = True) -> bool:
        assert self._last_obs is not None
        self.policy.set_training_mode(False)
        rollout_buffer.n_envs = env.num_envs
        rollout_buffer.buffer_size = max(2, n_rollout_steps)
        rollout_buffer.reset()

        if use_masking and not is_masking_supported(env):
            raise ValueError("Environment does not support action masking")

        callback.on_rollout_start()
        completed_battles = 0
        n_steps = 0
        dones = np.zeros(env.num_envs, dtype=bool)
        new_obs = self._last_obs
        finite_batch = getattr(self, "finite_scene_batch", False)
        finished = np.zeros(env.num_envs, dtype=bool)
        valid_transitions = []
        zero_decision_samples = 0

        while completed_battles < self.battles_per_update:
            budget = getattr(self, "_resource_budget", None)
            if budget is not None:
                budget.poll()
            if rollout_buffer.pos >= rollout_buffer.buffer_size:
                self._grow_rollout_buffer(rollout_buffer)

            with th.no_grad():
                obs_tensor = obs_as_tensor(self._last_obs, self.device)
                action_masks = get_action_masks(env) if use_masking else None
                actions, values, log_probs = self.policy(obs_tensor, action_masks=action_masks)

            actions = actions.cpu().numpy()
            new_obs, rewards, dones, infos = env.step(actions)
            self.num_timesteps += env.num_envs

            callback.update_locals(locals())
            if not callback.on_step():
                return False
            self._update_info_buffer(infos, dones)
            if finite_batch:
                valid_transitions.append([not (info.get("pipeline_idle", False) or info.get("pipeline_zero_decision", False))
                                          for info in infos])
                finished |= np.asarray([info.get("batch_complete", False) for info in infos])
                zero_decision_samples += sum(bool(info.get("pipeline_zero_decision")) for info in infos)

            if isinstance(self.action_space, spaces.Discrete):
                actions = actions.reshape(-1, 1)

            for idx, done in enumerate(dones):
                if done and infos[idx].get("terminal_observation") is not None and infos[idx].get("TimeLimit.truncated", False):
                    terminal_obs = self.policy.obs_to_tensor(infos[idx]["terminal_observation"])[0]
                    with th.no_grad():
                        rewards[idx] += self.gamma * self.policy.predict_values(terminal_obs)[0]

            rollout_buffer.add(
                self._last_obs,
                actions,
                rewards,
                self._last_episode_starts,
                values,
                log_probs,
                action_masks=action_masks,
            )
            self._last_obs = new_obs
            self._last_episode_starts = dones
            completed_battles += int(np.count_nonzero(dones))
            n_steps += 1
            if finite_batch and finished.all():
                if completed_battles != self.battles_per_update:
                    raise RuntimeError("Finite workers did not complete the exact scene quota")
                break

        self._trim_rollout_buffer(rollout_buffer, n_steps)
        with th.no_grad():
            last_values = self.policy.predict_values(obs_as_tensor(new_obs, self.device))
        rollout_buffer.compute_returns_and_advantage(last_values=last_values, dones=dones)
        if finite_batch:
            from parallel_battles import remove_rollout_padding
            removed = remove_rollout_padding(rollout_buffer, valid_transitions)
            self.padding_samples_removed = removed - zero_decision_samples
            self.zero_decision_samples_removed = zero_decision_samples
        callback.on_rollout_end()
        return True

    def _approach_update_buffer(self):
        """Select actor decisions after GAE has used the entire battle rollout."""
        from candidate_policy import (ApproachFamilyV6CandidateNetworks,
                                      ApproachFamilyV7CandidateNetworks,
                                      ApproachFamilyV8CandidateNetworks)

        network = self.policy.mlp_extractor
        allowed = {"mlp_extractor.approach_move_weights",
                   "mlp_extractor.approach_family_attacker.weight", "mlp_extractor.approach_family_attacker.bias",
                   "mlp_extractor.approach_family_defender.weight", "mlp_extractor.approach_family_defender.bias"}
        if getattr(self, "joint_approach_scorer_unfreeze", False):
            allowed |= {"mlp_extractor.scorer.4.weight", "mlp_extractor.scorer.4.bias"}
        if getattr(self.policy, "approach_value_residual", False):
            if type(network) not in (ApproachFamilyV7CandidateNetworks, ApproachFamilyV8CandidateNetworks):
                raise ValueError("Approach value residual requires v7 or v8")
            allowed |= {f"approach_value_{side}.{field}" for side in ("attacker", "defender")
                        for field in ("weight", "bias")}
        trainable = {n for n, p in self.policy.named_parameters() if p.requires_grad}
        if (type(network) not in (ApproachFamilyV6CandidateNetworks, ApproachFamilyV7CandidateNetworks, ApproachFamilyV8CandidateNetworks) or not trainable or not trainable <= allowed
                or float(network.approach_prior_scale) != 0 or self.target_kl is None or self.target_kl <= 0):
            raise ValueError("Approach-only updates require frozen-foundation v6/v7, prior zero, and positive target KL")
        buffer = self.rollout_buffer
        assert buffer.full
        flatten = lambda name: (getattr(buffer, name) if buffer.generator_ready
                                else buffer.swap_and_flatten(getattr(buffer, name)))
        observations = flatten("observations")
        eligible, sides = [], []
        with th.no_grad():
            for start in range(0, len(observations), 64):
                scope, side, *_ = network.approach_features(obs_as_tensor(observations[start:start+64], self.device))
                eligible.append(scope.cpu().numpy())
                sides.append(side.cpu().numpy())
        selected = np.flatnonzero(np.concatenate(eligible))
        # Upstream PPO only consumes these already-computed fields. A shallow
        # buffer view avoids resetting GAE or treating filtered states as a new trajectory.
        subset = copy.copy(buffer)
        for name in ("observations", "actions", "values", "log_probs", "advantages", "returns", "action_masks"):
            setattr(subset, name, flatten(name)[selected].copy())
        subset.n_envs, subset.buffer_size, subset.pos = 1, len(selected), len(selected)
        subset.generator_ready = True
        return subset, np.concatenate(sides)[selected]

    def _approach_probabilities(self, buffer):
        with th.no_grad():
            return th.cat([self.policy.get_distribution(
                obs_as_tensor(buffer.observations[i:i+64], self.device),
                action_masks=buffer.action_masks[i:i+64]).distribution.probs
                for i in range(0, buffer.buffer_size, 64)])

    def _approach_value_stats(self, buffer, sides, old_values=False):
        with th.no_grad():
            values = (th.as_tensor(buffer.values.flatten(), device=self.device) if old_values else
                      th.cat([self.policy.predict_values(obs_as_tensor(buffer.observations[i:i+64], self.device)).flatten()
                              for i in range(0, buffer.buffer_size, 64)]))
            targets = th.as_tensor(buffer.returns.flatten(), device=self.device)
            error = targets - values
            return dict(mse=float(error.square().mean()), value_mean=float(values.mean()),
                        return_mean=float(targets.mean()),
                        by_side={s: dict(mse=float(error[th.as_tensor(sides == i, device=self.device)].square().mean()),
                                        value_mean=float(values[th.as_tensor(sides == i, device=self.device)].mean()),
                                        return_mean=float(targets[th.as_tensor(sides == i, device=self.device)].mean()))
                                 if (sides == i).any() else None for i, s in enumerate(("attacker", "defender"))})

    def train(self) -> None:
        original_batch_size = self.batch_size
        original_buffer = self.rollout_buffer
        collected = original_buffer.buffer_size * original_buffer.n_envs
        scoped = getattr(self, "approach_only_updates", False)
        audit = None
        if scoped:
            self.rollout_buffer, sides = self._approach_update_buffer()
            audit = dict(step=self.num_timesteps, round=getattr(self, "approach_update_round", None),
                         collected_samples=collected, eligible_samples=self.rollout_buffer.buffer_size,
                         sides={s: int((sides == i).sum()) for i, s in enumerate(("attacker", "defender"))},
                         full_rollout_gae=True, target_kl=self.target_kl)
            audit["value_residual_enabled"] = getattr(self.policy, "approach_value_residual", False)
            audit["joint_approach_scorer_unfreeze"] = getattr(self, "joint_approach_scorer_unfreeze", False)
            if audit["value_residual_enabled"] and self.rollout_buffer.buffer_size:
                audit["rollout_value"] = self._approach_value_stats(self.rollout_buffer, sides, old_values=True)
        sample_count = self.rollout_buffer.buffer_size * self.rollout_buffer.n_envs
        updated = sample_count >= 2
        epochs_before = self._n_updates
        learning_audit = getattr(self, "learning_audit_enabled", False)
        snapshots = {n: p.detach().clone() for n, p in self.policy.named_parameters()
                     if p.requires_grad} if learning_audit else {}
        gradient_norms = []
        raw_gradient_squares, raw_gradient_norms = [], []
        def capture_gradient(gradient):
            raw_gradient_squares.append(gradient.detach().norm().square())
        gradient_handles = [p.register_hook(capture_gradient) for p in self.policy.parameters()
                            if p.requires_grad] if learning_audit else []
        def audit_step(optimizer, args, kwargs):
            if learning_audit:
                norms = [p.grad.detach().norm().square() for p in self.policy.parameters() if p.grad is not None]
                gradient_norms.append(float(th.stack(norms).sum().sqrt()))
                raw_gradient_norms.append(float(th.stack(raw_gradient_squares).sum().sqrt()))
                raw_gradient_squares.clear()
            budget = getattr(self, "_resource_budget", None)
            if budget is not None:
                budget.poll()
        handle = self.policy.optimizer.register_step_pre_hook(audit_step) if learning_audit else None
        try:
            if updated:
                self.batch_size = self._safe_batch_size(sample_count, original_batch_size)
                if scoped:
                    before = self._approach_probabilities(self.rollout_buffer)
                super().train()
                if scoped:
                    after = self._approach_probabilities(self.rollout_buffer)
                    kl = (before * (before.clamp_min(1e-30).log() - after.clamp_min(1e-30).log())).sum(1)
                    audit["post_update_categorical_kl"] = float(kl.mean())
                    audit["post_update_categorical_kl_by_side"] = {
                        s: float(kl[th.as_tensor(sides == i, device=self.device)].mean())
                        if (sides == i).any() else None for i, s in enumerate(("attacker", "defender"))}
                    audit["sampled_approx_kl"] = float(self.logger.name_to_value["train/approx_kl"])
                    if audit["value_residual_enabled"]:
                        audit["post_update_value"] = self._approach_value_stats(self.rollout_buffer, sides)
        finally:
            if handle is not None:
                handle.remove()
            for gradient_handle in gradient_handles:
                gradient_handle.remove()
            self.batch_size = original_batch_size
            self.rollout_buffer = original_buffer
        if learning_audit:
            delta = sum(float((p.detach() - snapshots[n]).square().sum())
                        for n, p in self.policy.named_parameters() if n in snapshots) ** 0.5
            self.last_learning_audit = {key: float(self.logger.name_to_value[key]) for key in
                                       ("train/policy_gradient_loss", "train/value_loss", "train/entropy_loss",
                                        "train/approx_kl", "train/clip_fraction") if key in self.logger.name_to_value}
            self.last_learning_audit.update(parameter_delta_l2=delta,
                                            raw_gradient_norm_mean=float(np.mean(raw_gradient_norms)) if raw_gradient_norms else 0,
                                            clipped_gradient_norm_mean=float(np.mean(gradient_norms)) if gradient_norms else 0,
                                            clipped_gradient_norm_max=max(gradient_norms, default=0),
                                            optimizer_steps=len(gradient_norms),
                                            samples=sample_count,
                                            padding_removed=getattr(self, "padding_samples_removed", 0))
            self.last_learning_audit["zero_decision_removed"] = getattr(self, "zero_decision_samples_removed", 0)
            for prefix in ("scorer", "context_net", "unit_encoder"):
                self.last_learning_audit[f"{prefix}_delta_l2"] = sum(
                    float((p.detach() - snapshots[n]).square().sum()) for n, p in self.policy.named_parameters()
                    if n in snapshots and n.startswith(f"mlp_extractor.{prefix}.")) ** 0.5
            for key, value in self.last_learning_audit.items():
                self.logger.record(key if key.startswith("train/") else f"train/{key}", value)
        self.battle_batch_update += int(updated)
        if audit is not None:
            audit["updated"] = updated
            audit["epochs"] = self._n_updates - epochs_before
            self.approach_update_last_audit = audit
            self.logger.record("train/approach_samples", sample_count)
            self.logger.record("train/approach_fraction", sample_count / collected)
            if updated:
                self.logger.record("train/approach_categorical_kl", audit["post_update_categorical_kl"])
            path = getattr(self, "approach_update_audit_path", None)
            if path:
                with open(path, "a", encoding="utf-8") as file:
                    file.write(json.dumps(audit, ensure_ascii=False) + "\n")
        self.logger.record("train/battle_batch_update", self.battle_batch_update)
        self.logger.dump(self.num_timesteps)


# ===========================================================================
# SB3-Compatible Wrapper
# ===========================================================================

class Fheroes2SB3Wrapper(gym.Wrapper):
    """Versioned VT2 observations, current-side perspective and Discrete(256)."""

    OBS_SCHEMA, OBS_DIM = OBS_SCHEMA, OBS_DIM
    MAX_UNITS, UNIT_FEATURES, GLOBAL_FEATURES = MAX_UNITS, UNIT_FEATURES, GLOBAL_FEATURES
    BOARD_CELLS, BOARD_CHANNELS = BOARD_CELLS, BOARD_CHANNELS
    RELATION_FEATURES, MAX_SPELL_IDS, SPELL_FEATURES = RELATION_FEATURES, MAX_SPELL_IDS, SPELL_FEATURES
    MAX_ACTIONS, ACTION_FEATURES = MAX_ACTIONS, ACTION_FEATURES

    def __init__(self, env: Fheroes2Env, observation_schema=OBS_SCHEMA):
        super().__init__(env)
        from vt2_observation import observation_encoder
        self.OBS_SCHEMA = observation_schema
        self.OBS_DIM, self._encode_observation = observation_encoder(observation_schema)
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0,
            shape=(self.OBS_DIM,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(self.MAX_ACTIONS)

    # ------------------------------------------------------------------
    # Action Masking (Phase 2: MaskablePPO support)
    # ------------------------------------------------------------------

    def action_masks(self) -> np.ndarray:
        return action_masks(self.env._current_state)

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None):
        obs, info = self.env.reset(seed=seed, options=options)
        return self._encode_observation(obs), info

    def step(self, action: int):
        # Map discrete action index -> action dict
        valid_actions = self.env.get_valid_actions()

        if not valid_actions:
            action_dict = {"type": "SKIP"}
        elif 0 <= action < len(valid_actions):
            action_dict = valid_actions[action]
        else:
            # MaskablePPO should prevent this. Keep fallback deterministic and
            # visible so an invalid index cannot silently become a random move.
            action_dict = valid_actions[0]

        obs, reward, terminated, truncated, info = self.env.step(action_dict)

        # Record whether the action was valid (for analysis)
        info["raw_action_idx"] = int(action)
        info["valid_action_count"] = len(valid_actions)
        info["action_was_valid"] = 0 <= action < len(valid_actions) if valid_actions else False

        return self._encode_observation(obs), reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Observation Encoding
    # ------------------------------------------------------------------

    _encode_observation = staticmethod(encode_observation)


def predict_state_action(model, state_dict):
    """Self-play observation, mask and action all come from this packet."""
    from vt2_observation import encode_spell_observation, SPELL_OBS_DIM
    shape = getattr(getattr(model, "observation_space", None), "shape", (OBS_DIM,))
    obs = (encode_spell_observation if shape == (SPELL_OBS_DIM,) else encode_observation)(state_dict)
    masks = action_masks(state_dict)
    if not masks.any():
        return {"type": "SKIP"}
    action_idx, _ = model.predict(obs, action_masks=masks, deterministic=False)
    action_idx = int(action_idx)
    if not 0 <= action_idx < len(state_dict["valid_actions"]):
        raise VT2ProtocolError("model selected an invalid masked action")
    return state_dict["valid_actions"][action_idx]


class EpisodeInfoCallback(BaseCallback):
    """
    Logs episode-level statistics (reward, length) to both console and
    TensorBoard at the end of each episode.
    """

    def __init__(self, verbose: int = 0, control=None):
        super().__init__(verbose)
        self.control = control
        self._episode_num = 0
        self._episode_start_time = 0.0
        self._episode_reward = 0.0
        self._episode_steps = 0
        self._breakdown_totals: Dict[str, float] = {}
        self._action_counts: Dict[str, int] = {}
        self._skips = 0
        self._invalid_actions = 0
        self._fallback_actions = 0
        self._valid_action_counts: List[int] = []
        self._protocol_errors = 0
        self._recent_wins: List[float] = []

    def _on_training_start(self) -> None:
        self._episode_start_time = time.time()

    def _on_step(self) -> bool:
        if self.control is not None:
            self.control.poll("PPO training")
        # Accumulate reward
        if len(self.locals.get("rewards", [])) > 0:
            self._episode_reward += self.locals["rewards"][0]
            self._episode_steps += 1

        infos = self.locals.get("infos", [])
        if infos:
            info = infos[0] or {}
            breakdown = info.get("reward_breakdown", {})
            for key, value in breakdown.items():
                if isinstance(value, (int, float)):
                    self._breakdown_totals[key] = self._breakdown_totals.get(key, 0.0) + float(value)
            action_type = info.get("action_taken", "UNKNOWN")
            self._action_counts[action_type] = self._action_counts.get(action_type, 0) + 1
            if action_type == "SKIP":
                self._skips += 1
            if not info.get("action_was_valid", True):
                self._invalid_actions += 1
            feedback = info.get("last_action_feedback", {})
            if isinstance(feedback, dict) and feedback.get("status") == "fallback":
                self._fallback_actions += 1
            self._valid_action_counts.append(int(info.get("valid_action_count", 0)))
            if info.get("protocol_error"):
                self._protocol_errors += 1
            for key in ("actions_dropped", "spell_actions_dropped", "spell_actions_truncated"):
                self.logger.record_mean(f"protocol/{key}", float(info.get(key, 0)))

        # Check for episode termination
        dones = self.locals.get("dones", [])
        if dones and dones[0]:
            self._episode_num += 1
            elapsed = time.time() - self._episode_start_time
            avg_reward = self._episode_reward

            logger.info(
                "Episode %d finished | steps: %d | total_reward: %.2f | "
                "time: %.1fs | timesteps: %d",
                self._episode_num,
                self._episode_steps,
                avg_reward,
                elapsed,
                self.num_timesteps,
            )

            # Log to TensorBoard
            self.logger.record("episode/index", self._episode_num)
            self.logger.record("episode/reward", avg_reward)
            self.logger.record("episode/length", self._episode_steps)
            self.logger.record("episode/time_seconds", elapsed)
            for key, value in self._breakdown_totals.items():
                self.logger.record(f"reward/{key}", value)
            episode_win = 1.0 if self._last_terminal_winner() else 0.0
            self._recent_wins.append(episode_win)
            self._recent_wins = self._recent_wins[-100:]
            self.logger.record("episode/win", episode_win)
            self.logger.record("episode/win_rate_100", sum(self._recent_wins) / len(self._recent_wins))
            self.logger.record("actions/skip_rate", self._skips / max(1, self._episode_steps))
            self.logger.record("actions/invalid_rate", self._invalid_actions / max(1, self._episode_steps))
            self.logger.record("actions/fallback_rate", self._fallback_actions / max(1, self._episode_steps))
            self.logger.record("protocol/error_count", self._protocol_errors)
            self.logger.record("actions/valid_count_mean", sum(self._valid_action_counts) / max(1, len(self._valid_action_counts)))
            for action_type, count in self._action_counts.items():
                self.logger.record(f"actions/{action_type.lower()}_rate", count / max(1, self._episode_steps))

            # PPO normally flushes on rollout boundaries. Flush each battle so
            # the terminal reward is visible immediately; record fixed state
            # dimensions once per ten completed battles.
            if self._episode_num % 10 == 0:
                self.logger.record("state/observation_dim", self.model.observation_space.shape[0])
                self.logger.record("state/action_space_dim", Fheroes2SB3Wrapper.MAX_ACTIONS)
                self.logger.record("state/valid_actions_mean", sum(self._valid_action_counts) / max(1, len(self._valid_action_counts)))
            self.logger.dump(self.num_timesteps)

            # Reset accumulators
            self._episode_reward = 0.0
            self._episode_steps = 0
            self._episode_start_time = time.time()
            self._breakdown_totals = {}
            self._action_counts = {}
            self._skips = 0
            self._invalid_actions = 0
            self._fallback_actions = 0
            self._valid_action_counts = []
            self._protocol_errors = 0

        return True

    def _last_terminal_winner(self) -> bool:
        """Read the terminal winner from the most recent environment info."""
        infos = self.locals.get("infos", [])
        if not infos:
            return False
        return bool(infos[0].get("agent_won", False)) if isinstance(infos[0], dict) else False


# ===========================================================================
# Model Version Management — 模型继承与留档
# ===========================================================================
#
# 模型文件命名规范: {prefix}_v{NNN}.zip
#   例如 ppo_fheroes2_baseline_v001.zip, _v002.zip, _v003.zip ...
#
# 保存规则:
#   - overwrite 模式: 加载最新健康版本，训练后覆盖该文件
#   - versioned 模式: 复制最新健康版本到新版本，在副本上训练
#   - fresh 模式:     随机初始化并保存到新版本
#
# 向后兼容: 如果存在裸的 {prefix}.zip（无版本号，旧格式），
#           启动时自动迁移为 _v001.zip

_VERSION_RE = re.compile(r"_v(\d+)\.zip$")


def find_latest_model_version(save_prefix: str) -> Tuple[int, Optional[str]]:
    """
    扫描目录，找到最新版本号的模型文件。

    Args:
        save_prefix: 模型路径前缀，如 "ppo_fheroes2_baseline"

    Returns:
        (最新版本号, 最新版本文件路径)。无已有模型时返回 (0, None)。
    """
    pattern = f"{save_prefix}_v*.zip"
    matches = []
    for path in glob.glob(pattern):
        m = _VERSION_RE.search(path)
        if m:
            ver = int(m.group(1))
            matches.append((ver, path))
    if not matches:
        return 0, None
    matches.sort(key=lambda x: x[0])
    return matches[-1]  # (ver, path)


def validate_model_spaces(model):
    from vt2_observation import SPELL_OBS_DIM
    if (model.observation_space.shape not in ((OBS_DIM,), (SPELL_OBS_DIM,))
            or not isinstance(model.action_space, spaces.Discrete)
            or model.action_space.n != MAX_ACTIONS or model.action_space.shape != ()):
        raise ValueError("Model is incompatible with VT2 Box(9768) or vt2_spell_v1 Box(10536)/Discrete(256); use --fresh or an explicit compatible migration")


def save_model_metadata(path, **training_details):
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=os.path.dirname(__file__),
                                         stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    with open(f"{path}.metadata.json", "w", encoding="utf-8") as output:
        metadata = dict(schema_version=OBS_SCHEMA, obs_dim=OBS_DIM, max_actions=MAX_ACTIONS, git_commit=commit)
        metadata.update(training_details)
        json.dump(metadata, output, indent=2)


def _model_state_is_finite(model: MaskablePPO) -> bool:
    if not all(th.isfinite(parameter).all().item() for parameter in model.policy.parameters()):
        return False
    return all(
        th.isfinite(value).all().item()
        for state in model.policy.optimizer.state.values()
        for value in state.values()
        if th.is_tensor(value)
    )


def find_latest_usable_model_version(save_prefix: str) -> Tuple[int, Optional[str]]:
    """Return the newest compatible model whose parameters contain no NaN/Inf."""
    candidates = []
    for path in glob.glob(f"{save_prefix}_v*.zip"):
        match = _VERSION_RE.search(path)
        if match:
            candidates.append((int(match.group(1)), path))

    for version, path in sorted(candidates, reverse=True):
        try:
            model = BattleBatchMaskablePPO.load(path, device="cpu")
            validate_model_spaces(model)
            metadata_path = os.path.splitext(path)[0] + ".metadata.json"
            if os.path.isfile(metadata_path):
                from vt2_observation import SPELL_OBS_DIM, SPELL_OBS_SCHEMA
                with open(metadata_path, encoding="utf-8-sig") as stream:
                    metadata = json.load(stream)
                expected_schema = SPELL_OBS_SCHEMA if model.observation_space.shape == (SPELL_OBS_DIM,) else OBS_SCHEMA
                if (metadata.get("obs_dim") != model.observation_space.shape[0]
                        or metadata.get("schema_version") != expected_schema or metadata.get("max_actions") != MAX_ACTIONS):
                    raise ValueError("metadata schema/obs_dim/max_actions differ from model archive")
        except Exception as error:
            logger.warning("Skipping unreadable or incompatible model archive %s: %s", path, error)
            continue
        if _model_state_is_finite(model):
            return version, path
        logger.warning("Skipping model archive with NaN/Inf values: %s", path)

    return 0, None


def migrate_legacy_model(save_prefix: str) -> None:
    """
    向后兼容: 如果存在裸的 {prefix}.zip（旧格式）且无版本化文件，
    重命名为 {prefix}_v001.zip。
    """
    legacy_path = f"{save_prefix}.zip"
    if not os.path.isfile(legacy_path):
        return
    # 已有版本化文件则不动裸文件（避免冲突）
    latest_ver, _ = find_latest_model_version(save_prefix)
    if latest_ver > 0:
        logger.warning(
            "Legacy %s exists alongside versioned models — leaving it untouched",
            legacy_path,
        )
        return
    new_path = f"{save_prefix}_v001.zip"
    try:
        shutil.move(legacy_path, new_path)
        logger.info("Migrated legacy model: %s -> %s", legacy_path, new_path)
    except OSError as e:
        logger.warning("Failed to migrate legacy model %s: %s", legacy_path, e)


def prepare_model_paths(update_mode: str, save_prefix: str) -> Tuple[Optional[str], str]:
    """
    根据模型更新方式确定本次训练的 load_path 和 save_path。

    继承模式必须找到兼容的健康模型；从零训练须明确选择 fresh。
    """
    if update_mode not in ("overwrite", "versioned", "fresh"):
        raise ValueError(f"Unknown model update mode: {update_mode}")

    latest_ver, _ = find_latest_model_version(save_prefix)
    next_ver = latest_ver + 1
    save_path = f"{save_prefix}_v{next_ver:03d}"

    if update_mode == "fresh":
        return None, save_path

    usable_ver, usable_path = find_latest_usable_model_version(save_prefix)
    if usable_path is None:
        raise ValueError("No compatible healthy VT2 model was found; select Create New Model or use --fresh")

    load_path = os.path.splitext(usable_path)[0]
    if update_mode == "overwrite":
        logger.info("Overwrite mode: loading and updating healthy v%03d in place", usable_ver)
        return load_path, load_path

    if update_mode == "versioned":
        # 复制最新健康版本 -> 新版本（留档原版，在新版本上修改）
        src_zip = usable_path  # 如 ..._v005.zip
        dst_zip = f"{save_path}.zip"  # 如 ..._v006.zip
        logger.info(
            "Versioned mode: copying healthy v%03d %s -> %s (original kept as archive)",
            usable_ver, os.path.basename(src_zip), os.path.basename(dst_zip),
        )
        try:
            shutil.copy2(src_zip, dst_zip)
        except OSError as e:
            logger.error("Failed to copy model for resume: %s", e)
            raise
        return save_path, save_path  # load 和 save 都是新版本路径

    raise AssertionError("unreachable")


# ===========================================================================
# Interactive Training Mode Selection
# ===========================================================================

# Default path to the compiled fheroes2 executable
FHEROES2_EXE_PATH = os.environ.get(
    "FHEROES2_EXE",
    r"C:\Users\Windows\fheroes2\build\Release\fheroes2.exe",
)


def select_training_mode() -> dict:
    """
    Menu A: Choose the opponent type for RL training.

    Returns a dict with:
        mode, rl_side, self_play, auto_loop, dummy_loop, game_auto_loop, description
    """
    print()
    print("=" * 65)
    print("  fheroes2 PPO Training — Menu A: 对战模式")
    print("=" * 65)
    print()
    print("  下面按战场左右两方显示：")
    print()
    print("  [1] 左方：用户           | 右方：RL AI")
    print("      用户手动控制左方，RL AI 控制右方。")
    print("      不开启 AUTO_LOOP — 需手动在游戏中发起战斗。")
    print("      适用：调试、观察 RL 行为。")
    print()
    print("  [2] 左方：规则 AI         | 右方：RL AI  (推荐)")
    print("      C++ 原生规则 AI 控制左方，RL AI 控制右方。")
    print("      开启 AUTO_LOOP — 彻夜自动化训练，无需人工干预。")
    print()
    print("  [3] 左方：RL AI           | 右方：RL AI")
    print("      同一个 RL 模型控制双方（自我对弈）。")
    print("      开启 AUTO_LOOP — PPO 只从防守方视角学习。")
    print()
    print("  [4] 木桩训练：左方不行动 | 右方：RL AI")
    print("      只需首次进入 Battle Only 配置双方兵种并点击开始。")
    print("      之后自动重复战斗，让 RL AI 学习主动攻击。")
    print("=" * 65)

    while True:
        try:
            choice = input("  请输入选项 [1/2/3/4]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Cancelled.")
            sys.exit(0)

        if choice == "1":
            return {
                "mode": 1,
                "rl_side": "defender",
                "self_play": False,
                "auto_loop": False,
                "dummy_loop": False,
                "game_auto_loop": False,
                "description": "左方用户 vs 右方 RL AI",
            }
        elif choice == "2":
            return {
                "mode": 2,
                "rl_side": "defender",
                "self_play": False,
                "auto_loop": True,
                "dummy_loop": False,
                "game_auto_loop": True,
                "description": "左方规则 AI vs 右方 RL AI",
            }
        elif choice == "3":
            return {
                "mode": 3,
                "rl_side": "both",
                "self_play": True,
                "auto_loop": True,
                "dummy_loop": False,
                "game_auto_loop": True,
                "description": "左方 RL AI vs 右方 RL AI（自我对弈）",
            }
        elif choice == "4":
            return {
                "mode": 4,
                "rl_side": "defender",
                "self_play": False,
                "auto_loop": True,
                "dummy_loop": True,
                "game_auto_loop": False,
                "description": "木桩训练：左方不行动 vs 右方 RL AI",
            }
        else:
            print("  无效输入，请输入 1、2、3 或 4。")


def select_training_duration() -> int:
    """Menu C: Choose the total training timesteps."""
    print()
    print("=" * 65)
    print("  Menu C: Training Duration")
    print("=" * 65)
    print()
    print("  请输入总训练步数 (每个 step = RL AI 一次行动):")
    print("  每场战斗结束立即显示结算；策略参数和状态空间指标每 10 场更新一次。")
    print("    常用值: 50000 (快速测试), 500000 (彻夜训练), 2000000 (深度训练)")
    print()

    while True:
        try:
            raw = input("  训练步数 [默认 50000]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Cancelled.")
            sys.exit(0)

        if not raw:
            return 50000

        try:
            val = int(raw)
            if val > 0:
                return val
            print("  请输入正整数。")
        except ValueError:
            print("  无效输入，请输入数字。")


def select_model_update_option(save_prefix: str) -> str:
    """
    Menu B: 选择模型继承和保存方式。
    """
    latest_ver, latest_path = find_latest_usable_model_version(save_prefix)

    print()
    print("=" * 65)
    print("  Menu B: 模型使用方式")
    print("=" * 65)
    print()
    if latest_path is None:
        print("  未检测到与 VT2 兼容的健康模型，请选择 [3] 创建新模型。")
    else:
        print(f"  将继承最新兼容的健康模型: {os.path.basename(latest_path)} (v{latest_ver})")
    print()
    print("  [1] 继承模型并在此模型基础上覆盖式更新")
    print("      训练完成后覆盖被继承的模型文件。")
    print()
    print("  [2] 继承模型并在此模型基础上不覆盖式更新")
    print("      复制为新版本后继续训练，原模型保留。")
    print()
    print("  [3] 创建新模型")
    print("      随机初始化并保存为新版本，已有模型不受影响。")
    print()
    print("=" * 65)

    default_choice = "2" if latest_path is not None else "3"
    while True:
        try:
            choice = input(f"  请输入选项 [1/2/3，默认 {default_choice}]: ").strip() or default_choice
        except (EOFError, KeyboardInterrupt):
            print("\n  Cancelled.")
            sys.exit(0)

        if choice in ("1", "2") and latest_path is None:
            print("  没有可继承的兼容模型，请选择 3 创建新模型。")
            continue
        if choice == "1":
            return "overwrite"
        if choice == "2":
            return "versioned"
        if choice == "3":
            return "fresh"
        print("  无效输入，请输入 1、2 或 3。")


def launch_fheroes2(mode_info: dict, port: int, observation_schema=OBS_SCHEMA) -> Optional[subprocess.Popen]:
    """
    Launch fheroes2.exe as a background subprocess with the correct
    environment variables based on the selected training mode.

    For mode 1 (manual), this only prints instructions and returns None.

    Returns:
        subprocess.Popen handle, or None for manual mode.
    """
    if not mode_info["auto_loop"]:
        # Manual mode — just print instructions
        print()
        print("-" * 65)
        print("  手动模式 — 请自行启动 fheroes2")
        print("-" * 65)
        print(f"  在 PowerShell 中执行:")
        print(f"    cd C:\\Users\\Windows\\fheroes2\\build\\Release")
        print(f"    $env:FHEROES2_RL_PORT={port}")
        print(f'    $env:FHEROES2_RL_SIDE="{mode_info["rl_side"]}"')
        print('    $env:FHEROES2_RL_TRAINING_CONTROL="1"')
        print(f'    $env:FHEROES2_RL_LEGACY_SPELL_OBS="{1 if observation_schema == OBS_SCHEMA else 0}"')
        print(f"    .\\fheroes2.exe")
        print()
        print("  然后在游戏中选择 Battle Only → Start 开始战斗。")
        print("-" * 65)
        return None

    # Auto-loop mode — launch exe automatically
    exe_path = FHEROES2_EXE_PATH
    if not os.path.isfile(exe_path):
        logger.error("fheroes2.exe not found at: %s", exe_path)
        logger.error("Set FHEROES2_EXE environment variable to the correct path.")
        sys.exit(1)

    # Build environment for the subprocess
    env = os.environ.copy()
    env["FHEROES2_RL_PORT"] = str(port)
    env["FHEROES2_RL_TRAINING_CONTROL"] = "1"
    env["FHEROES2_RL_SIDE"] = mode_info["rl_side"]
    env["FHEROES2_RL_AUTO_LOOP"] = "1" if mode_info.get("game_auto_loop", False) else "0"
    env["FHEROES2_RL_DUMMY_LOOP"] = "1" if mode_info.get("dummy_loop", False) else "0"
    env["FHEROES2_RL_LEGACY_SPELL_OBS"] = "1" if observation_schema == OBS_SCHEMA else "0"

    print()
    print("-" * 65)
    print("  自动启动 fheroes2（木桩配置模式）" if mode_info.get("dummy_loop", False)
          else "  自动启动 fheroes2 (AUTO_LOOP 模式)")
    print("-" * 65)
    print(f"  Exe:     {exe_path}")
    print(f"  Port:    {port}")
    print(f"  Side:    {mode_info['rl_side']}")
    print(f"  AutoLoop: {'ON' if mode_info.get('game_auto_loop', False) else 'OFF (首次保留 Battle Only 配置)'}")
    print(f"  Dummy:    {'ON (左方 SKIP)' if mode_info.get('dummy_loop', False) else 'OFF'}")
    print("-" * 65)

    try:
        proc = subprocess.Popen(
            [exe_path],
            cwd=os.path.dirname(exe_path),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        logger.info("fheroes2.exe launched (PID=%d), waiting for connection...", proc.pid)
        return proc
    except Exception as e:
        logger.error("Failed to launch fheroes2.exe: %s", e)
        sys.exit(1)


# ===========================================================================
# Main Training Loop
# ===========================================================================

def train(
    port: int = 8080,
    learning_rate: float = 3e-4,
    n_steps: int = 1024,
    batch_size: int = 64,
    n_epochs: int = 10,
    gamma: float = 0.99,
    save_path: str = "ppo_fheroes2_baseline",
    tensorboard_log: str = "./ppo_fheroes2_tensorboard_zh/",
    device: str = "auto",
    resume: bool = False,
    fresh: bool = False,
):
    """
    Interactive training scheduler.

    Menu A selects the opponent type, Menu B selects the model update mode,
    and Menu C selects training duration.
    The script then launches fheroes2.exe (if auto-loop) and starts
    model.learn().

    Model update modes:
        An inherited model can be updated in place or copied to a new version.
        Fresh mode creates a new version with randomly initialized weights.
    """
    # --- 迁移旧格式模型（裸 {prefix}.zip -> {prefix}_v001.zip） ---
    migrate_legacy_model(save_path)

    # --- 0. Interactive menus ---
    mode_info = select_training_mode()
    if fresh:
        update_mode = "fresh"
    elif resume:
        # Backward-compatible CLI behavior: --resume keeps the original model.
        update_mode = "versioned"
    else:
        update_mode = select_model_update_option(save_path)
    total_timesteps = select_training_duration()

    self_play = mode_info["self_play"]
    agent_side = "defender"

    print()
    print("=" * 65)
    print("  Training Configuration")
    print("=" * 65)
    print(f"  Mode:              {mode_info['description']}")
    print(f"  Agent side:        {agent_side} (always)")
    print(f"  Self-play:         {self_play}")
    print(f"  Auto-loop:         {mode_info['auto_loop']}")
    print(f"  RL Side:           {mode_info['rl_side']}")
    print(f"  Port:              {port}")
    print(f"  Total timesteps:   {total_timesteps}")
    print(f"  Learning rate:     {learning_rate}")
    print(f"  Initial buffer:    {n_steps} actions (policy updates every 10 battles)")
    print(f"  Batch size:        {batch_size}")
    print(f"  Gamma:             {gamma}")
    print(f"  Model mode:        {update_mode}")
    print(f"  Model prefix:      {save_path}")
    print(f"  TensorBoard log:   {tensorboard_log}")
    print("=" * 65)
    print()

    load_path, final_save_path = prepare_model_paths(update_mode, save_path)
    observation_schema = OBS_SCHEMA
    if load_path is not None:
        from stable_baselines3.common.save_util import load_from_zip_file
        from vt2_observation import SPELL_OBS_DIM, SPELL_OBS_SCHEMA
        data, _, _ = load_from_zip_file(load_path, device="cpu")
        if data["observation_space"].shape == (SPELL_OBS_DIM,):
            observation_schema = SPELL_OBS_SCHEMA

    # --- 1. Create environment (starts TCP server, begins listening) ---
    base_env = Fheroes2Env(
        port=port,
        agent_side=agent_side,
        self_play=self_play,
        accept_timeout=300.0,
        recv_timeout=120.0,
    )
    env = Fheroes2SB3Wrapper(base_env, observation_schema=observation_schema)
    vec_env = DummyVecEnv([lambda: env])

    # --- 2. Launch fheroes2.exe (auto-loop modes) ---
    exe_proc = launch_fheroes2(mode_info, port, observation_schema)

    # --- 3. Create model (load an inherited model when requested) ---
    # Using MaskablePPO for action masking.

    if load_path is not None:
        # Load the inherited model either in place or from its new version copy.
        logger.info("Loading existing model from %s.zip", load_path)
        model = BattleBatchMaskablePPO.load(
            load_path,
            env=vec_env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            ent_coef=0.01,
            clip_range=0.2,
            verbose=1,
            tensorboard_log=tensorboard_log,
            device=device,
        )
        logger.info("Inherited model loaded - will save to %s.zip", final_save_path)
    else:
        # Train from scratch
        logger.info("Training from scratch - will save to %s.zip", final_save_path)
        model = BattleBatchMaskablePPO(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            ent_coef=0.01,
            clip_range=0.2,
            verbose=1,
            tensorboard_log=tensorboard_log,
            device=device,
            policy_kwargs=dict(
                net_arch=dict(pi=[512, 256], vf=[512, 256]),  # VT2: keep the existing MLP architecture
            ),
        )

    model.set_logger(configure_chinese_tensorboard(tensorboard_log))

    # --- 4. Set up self-play inference callback ---
    if self_play:
        base_env.set_inference_fn(lambda state_dict: predict_state_action(model, state_dict))
        logger.info("Self-play inference callback registered")

    # --- 5. Train ---
    control = TrainingControl(Path(__file__).parent / "runs" / datetime.now().strftime("interactive_%Y%m%d_%H%M%S_%f"))
    base_env.control = control
    callback = EpisodeInfoCallback(verbose=1, control=control)
    control_status = "finished"

    try:
        logger.info("Starting PPO training for %d timesteps...", total_timesteps)
        model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            tb_log_name="ppo_fheroes2",
        )
        logger.info("Training complete!")
    except (KeyboardInterrupt, TrainingStopped):
        control_status = "stopped"
        logger.info("Training interrupted by user. Saving partial model...")
    except Exception as e:
        control_status = "failed"
        logger.error("Training failed: %s", e)
        raise
    finally:
        # --- 6. Cleanup ---
        if _model_state_is_finite(model):
            model.save(final_save_path)
            save_model_metadata(final_save_path, schema_version=env.OBS_SCHEMA, obs_dim=env.OBS_DIM)
            logger.info("Model saved to %s.zip", final_save_path)
        else:
            logger.error("Model contains NaN/Inf values and was not saved to %s.zip", final_save_path)
        env.close()

        # Terminate the fheroes2 subprocess
        if exe_proc is not None:
            logger.info("Terminating fheroes2.exe (PID=%d)...", exe_proc.pid)
            exe_proc.terminate()
            try:
                exe_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                exe_proc.kill()
                logger.warning("fheroes2.exe did not terminate, force killed")
        control.close(control_status)

    print()
    print("=" * 65)
    print(f"  Training finished. Model saved: {final_save_path}.zip")
    print(f"  TensorBoard logs: {tensorboard_log}")
    print("=" * 65)
    print()
    print("  To view TensorBoard:")
    print(f"    tensorboard --logdir {tensorboard_log}")
    print()
    print("  To choose how this model is used next time:")
    print(f"    python train_ppo.py")
    print()


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="PPO training scheduler for fheroes2 RL environment",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python train_ppo.py                              # interactive menus
    python train_ppo.py --port 9090                  # custom port
    python train_ppo.py --lr 1e-4 --n-steps 2048     # custom hyperparams
    python train_ppo.py --resume                     # inherit latest model as a new version
    python train_ppo.py --fresh                      # create a fresh model without Menu B
        """,
    )
    parser.add_argument("--port", type=int, default=8080,
                        help="TCP port (must match FHEROES2_RL_PORT, default: 8080)")
    parser.add_argument("--lr", type=float, default=3e-4,
                        help="PPO learning rate (default: 3e-4)")
    parser.add_argument("--n-steps", type=int, default=1024,
                        help="Initial rollout buffer capacity; grows until 10 battles finish (default: 1024)")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Minibatch size (default: 64)")
    parser.add_argument("--gamma", type=float, default=0.99,
                        help="Discount factor (default: 0.99)")
    parser.add_argument("--save", type=str, default="ppo_fheroes2_baseline",
                        help="Model save path (default: ppo_fheroes2_baseline)")
    parser.add_argument("--device", type=str, default="auto",
                        choices=["auto", "cpu", "cuda"],
                        help="Device for training (default: auto)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume training from the latest healthy model "
                             "(skip Menu B). Copies the latest version to a new "
                             "version number and trains on the copy, keeping the "
                             "original as an archive.")
    parser.add_argument("--fresh", action="store_true",
                        help="Train from scratch without Menu B; keep all existing model archives.")

    args = parser.parse_args()

    train(
        port=args.port,
        learning_rate=args.lr,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        gamma=args.gamma,
        save_path=args.save,
        device=args.device,
        resume=args.resume,
        fresh=args.fresh,
    )
