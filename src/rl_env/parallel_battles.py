"""Finite scene shards: workers park after their quota, padding is excluded after GAE."""
import os

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.vec_env import SubprocVecEnv

from training_resources import restrict_process


class OwnedSubprocVecEnv(SubprocVecEnv):
    """Close remaining owned workers even when one pipe failed during startup/step."""
    def __init__(self, *args, **kwargs):
        try:
            super().__init__(*args, **kwargs)
        except BaseException:
            self.close()
            raise

    def close(self):
        import psutil
        if getattr(self, "closed", False):
            return
        processes = getattr(self, "processes", [])
        owned_games = []
        for process in processes:
            try:
                owned_games.extend(psutil.Process(process.pid).children(recursive=True))
            except psutil.NoSuchProcess:
                pass
        for remote in getattr(self, "remotes", []):
            try:
                if getattr(self, "waiting", False) and remote.poll(2):
                    remote.recv()
                remote.send(("close", None))
            except (EOFError, BrokenPipeError, OSError):
                pass
        for process in processes:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        for process in owned_games:
            try:
                process.terminate()
                process.wait(timeout=5)
            except psutil.NoSuchProcess:
                pass
            except psutil.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        for remote in getattr(self, "remotes", []):
            remote.close()
        self.closed = True


class FiniteBattleEnv(gym.Env):
    def __init__(self, scene_file, side, reward_version, schema, resource_spec=None):
        import logging
        from train_curriculum import engine
        from train_ppo import Fheroes2SB3Wrapper
        logging.getLogger("fheroes2_env").setLevel(logging.WARNING)
        if resource_spec:
            restrict_process(os.getpid(), resource_spec)
        torch.set_num_threads(1)
        self.manager = engine(scene_file, side, reward_version=reward_version,
                              observation_schema=schema, resource_spec=resource_spec)
        self.base = self.manager.__enter__()
        # Account for battles ending before the first RL decision, without
        # consuming the following scene or manufacturing a PPO transition.
        self.base.return_terminal_on_reset = True
        self.env = Fheroes2SB3Wrapper(self.base, observation_schema=schema)
        self.observation_space, self.action_space = self.env.observation_space, self.env.action_space
        self.quota = len(self.base.scenario_bank)
        self.completed = 0
        self.idle = False
        self.terminal_pending = False
        self.closed = False
        from multiprocessing.util import Finalize
        self._finalizer = Finalize(self, self.close, exitpriority=10)

    def reset(self, *, seed=None, options=None):
        if self.completed >= self.quota:
            self.idle = True
            return np.zeros(self.observation_space.shape, dtype=np.float32), {"pipeline_idle": True}
        obs, info = self.env.reset(seed=seed, options=options)
        if info.get("skipped_terminal_connections"):
            raise RuntimeError("Finite scene bank had a zero-decision battle; refusing silent scene duplication")
        self.scene_seed = self.base.scenario_bank[self.completed]["seed"]
        self.terminal_pending = bool(info.get("terminal_only"))
        self.reset_observation = obs
        return obs, info

    def action_masks(self):
        if self.idle or self.terminal_pending:
            mask = np.zeros(self.action_space.n, dtype=bool)
            mask[0] = True
            return mask
        return self.env.action_masks()

    def step(self, action):
        if self.idle:
            return np.zeros(self.observation_space.shape, dtype=np.float32), 0.0, False, False, {"pipeline_idle": True}
        if self.terminal_pending:
            state = self.base._current_state
            _, parts = self.base._calculate_reward(state, state)
            reward = parts["terminal"]
            parts = {key: 0.0 for key in parts}
            parts.update(terminal=reward, total=reward)
            obs, terminated, truncated = self.reset_observation, True, False
            info = dict(pipeline_zero_decision=True, action_taken="NONE", reward_breakdown=parts,
                        winner_side=state.get("winner_side"), termination_reason=state.get("termination_reason"),
                        agent_won=state.get("winner_side") == self.base.agent_side,
                        protocol_error=False, action_was_valid=True)
            self.terminal_pending = False
        else:
            obs, reward, terminated, truncated, info = self.env.step(action)
        info["scene_seed"] = self.scene_seed
        if terminated or truncated:
            self.completed += 1
        info["batch_complete"] = self.completed == self.quota
        return obs, reward, terminated, truncated, info

    def worker_identity(self):
        return dict(worker_pid=os.getpid(), engine_pid=self.base.engine_pid,
                    port=self.base._server_sock.getsockname()[1], quota=self.quota)

    def close(self):
        if not self.closed:
            self.closed = True
            self.manager.__exit__(None, None, None)


def make_finite_env(scene_file, side, reward_version, schema, resource_spec=None):
    # A top-level callable/arguments are spawn-safe on Windows.
    return FiniteBattleEnv(scene_file, side, reward_version, schema, resource_spec)


def remove_rollout_padding(buffer, valid):
    """GAE is computed on intact per-worker trajectories first, then padding is removed."""
    mask = buffer.swap_and_flatten(np.asarray(valid, dtype=bool)[..., None]).ravel()
    for name in ("observations", "actions", "values", "log_probs", "advantages", "returns", "action_masks"):
        setattr(buffer, name, buffer.swap_and_flatten(getattr(buffer, name))[mask].copy())
    buffer.n_envs = 1
    buffer.buffer_size = buffer.pos = int(mask.sum())
    buffer.full = buffer.generator_ready = True
    return int(mask.size - mask.sum())


def parallel_train_update(model, directory, side, update_index, scenes, learning_rate,
                          entropy_coef, reward_version, envs, budget):
    import time
    from functools import partial
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    from train_curriculum import TrainingLog, write_json
    from train_stage2 import perspective_scenes, reset_inactive_side_optimizer_state, validate_training_run
    from train_ppo import configure_chinese_tensorboard, _model_state_is_finite
    from release_gate import require_training_mix
    from vt2_observation import SPELL_OBS_DIM, SPELL_OBS_SCHEMA, OBS_SCHEMA

    started = time.perf_counter()
    scenes = perspective_scenes(scenes, side)
    if not scenes or envs < 1:
        raise ValueError("Training requires non-empty scenes and positive envs")
    require_training_mix(model, scenes)
    count = min(len(scenes), budget.choose_envs(envs) if budget else envs)
    schema = SPELL_OBS_SCHEMA if model.observation_space.shape == (SPELL_OBS_DIM,) else OBS_SCHEMA
    factories = []
    for rank in range(count):
        path = directory / f"train_update{update_index:02d}_{side}_worker{rank}.json"
        write_json(path, scenes[rank::count])
        factories.append(partial(make_finite_env, path, side, reward_version, schema, budget.spec if budget else None))
    vec = None
    previous_finite = getattr(model, "finite_scene_batch", False)
    try:
        vec = OwnedSubprocVecEnv(factories, start_method="spawn") if count > 1 else DummyVecEnv(factories)
        identities = vec.env_method("worker_identity")
        if len({row["port"] for row in identities}) != count:
            raise RuntimeError("Worker ports are not unique")
        # SB3 set_env deliberately disallows changing n_envs. Rebuild the buffer
        # at this update boundary (all earlier games have finished/closed).
        model.n_envs = count
        model.set_env(vec, force_reset=True)
        model.rollout_buffer = model.rollout_buffer_class(model.n_steps, model.observation_space,
                                                          model.action_space, device=model.device,
                                                          gamma=model.gamma, gae_lambda=model.gae_lambda,
                                                          n_envs=count, **model.rollout_buffer_kwargs)
        model.finite_scene_batch = True
        model.battles_per_update = len(scenes)
        model._resource_budget = budget
        reset_inactive_side_optimizer_state(model.policy, side)
        model.learning_rate = learning_rate
        model.lr_schedule = lambda _: learning_rate
        model.ent_coef = entropy_coef
        model.set_logger(configure_chinese_tensorboard(str(directory / "tensorboard"), "stage2"))
        callback = TrainingLog(directory / "training_episodes.jsonl", f"stage2/{side}")
        if budget:
            budget.poll(force=True)
        model.learn(total_timesteps=1, callback=callback, reset_num_timesteps=False)
        validate_training_run(callback.rows)
        expected = sorted(scene["seed"] for scene in scenes)
        actual = sorted(row["scene_seed"] for row in callback.rows)
        if expected != actual:
            raise RuntimeError("Finite worker scene coverage differs from the requested bank")
        if not _model_state_is_finite(model):
            raise RuntimeError("PPO produced non-finite parameters or optimizer state")
        if model.rollout_buffer.buffer_size < 2:
            raise RuntimeError("Finite scene bank contained fewer than two actual RL decisions; no PPO learning possible")
        return dict(side=side, battles=len(actual), wins=sum(row["win"] for row in callback.rows),
                    mean_reward=float(np.mean([row["reward"] for row in callback.rows])),
                    mean_length=float(np.mean([row["length"] for row in callback.rows])),
                    timesteps=model.num_timesteps, envs=count, workers=identities,
                    elapsed_seconds=time.perf_counter() - started,
                    memory_plan=budget.last_plan if budget else None,
                    learning=getattr(model, "last_learning_audit", {}), scene_seeds=actual,
                    zero_decision_battles=sum(row.get("zero_decision", False) for row in callback.rows),
                    action_counts={key: sum(row["actions"].get(key, 0) for row in callback.rows)
                                   for key in ("SKIP", "MOVE", "ATTACK", "SPELLCAST")})
    finally:
        model.finite_scene_batch = previous_finite
        model._resource_budget = None  # Do not serialize live resource monitoring state.
        if vec is not None:
            vec.close()
        if getattr(model, "_logger", None) is not None:
            model.logger.close()
