"""Train and validate peasants/swordsmen before expanding the action set.

Run with the existing venv. Training, validation and final-test map seeds are
disjoint. All policies use exactly the same engine scenarios and legal mask.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime
from functools import partial
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from candidate_policy import CandidateActorCriticPolicy, route_distances
from melee_env import MeleeTrainingEnv
from training_control import TrainingControl, TrainingStopped
from train_ppo import (BattleBatchMaskablePPO, Fheroes2SB3Wrapper,
                       configure_chinese_tensorboard, _model_state_is_finite,
                       find_latest_model_version, validate_model_spaces, save_model_metadata)
from vt2_observation import (encode_observation, action_masks, BOARD_OFFSET,
                             RELATION_OFFSET)

ROOT = Path(__file__).resolve().parents[2]
RL_DIR = ROOT / "src/rl_env"


def _resolve_executable():
    """定位 fheroes2 可执行文件。

    Windows 沿用原有 build/Release/fheroes2.exe（行为不变）；
    Linux（HPC）用 CMake 的默认输出 build/fheroes2。
    环境变量 FHEROES2_EXE 优先级最高，便于在集群上指向实际编译产物。
    """
    override = os.environ.get("FHEROES2_EXE")
    if override:
        return Path(override)
    if os.name == "nt":
        return ROOT / "build" / "Release" / "fheroes2.exe"
    return ROOT / "build" / "fheroes2"


EXE = _resolve_executable()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def scenarios(seed_start, n, stage, rng_seed=42, counts=(12, 20, 28, 40)):
    rng = np.random.default_rng(rng_seed)
    result = []
    for i in range(n):
        monster = (1, 6)[i % 2]
        count = int(rng.choice(counts))
        if stage == "dummy":
            dummy, ratio = True, float(rng.choice([1.0, 1.25, 1.5]))
        elif stage == "advantage":
            dummy, ratio = False, 1.25
        elif stage == "equal":
            dummy, ratio = False, 1.0
        else:
            raise ValueError(stage)
        result.append(dict(seed=seed_start + i, dummy=dummy,
                           attacker=[dict(monster=monster, count=count)],
                           defender=[dict(monster=monster, count=int(round(count * ratio)))],
                           group=f"{stage}/{'peasant' if monster == 1 else 'swordsman'}"))
    return result


def training_scenarios(stage, round_index):
    # A finite seed bank makes runs reproducible; reshuffle the complete bank
    # each round instead of restarting on the same first maps.
    bank = scenarios(100, 512, "dummy", 10)
    if stage >= 1:
        bank += scenarios(100, 512, "advantage", 20)
    if stage >= 2:
        bank += scenarios(100, 512, "equal", 30) * 4
    rng = np.random.default_rng(900 + stage * 100 + round_index)
    rng.shuffle(bank)
    return bank


@contextmanager
def engine(scene_file, agent_side="defender", control=None, diagnostics=False, reward_version=None,
           executable=None, teacher=False, observation_schema="vt2", resource_spec=None):
    if agent_side not in ("attacker", "defender", "observer", "both", "rule"):
        raise ValueError(agent_side)
    export_rule = agent_side == "rule"
    env_class = MeleeTrainingEnv
    if export_rule:
        from rule_observer import RuleObserverEnv
        env_class = RuleObserverEnv
    wire_side = "observer" if export_rule else agent_side
    base = env_class(port=0, agent_side="defender" if wire_side in ("observer", "both") else wire_side,
                     accept_timeout=120, recv_timeout=120)
    base.control = control
    if reward_version is not None:
        base.reward_version = reward_version
    base.scenario_bank = json.loads(scene_file.read_text(encoding="utf-8"))
    child_env = os.environ.copy()
    child_env.update(FHEROES2_RL_PORT=str(base._server_sock.getsockname()[1]),
                     FHEROES2_DATA=str(ROOT / "build/Release"),
                     FHEROES2_RL_SIDE=wire_side, FHEROES2_RL_AUTO_LOOP="1",
                     FHEROES2_RL_DUMMY_LOOP="0", FHEROES2_RL_SCENARIOS=str(scene_file.resolve()),
                     FHEROES2_RL_DIAGNOSTICS="1" if diagnostics else "0")
    child_env["FHEROES2_RL_TRAINING_CONTROL"] = "1" if control is not None else "0"
    child_env["FHEROES2_RL_TEACHER"] = "1" if teacher or export_rule else "0"
    child_env["FHEROES2_RL_EXPORT_ACTIONS"] = "1" if export_rule else "0"
    child_env["FHEROES2_RL_LEGACY_SPELL_OBS"] = "1" if observation_schema == "vt2" else "0"
    child_env.pop("FHEROES2_RL_VERIFY_OBSERVATION", None)
    if diagnostics:
        child_env["FHEROES2_RL_VERIFY_OBSERVATION"] = "1"
    startup = subprocess.STARTUPINFO() if os.name == "nt" else None
    if startup is not None:
        startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow = 0
    proc = None
    try:
        selected_exe = Path(executable) if executable is not None else EXE
        child_env["PATH"] = str(EXE.parent) + os.pathsep + child_env.get("PATH", "")
        proc = subprocess.Popen([str(selected_exe)], cwd=selected_exe.parent, env=child_env,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                startupinfo=startup)
        if resource_spec is not None:
            from training_resources import restrict_process
            restrict_process(proc.pid, resource_spec)
        base.engine_pid = proc.pid
        yield base
    finally:
        base.close()
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


class TrainingLog(BaseCallback):
    def __init__(self, path, stage, control=None):
        super().__init__()
        self.path, self.stage = path, stage
        self.control = control
        self.rows = []
        self.actions, self.parts = Counter(), Counter()
        self.reward = self.length = 0
        self.buffers = {}
        self.started = time.perf_counter()

    def _on_step(self):
        if self.control is not None:
            self.control.poll(f"training stage {self.stage}")
        for idx, info in enumerate(self.locals["infos"]):
            self._log_transition(idx, info)
        return True

    def _log_transition(self, idx, info):
        if info.get("pipeline_idle"):
            return
        self.actions, self.parts, self.reward, self.length = self.buffers.get(idx, (Counter(), Counter(), 0.0, 0))
        if info.get("protocol_error") or not info.get("action_was_valid", True) or info.get("last_action_feedback", {}).get("status") in ("fallback", "rejected"):
            raise RuntimeError(f"Training stopped on an invalid transition: {info}")
        self.reward += float(self.locals["rewards"][idx])
        decision = not info.get("pipeline_zero_decision", False)
        self.length += int(decision)
        if decision:
            self.actions[info["action_taken"]] += 1
        self.parts.update(info["reward_breakdown"])
        if self.logger is not None:
            self.logger.record_mean("protocol/spell_actions_dropped", info.get("spell_actions_dropped", 0))
            self.logger.record_mean("protocol/spell_actions_truncated", float(info.get("spell_actions_truncated", False)))
            self.logger.record_mean("protocol/actions_dropped", info.get("actions_dropped", 0))
        if self.locals["dones"][idx]:
            row = dict(stage=self.stage, step=self.num_timesteps, reward=self.reward,
                       length=self.length, win=bool(info["agent_won"]) and info.get("termination_reason", "army_defeated") == "army_defeated",
                       winner=info["winner_side"], env_index=idx, termination_reason=info.get("termination_reason"), actions=dict(self.actions),
                       reward_breakdown=dict(self.parts))
            if "scene_seed" in info:
                row["scene_seed"] = info["scene_seed"]
            if info.get("pipeline_zero_decision"):
                row["zero_decision"] = True
            self.rows.append(row)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            recent = self.rows[-100:]
            for key, value in {"episode/reward": self.reward, "episode/length": self.length,
                               "episode/win": row["win"], "episode/win_rate_100": np.mean([r["win"] for r in recent]),
                               **{f"reward/{k}": v for k, v in self.parts.items()}}.items():
                self.logger.record(key, value)
            if len(self.rows) % 100 == 0:
                print(f"stage={self.stage} steps={self.num_timesteps} battles={len(self.rows)} "
                      f"win100={np.mean([r['win'] for r in recent]):.1%} "
                      f"length100={np.mean([r['length'] for r in recent]):.1f} "
                      f"fps={sum(r['length'] for r in self.rows)/(time.perf_counter()-self.started):.0f}", flush=True)
            self.reward = self.length = 0
            self.actions, self.parts = Counter(), Counter()
        self.buffers[idx] = self.actions, self.parts, self.reward, self.length


def heuristic_action(state):
    # Evaluation-only reference: attack, otherwise take the shortest visible
    # path. Training never receives or copies this policy's decisions.
    actions = state["valid_actions"]
    attacks = [(i, a) for i, a in enumerate(state["action_features"]) if a["type"] == "ATTACK"]
    if attacks:
        return max(attacks, key=lambda pair: pair[1].get("expected_damage", 0) - pair[1].get("expected_retaliation", 0))[0]
    current = next(u for u in state["units"] if u["uid"] == state["current_unit_uid"])
    obs = encode_observation(state)
    board = obs[BOARD_OFFSET:RELATION_OFFSET].reshape(1, 8, 99)
    distance = route_distances(board, np.array([current["head_cell"]]))[0]
    moves = [(i, a) for i, a in enumerate(actions) if a["type"] == "MOVE"]
    return min(moves, key=lambda pair: (distance[pair[1]["target_cell"]], pair[1]["target_cell"]))[0] if moves else 0


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    result = {}
    for group, episodes in groups.items():
        opportunities = sum(r["attack_opportunities"] for r in episodes)
        result[group] = dict(battles=len(episodes), wins=sum(r["win"] for r in episodes),
                             win_rate=float(np.mean([r["win"] for r in episodes])),
                             mean_steps=float(np.mean([r["steps"] for r in episodes])),
                             mean_remaining_hp=float(np.mean([r["remaining_hp"] for r in episodes])),
                             attack_use=sum(r["attacks_when_available"] for r in episodes) / max(1, opportunities),
                             guard_losses=sum(str(r.get("termination_reason", "")).endswith("guard")
                                              and not r["win"] for r in episodes),
                             timeouts=sum(r.get("termination_reason") == "evaluation_timeout" for r in episodes),
                             terminal_reasons=dict(Counter(r.get("termination_reason", "unknown") for r in episodes)),
                             stalls=sum(r["steps"] >= 100 for r in episodes),
                             mean_reward=float(np.mean([r["reward"] for r in episodes])))
    return result


def evaluate(model, scenes, directory, name, policy="deterministic", agent_side="defender", control=None, diagnostics=False, max_steps=2000, reward_version=None, executable=None, resource_spec=None):
    if max_steps < 1:
        raise ValueError("Evaluation max_steps must be positive")
    scene_file = directory / f"{name}_scenarios.json"
    write_json(scene_file, scenes)
    rows = []
    rng = np.random.default_rng(4242)
    torch.manual_seed(4242)
    started = time.perf_counter()
    from vt2_observation import SPELL_OBS_DIM, SPELL_OBS_SCHEMA, OBS_SCHEMA, encode_spell_observation
    encoder = encode_spell_observation if model is not None and model.observation_space.shape == (SPELL_OBS_DIM,) else encode_observation
    with engine(scene_file, agent_side, control, diagnostics=diagnostics,
                reward_version=reward_version, executable=executable, resource_spec=resource_spec,
                observation_schema=SPELL_OBS_SCHEMA if encoder is encode_spell_observation else OBS_SCHEMA) as base:
        for episode_index, scene in enumerate(scenes):
            state, reset_info = base.reset()
            assert not reset_info["skipped_terminal_connections"], "Scenario was skipped"
            assert [u["monster_id"] for u in state["units"]] == [t["monster"] for t in scene["attacker"] + scene["defender"]]
            initial_hash = hashlib.sha256(encode_observation(state).tobytes()).hexdigest()
            initial = state.get("battle_initial_state", state)
            layout = [{k: c[k] for k in ("index", "blocked", "is_moat", "defense_condition", "gate_passable")} for c in initial["board_cells"]]
            layout_hash = hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()
            reward = opportunities = attack_choices = 0
            counts = Counter()
            for step in range(max_steps):
                if control is not None:
                    control.poll(name)
                mask = action_masks(state)
                if policy == "random":
                    index = int(rng.choice(np.flatnonzero(mask)))
                elif policy == "heuristic":
                    index = heuristic_action(state)
                elif policy == "wait_attack":
                    index = heuristic_action(state) if any(a["type"] == "ATTACK" for a in state["valid_actions"]) else 0
                else:
                    index = int(model.predict(encoder(state), action_masks=mask,
                                              deterministic=policy == "deterministic")[0])
                assert mask[index] and index < len(state["valid_actions"])
                action = state["valid_actions"][index]
                available = any(a["type"] == "ATTACK" for a in state["valid_actions"])
                opportunities += available
                attack_choices += available and action["type"] == "ATTACK"
                counts[action["type"]] += 1
                state, r, done, truncated, info = base.step(action)
                assert not truncated and not info["protocol_error"], info
                assert not info.get("invalid_action", False), info
                assert info["last_action_feedback"].get("status") not in ("fallback", "rejected"), info
                reward += r
                if done:
                    break
            else:
                # A policy stall is a failed episode, not a protocol failure or
                # an engine victory. Disconnect before accepting the next scene.
                base._close_client()
                info = dict(info, agent_won=False, winner_side=None)
            reason = state.get("termination_reason", "unknown") if done else "evaluation_timeout"
            row = dict(group=scene["group"], seed=scene["seed"], scenario=scene,
                       win=info["agent_won"] and reason == "army_defeated", winner=info["winner_side"], steps=step + 1,
                       turns=state["turn_number"], reward=reward, initial_obs_sha256=initial_hash,
                       layout_sha256=layout_hash,
                       remaining_hp=sum(u["hp_total"] for u in state["units"] if u["side"] == agent_side) / base.initial_hp[agent_side],
                       agent_side=agent_side, termination_reason=reason,
                       attack_opportunities=opportunities, attacks_when_available=attack_choices,
                       actions=dict(counts))
            rows.append(row)
            # Keep completed evidence even if a later episode/process fails.
            with (directory / f"{name}_episodes.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            if (episode_index + 1) % 100 == 0:
                print(f"{name}: {episode_index + 1}/{len(scenes)} battles", flush=True)
    result = dict(policy=policy, summary=summarize(rows), episodes=rows,
                  seconds=time.perf_counter() - started, protocol_errors=0, fallbacks=0,
                  invalid_actions=0, truncated=0,
                  timeouts=sum(r["termination_reason"] == "evaluation_timeout" for r in rows))
    write_json(directory / f"{name}.json", result)
    print(f"{name}: {json.dumps(result['summary'], ensure_ascii=False)}", flush=True)
    return result


def passed(stage, summary, reference):
    for monster in ("peasant", "swordsman"):
        dummy = summary[f"dummy/{monster}"]
        if dummy["win_rate"] < 0.98 or dummy["attack_use"] < 0.95 or dummy["mean_steps"] > 25 or dummy["stalls"]:
            return False
        if stage >= 1:
            advantage = summary[f"advantage/{monster}"]
            if advantage["win_rate"] < 0.90 or advantage["stalls"]:
                return False
        if stage >= 2:
            equal = summary[f"equal/{monster}"]
            if equal["win_rate"] + 1e-9 < max(0.60, reference[f"equal/{monster}"]["win_rate"] - 0.05) or equal["stalls"]:
                return False
    return True


def stronger_reference(forward, wait):
    reference = dict(forward)
    for group, values in wait.items():
        if values["win_rate"] > reference[group]["win_rate"]:
            reference[group] = values
    return reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--steps-per-round", type=int, default=12000)
    parser.add_argument("--max-rounds", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--entropy-coef", type=float, default=0.02)
    parser.add_argument("--validation-per-group", type=int, default=32)
    parser.add_argument("--test-per-group", type=int, default=100)
    parser.add_argument("--test-seed-start", type=int, default=10000)
    parser.add_argument("--force-final-stage", action="store_true",
                        help="Run at least one stage-2 training round, even if a resumed model already passes validation")
    parser.add_argument("--evaluate-only", type=Path)
    args = parser.parse_args()
    if min(args.steps_per_round, args.max_rounds, args.validation_per_group, args.test_per_group) < 1:
        parser.error("All run sizes must be positive")
    if args.validation_per_group > 500 or args.test_per_group > 500 or args.test_seed_start < 10000:
        parser.error("Each group has at most 500 battles; test seeds must start at 10000 or above")
    if args.learning_rate <= 0 or args.entropy_coef < 0:
        parser.error("Learning rate must be positive and entropy coefficient nonnegative")
    torch.set_num_threads(1)
    logging.getLogger("fheroes2_env").setLevel(logging.ERROR)
    directory = (args.run_dir or RL_DIR / "runs" / datetime.now().strftime("melee_%Y%m%d_%H%M%S")).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    validation = sum([scenarios(1000 + i * 1000, args.validation_per_group * 2, stage, 70 + i)
                      for i, stage in enumerate(("dummy", "advantage", "equal"))], [])
    final_test = sum([scenarios(args.test_seed_start + i * 1000, args.test_per_group * 2, stage, 80 + i)
                      for i, stage in enumerate(("dummy", "advantage", "equal"))], [])
    if args.evaluate_only:
        model = BattleBatchMaskablePPO.load(args.evaluate_only, device="cpu")
        control = TrainingControl(directory)
        status = "finished"
        try:
            evaluate(model, final_test, directory, "evaluation", control=control)
        except TrainingStopped:
            status = "stopped"
        except BaseException:
            status = "failed"
            raise
        finally:
            control.close(status)
        return
    old_path = RL_DIR / "ppo_fheroes2_baseline_v001.zip"
    old_hash = sha256(old_path) if old_path.exists() else None
    manifest = dict(started=datetime.now().isoformat(), status="training", reward_version=MeleeTrainingEnv.reward_version,
                    source_model=str(args.resume) if args.resume else None, old_model_sha256=old_hash,
                    source_model_sha256=sha256(args.resume) if args.resume else None,
                    executable_sha256=sha256(EXE), torch_seed=42, training_map_seeds=[100, 611],
                    validation_map_seeds=[[1000, 1000 + len(validation)//3 - 1], [2000, 2000 + len(validation)//3 - 1], [3000, 3000 + len(validation)//3 - 1]],
                    test_map_seeds=[[args.test_seed_start + i * 1000, args.test_seed_start + i * 1000 + len(final_test)//3 - 1] for i in range(3)],
                    arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    rounds=[], completed_stages=[])
    write_json(directory / "manifest.json", manifest)
    model = BattleBatchMaskablePPO.load(args.resume, device="cpu", learning_rate=args.learning_rate,
                                      ent_coef=args.entropy_coef) if args.resume else None
    if model is not None and not isinstance(model.policy, CandidateActorCriticPolicy):
        raise ValueError("Curriculum resume requires a candidate-policy model; preserve older MLPs as baselines")
    if model is not None:
        validate_model_spaces(model)
    control = TrainingControl(directory)
    run_evaluation = partial(evaluate, control=control)
    try:
        forward_reference = run_evaluation(None, validation, directory, "validation_heuristic", "heuristic")
        wait_reference = run_evaluation(None, [s for s in validation if s["group"].startswith("equal/")],
                                        directory, "validation_wait_attack", "wait_attack")
        reference = stronger_reference(forward_reference["summary"], wait_reference["summary"])
        manifest["acceptance"] = dict(dummy_win=0.98, attack_use=0.95, dummy_mean_steps=25,
                                      advantage_win=0.90, equal_win_floor=0.60,
                                      maximum_deficit_to_stronger_reference=0.05,
                                      stalls_allowed=0, minimum_stall_steps=100,
                                      stronger_reference=reference)
        initial_validation = run_evaluation(model, validation, directory, "resume_validation") if model is not None else None
        for stage in range(3):
            if initial_validation is not None and passed(stage, initial_validation["summary"], reference) and not (stage == 2 and args.force_final_stage):
                manifest["completed_stages"].append(stage)
                continue
            for round_index in range(args.max_rounds):
                scene_file = directory / f"train_stage{stage}_round{round_index}.json"
                write_json(scene_file, training_scenarios(stage, round_index))
                with engine(scene_file, control=control) as base:
                    vec = DummyVecEnv([lambda: Fheroes2SB3Wrapper(base)])
                    if model is None:
                        model = BattleBatchMaskablePPO(CandidateActorCriticPolicy, vec, n_steps=1024,
                                                       battles_per_update=64, batch_size=128,
                                                       learning_rate=args.learning_rate, n_epochs=6, gamma=0.99,
                                                       ent_coef=args.entropy_coef, seed=42, device="cpu", verbose=0)
                    else:
                        model.set_env(vec)
                    model.set_logger(configure_chinese_tensorboard(str(directory / "tensorboard"), f"stage{stage}"))
                    # Keep the console compact; detailed PPO statistics still
                    # go to TensorBoard at every complete battle batch.
                    model.logger.output_formats = [o for o in model.logger.output_formats if o.__class__.__name__ != "HumanOutputFormat"]
                    callback = TrainingLog(directory / "training_episodes.jsonl", stage, control)
                    model.learn(total_timesteps=args.steps_per_round, callback=callback, reset_num_timesteps=False)
                    checkpoint = directory / f"stage{stage}_round{round_index}.zip"
                    assert _model_state_is_finite(model)
                    model.save(checkpoint)
                    model.save(directory / "latest.zip")
                    model.logger.close()
                    vec.close()
                result = run_evaluation(model, validation, directory, f"validation_stage{stage}_round{round_index}")
                accepted = passed(stage, result["summary"], reference)
                manifest["rounds"].append(dict(stage=stage, round=round_index, timesteps=model.num_timesteps,
                                                checkpoint=str(checkpoint), validation=result["summary"], passed=accepted))
                write_json(directory / "manifest.json", manifest)
                if accepted:
                    manifest["completed_stages"].append(stage)
                    initial_validation = result
                    break
            else:
                manifest["status"] = "validation_not_passed"
                print(f"Stage {stage} did not pass. Saved model and diagnostics; expansion remains disabled.", flush=True)
                raise SystemExit(2)
        test = run_evaluation(model, final_test, directory, "final_test")
        heuristic = run_evaluation(None, final_test, directory, "final_test_heuristic", "heuristic")
        wait = run_evaluation(None, [s for s in final_test if s["group"].startswith("equal/")],
                        directory, "final_test_wait_attack", "wait_attack")
        sampled = run_evaluation(model, final_test, directory, "final_test_stochastic", "stochastic")
        for other in (heuristic, sampled):
            assert [r["initial_obs_sha256"] for r in test["episodes"]] == [r["initial_obs_sha256"] for r in other["episodes"]], "Baseline scenarios do not match"
        assert [r["initial_obs_sha256"] for r in test["episodes"] if r["group"].startswith("equal/")] == [r["initial_obs_sha256"] for r in wait["episodes"]], "Wait baseline scenarios do not match"
        test_reference = stronger_reference(heuristic["summary"], wait["summary"])
        manifest["test_passed"] = passed(2, test["summary"], test_reference)
        manifest["stochastic_test"] = sampled["summary"]
        manifest["test_passed"] &= passed(2, sampled["summary"], test_reference)
        manifest["final_test"] = test["summary"]
        if manifest["test_passed"]:
            random_result = run_evaluation(None, final_test, directory, "final_test_random", "random")
            assert [r["initial_obs_sha256"] for r in test["episodes"]] == [r["initial_obs_sha256"] for r in random_result["episodes"]], "Random baseline scenarios do not match"
            prefix = str(RL_DIR / "ppo_fheroes2_baseline")
            version = find_latest_model_version(prefix)[0] + 1
            promoted = Path(f"{prefix}_v{version:03d}.zip")
            model.save(promoted)
            save_model_metadata(str(promoted.with_suffix("")))
            manifest["promoted_model"] = str(promoted)
            manifest["promoted_sha256"] = sha256(promoted)
            manifest["status"] = "complete"
            print(f"PROMOTED {promoted} steps={model.num_timesteps}", flush=True)
        else:
            manifest["status"] = "test_not_passed"
        assert old_hash is None or sha256(old_path) == old_hash, "Original model changed"
        if not manifest["test_passed"]:
            raise SystemExit(2)
    except (TrainingStopped, KeyboardInterrupt):
        manifest["status"] = "stopped"
        if model is not None and _model_state_is_finite(model):
            checkpoint = directory / "interrupted.zip"
            model.save(checkpoint)
            save_model_metadata(str(checkpoint.with_suffix("")))
            manifest["interrupted_checkpoint"] = str(checkpoint)
            print(f"Stopped; resumable checkpoint: {checkpoint}", flush=True)
    except BaseException:
        if manifest["status"] == "training":
            manifest["status"] = "failed"
        raise
    finally:
        manifest["finished"] = datetime.now().isoformat()
        manifest["timesteps"] = model.num_timesteps if model is not None else 0
        write_json(directory / "manifest.json", manifest)
        control.close("stopped" if manifest["status"] == "stopped" else "finished" if manifest["status"] == "complete" else "failed")


if __name__ == "__main__":
    main()
