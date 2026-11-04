"""Real MaskablePPO smoke training: --fresh --battles 100 [--self-play]."""
import argparse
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

from fheroes2_env import Fheroes2Env
from train_ppo import (BattleBatchMaskablePPO, Fheroes2SB3Wrapper, _model_state_is_finite,
                       predict_state_action, save_model_metadata, validate_model_spaces)


class CheckBattles(BaseCallback):
    def __init__(self):
        super().__init__()
        self.battles = 0

    def _on_step(self):
        assert np.isfinite(self.locals["new_obs"]).all()
        assert (np.abs(self.locals["new_obs"]) <= 1).all()
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            assert not info.get("protocol_error"), info
            assert info.get("action_was_valid"), info
            assert info.get("last_action_feedback", {}).get("status") not in ("fallback", "rejected"), info
            assert not info.get("TimeLimit.truncated"), info
            if done:
                assert info["winner_side"] in ("attacker", "defender", "draw"), info
                terminal = info["reward_breakdown"]["terminal"]
                assert terminal == (500 if info["winner_side"] == "defender" else -500 if info["winner_side"] == "attacker" else 0), info
                self.battles += 1
        return True


def main(battles, self_play, fresh, output):
    if not fresh or battles <= 0 or battles % 10:
        raise ValueError("Use --fresh and a positive multiple of 10 battles")
    torch.set_num_threads(1)
    logging.getLogger("fheroes2_env").setLevel(logging.WARNING)
    root = Path(__file__).resolve().parents[2]
    exe = Path(os.environ.get("FHEROES2_EXE", root / "build/Release/fheroes2.exe"))
    env = Fheroes2Env(port=0, agent_side="defender", self_play=self_play, accept_timeout=30, recv_timeout=30)
    wrapper = Fheroes2SB3Wrapper(env)
    vec_env = DummyVecEnv([lambda: wrapper])
    child_env = os.environ.copy()
    child_env.update(FHEROES2_RL_PORT=str(env._server_sock.getsockname()[1]), FHEROES2_RL_SIDE="both" if self_play else "defender",
                     FHEROES2_RL_AUTO_LOOP="1", FHEROES2_RL_VERIFY_OBSERVATION="1")
    proc = None
    try:
        model = BattleBatchMaskablePPO("MlpPolicy", vec_env, n_steps=64, batch_size=32, n_epochs=1,
            seed=42, device="cpu", policy_kwargs=dict(net_arch=dict(pi=[512, 256], vf=[512, 256])))
        if self_play:
            env.set_inference_fn(lambda state: predict_state_action(model, state))
        proc = subprocess.Popen([str(exe)], cwd=exe.parent, env=child_env,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        callback = CheckBattles()
        started = time.perf_counter()
        for _ in range(battles // 10):
            model.learn(total_timesteps=1, callback=callback, reset_num_timesteps=False)
            assert _model_state_is_finite(model)
            print(f"{callback.battles}/{battles} battles; updates={model.battle_batch_update}; steps={model.num_timesteps}", flush=True)
        assert callback.battles == battles
        assert model.battle_batch_update == battles // 10
        model_path = root / "build" / ("vt2_selfplay_smoke" if self_play else "vt2_rule_smoke")
        model.save(str(model_path))
        save_model_metadata(str(model_path))
        validate_model_spaces(BattleBatchMaskablePPO.load(str(model_path), device="cpu"))
        result = dict(schema_version="vt2", battles=battles, updates=model.battle_batch_update,
                      steps=model.num_timesteps, seconds=time.perf_counter() - started, self_play=self_play,
                      protocol_errors=0, fallbacks=0, finite_model=True)
        result["steps_per_second"] = result["steps"] / result["seconds"]
        print(json.dumps(result), flush=True)
        if output:
            Path(output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    finally:
        vec_env.close()
        if proc:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--battles", type=int, default=100)
    parser.add_argument("--self-play", action="store_true")
    parser.add_argument("--output")
    main(**vars(parser.parse_args()))
