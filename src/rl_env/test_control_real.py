"""Real dual-engine PPO pause exceeding the former 60s socket timeout."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from training_control import request
from train_curriculum import sha256, RL_DIR, BattleBatchMaskablePPO, _model_state_is_finite, validate_model_spaces


def until(predicate, timeout=30):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("Real control test timed out")
        time.sleep(.1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    source = RL_DIR / "ppo_fheroes2_baseline_v002.zip"
    original = sha256(source)
    with (directory / "console.log").open("w", encoding="utf-8") as output:
        proc = subprocess.Popen([sys.executable, "-X", "utf8", "-u", "train_stage1.py", "--run-dir", str(directory),
                                 "--steps-per-round", "12000", "--rounds", "1", "--seeds", "41",
                                 "--reward-versions", "melee_stage1_b", "--validation-per-group", "1"],
                                cwd=RL_DIR, stdout=output, stderr=subprocess.STDOUT)
        status = lambda: json.loads((directory / "control_status.json").read_text(encoding="utf-8"))["state"]
        episodes = directory / "melee_stage1_b_seed41/training_episodes.jsonl"
        try:
            until(lambda: episodes.exists() and len(episodes.read_text(encoding="utf-8").splitlines()) >= 200)
            request(directory, "pause")
            until(lambda: status() == "paused")
            frozen_size = episodes.stat().st_size
            started = time.monotonic()
            while time.monotonic() - started < 65:
                assert proc.poll() is None and status() == "paused"
                assert episodes.stat().st_size == frozen_size
                time.sleep(.2)
            pause_seconds = time.monotonic() - started
            request(directory, "resume")
            until(lambda: status() == "running" and episodes.stat().st_size > frozen_size)
            request(directory, "pause")
            until(lambda: status() == "paused")
            request(directory, "stop")
            assert proc.wait(timeout=30) == 0
            assert status() == "stopped"
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
            assert manifest["status"] == "stopped" and manifest["published_model"] is None
            checkpoint = Path(manifest["interrupted_checkpoint"])
            assert checkpoint.is_file() and sha256(checkpoint) == manifest["interrupted_checkpoint_sha256"]
            restored = BattleBatchMaskablePPO.load(checkpoint, device="cpu")
            assert _model_state_is_finite(restored)
            validate_model_spaces(restored)
            assert restored.num_timesteps > 173305 and sha256(source) == original
            result = dict(passed=True, pause_seconds=pause_seconds, checkpoint=str(checkpoint),
                          restored_timesteps=restored.num_timesteps, source_unchanged=True,
                          protocol_errors=0, resume_confirmed=True, stopped_from_paused=True)
            (directory / "control_acceptance.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(json.dumps(result), flush=True)
        finally:
            if proc.poll() is None:
                try:
                    request(directory, "stop")
                    proc.wait(timeout=30)
                except (ValueError, subprocess.TimeoutExpired):
                    proc.terminate()
                    proc.wait(timeout=5)


if __name__ == "__main__":
    main()
