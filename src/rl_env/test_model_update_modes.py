"""Minimal checks for model inheritance and save-path behavior."""

import os
import tempfile
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import train_ppo


def _check_mode(root: str, mode: str) -> None:
    prefix = os.path.join(root, "model")
    source = f"{prefix}_v003.zip"
    with open(source, "wb") as model_file:
        model_file.write(b"healthy model placeholder")

    original_finder = train_ppo.find_latest_usable_model_version
    train_ppo.find_latest_usable_model_version = lambda _prefix: (3, source)
    try:
        load_path, save_path = train_ppo.prepare_model_paths(mode, prefix)
    finally:
        train_ppo.find_latest_usable_model_version = original_finder

    if mode == "overwrite":
        assert load_path == save_path == os.path.splitext(source)[0]
        assert not os.path.exists(f"{prefix}_v004.zip")
    elif mode == "versioned":
        assert load_path == save_path == f"{prefix}_v004"
        assert os.path.isfile(f"{prefix}_v004.zip")
    else:
        assert load_path is None
        assert save_path == f"{prefix}_v004"

    # Simulate saving the updated model: only overwrite mode may change source.
    if mode == "versioned":
        assert Path(f"{save_path}.zip").read_bytes() == Path(source).read_bytes()
    Path(f"{save_path}.zip").write_bytes(b"updated model")
    expected = b"updated model" if mode == "overwrite" else b"healthy model placeholder"
    assert Path(source).read_bytes() == expected


def _check_archive_selection(root: str) -> None:
    prefix = os.path.join(root, "model")
    source = f"{prefix}_v001.zip"
    # Real SB3 archives catch the regression where scanning VT1 aborted Menu B.
    for version, obs_dim, actions in ((1, 9768, 256), (2, 1443, 256), (3, 9768, 255)):
        env = train_ppo.gym.Env()
        env.observation_space = train_ppo.spaces.Box(-1, 1, shape=(obs_dim,))
        env.action_space = train_ppo.spaces.Discrete(actions)
        model = train_ppo.BattleBatchMaskablePPO(
            "MlpPolicy", env, n_steps=2, batch_size=2, device="cpu",
            policy_kwargs=dict(net_arch=dict(pi=[4], vf=[4])),
        )
        model.save(f"{prefix}_v{version:03d}")
        env.close()

    assert train_ppo.find_latest_usable_model_version(prefix) == (1, source)
    for choice, expected in (("1", "overwrite"), ("2", "versioned"), ("3", "fresh"), ("", "versioned")):
        output = StringIO()
        with patch("builtins.input", return_value=choice), redirect_stdout(output):
            assert train_ppo.select_model_update_option(prefix) == expected
        assert "[1] 继承模型并在此模型基础上覆盖式更新" in output.getvalue()
        assert "[2] 继承模型并在此模型基础上不覆盖式更新" in output.getvalue()
        assert "[3] 创建新模型" in output.getvalue()

    with patch.object(train_ppo.shutil, "copy2", side_effect=OSError("copy failed")):
        try:
            train_ppo.prepare_model_paths("versioned", prefix)
        except OSError:
            pass
        else:
            raise AssertionError("Copy failure must not silently start a fresh model")

    os.remove(source)
    assert train_ppo.find_latest_usable_model_version(prefix) == (0, None)
    for choices in (("1", "2", "3"), ("",)):
        with patch("builtins.input", side_effect=choices), redirect_stdout(StringIO()):
            assert train_ppo.select_model_update_option(prefix) == "fresh"
    for mode in ("overwrite", "versioned"):
        try:
            train_ppo.prepare_model_paths(mode, prefix)
        except ValueError as error:
            assert "--fresh" in str(error)
        else:
            raise AssertionError("Incompatible archives must not silently start a fresh model")
    assert train_ppo.prepare_model_paths("fresh", prefix) == (None, f"{prefix}_v004")


if __name__ == "__main__":
    for selected_mode in ("overwrite", "versioned", "fresh"):
        with tempfile.TemporaryDirectory() as temp_dir:
            _check_mode(temp_dir, selected_mode)
    with tempfile.TemporaryDirectory() as temp_dir:
        _check_archive_selection(temp_dir)
    print("model update mode checks passed")
