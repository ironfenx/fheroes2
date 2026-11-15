"""Check the battle watcher preserves fixed-name files in its working directory."""
from contextlib import contextmanager, redirect_stdout
import io
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import watch_battle


class FinishedArena:
    def reset(self):
        return {"battle_over": True, "winner_side": "defender", "units": []}, {}


class StubModel:
    pass


def main():
    with tempfile.TemporaryDirectory() as work_dir, tempfile.TemporaryDirectory() as module_dir:
        old_cwd = Path.cwd()
        old_file = watch_battle.__file__
        scene_paths = []

        @contextmanager
        def fake_engine(scene_file, **kwargs):
            scene_path = Path(scene_file)
            assert scene_path.exists()
            assert scene_path.parent != Path(work_dir)
            assert kwargs["show_window"] is True
            scene_paths.append(scene_path)
            yield FinishedArena()

        try:
            os.chdir(work_dir)
            Path("watch_scenes.json").write_text("keep scenes", encoding="utf-8")
            Path("watch_result.json").write_text("keep result", encoding="utf-8")
            watch_battle.__file__ = str(Path(module_dir) / "watch_battle.py")
            output = io.StringIO()
            with patch("sys.argv", ["watch_battle.py", "--model", "stub.zip"]), \
                    patch("stable_baselines3.common.save_util.load_from_zip_file",
                          return_value=(None, {"policy": {}}, None)), \
                    patch.object(watch_battle, "build_large_model", return_value=StubModel()), \
                    patch.object(watch_battle, "engine", side_effect=fake_engine), \
                    redirect_stdout(output):
                watch_battle.main()

            result_line = next(line for line in output.getvalue().splitlines()
                               if line.startswith("明细："))
            result_path = Path(result_line.split("：", 1)[1])
            assert result_path.exists()
            assert result_path.parent == Path(module_dir) / "runs"
            assert Path("watch_scenes.json").read_text(encoding="utf-8") == "keep scenes"
            assert Path("watch_result.json").read_text(encoding="utf-8") == "keep result"
            assert len(scene_paths) == 1 and not scene_paths[0].exists()
        finally:
            watch_battle.__file__ = old_file
            os.chdir(old_cwd)


if __name__ == "__main__":
    main()
