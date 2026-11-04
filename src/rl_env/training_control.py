"""Cooperative pause/resume/stop at safe training and evaluation boundaries."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import sys
import time
import uuid


class TrainingStopped(Exception):
    """The runner must save its model and leave its engine context normally."""


def atomic_json(path, value):
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    payload = json.dumps(value, ensure_ascii=False, indent=2)
    # Windows readers can briefly deny replacement; retain atomic publication.
    for attempt in range(21):
        try:
            temporary.write_text(payload, encoding="utf-8")
            temporary.replace(path)
            return
        except PermissionError:
            if os.name != "nt" or attempt == 20:
                raise
            time.sleep(.05)


class TrainingControl:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.command_path = self.directory / "control.json"
        self.status_path = self.directory / "control_status.json"
        self.state, self.phase = "running", "starting"
        self._mtime = self.command_path.stat().st_mtime_ns if self.command_path.exists() else None
        self._last_status = 0.0
        self._status_write_failed = False
        self._old_signals = {}
        for sig in (signal.SIGINT, getattr(signal, "SIGBREAK", signal.SIGTERM)):
            self._old_signals[sig] = signal.signal(sig, self._stop_signal)
        self._publish()
        print(f"训练控制目录：{self.directory}\n"
              "按键：P 暂停 | R 继续 | Q 终止并保存。Ctrl+C 也会终止并保存。\n"
              'Other CMD: python training_control.py pause|resume|stop --run-dir "RUN_DIRECTORY"', flush=True)

    def _stop_signal(self, signum, frame):
        self.state = "stopping"

    def _publish(self):
        try:
            atomic_json(self.status_path, dict(pid=os.getpid(), state=self.state, phase=self.phase,
                                             updated=datetime.now().isoformat(), run_dir=str(self.directory)))
        except PermissionError:
            if os.name != "nt" or not self.status_path.exists():
                raise
            if not self._status_write_failed:
                print("Control status file is locked; command polling continues and publication will retry.", flush=True)
            self._status_write_failed = True
        else:
            if self._status_write_failed:
                print("Control status publication recovered.", flush=True)
            self._status_write_failed = False
        self._last_status = time.monotonic()

    def poll(self, phase=None):
        if phase is not None:
            self.phase = phase
        while True:
            command = None
            if sys.stdin.isatty() and os.name == "nt":
                import msvcrt
                while msvcrt.kbhit():
                    command = {"p": "pause", "r": "resume", "q": "stop"}.get(msvcrt.getwch().lower(), command)
            try:
                mtime = self.command_path.stat().st_mtime_ns
                if mtime != self._mtime:
                    request = json.loads(self.command_path.read_text(encoding="utf-8"))
                    command = request["command"]
                    self._mtime = mtime
            except FileNotFoundError:
                pass
            except PermissionError:
                if os.name != "nt":
                    raise
                # Keep the request unacknowledged and read it at the next poll.
                pass
            previous = self.state
            if self.state != "stopping":
                self.state = {"pause": "paused", "resume": "running", "stop": "stopping"}.get(command, self.state)
            if self.state != previous:
                print(f"Control: {self.state} ({self.phase})", flush=True)
            if self.state != previous or time.monotonic() - self._last_status >= 2:
                self._publish()
            if self.state == "stopping":
                self._publish()
                raise TrainingStopped()
            if self.state != "paused":
                return
            time.sleep(0.1)

    def close(self, state="finished"):
        self.state = state
        self._publish()
        for sig, handler in self._old_signals.items():
            signal.signal(sig, handler)


def request(directory, command):
    directory = Path(directory).resolve()
    if not (directory / "control_status.json").is_file():
        raise ValueError(f"No controllable run at {directory}")
    status = json.loads((directory / "control_status.json").read_text(encoding="utf-8"))
    if status["state"] not in ("running", "paused", "stopping"):
        raise ValueError(f"Run already {status['state']}: {directory}")
    atomic_json(directory / "control.json", dict(command=command, request_id=uuid.uuid4().hex,
                                               requested=datetime.now().isoformat()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=("pause", "resume", "stop", "status"))
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    directory = args.run_dir
    if directory is None:
        running = []
        for path in (Path(__file__).parent / "runs").glob("*/control_status.json"):
            status = json.loads(path.read_text(encoding="utf-8"))
            if status["state"] in ("running", "paused", "stopping"):
                if (datetime.now() - datetime.fromisoformat(status["updated"])).total_seconds() < 120:
                    running.append(path)
        if len(running) > 1 and args.command is None:
            for i, path in enumerate(running, 1):
                print(f"{i}. {path.parent.name}")
            selection = input("选择训练编号：").strip()
            if not selection.isdigit() or not 1 <= int(selection) <= len(running):
                parser.error("Invalid run selection")
            running = [running[int(selection) - 1]]
        if len(running) != 1:
            parser.error("Specify --run-dir when there are zero or multiple active runs")
        directory = running[0].parent
    if args.command is None:
        print(f"训练：{directory}\n1 暂停\n2 继续\n3 终止并保存\n4 查看状态")
        args.command = {"1": "pause", "2": "resume", "3": "stop", "4": "status"}.get(input("Select: ").strip())
        if args.command is None:
            parser.error("Select 1..4")
    if args.command != "status":
        try:
            request(directory, args.command)
        except ValueError as error:
            parser.error(str(error))
        print(f"Requested {args.command}; the runner will acknowledge at its next safe boundary.")
    print((directory / "control_status.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
