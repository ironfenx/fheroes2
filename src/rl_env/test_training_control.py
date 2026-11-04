"""Exercise pause/resume/stop across processes, including a partial packet."""
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time

from training_control import TrainingControl, TrainingStopped, atomic_json, request


def wait_until(predicate, seconds=10):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError("Control acknowledgement timed out")


def check_windows_reader_lock():
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                  wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]

    def lock(path):
        handle = kernel.CreateFileW(str(path), 0x80000000, 1, None, 3, 0, None)
        assert handle != ctypes.c_void_p(-1).value, ctypes.get_last_error()
        return handle

    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        path = directory / "reader.json"
        atomic_json(path, {"value": 1})
        handle = lock(path)
        release = threading.Timer(.2, kernel.CloseHandle, args=(handle,))
        release.start()
        try:
            atomic_json(path, {"value": 2})
        finally:
            release.join()
        assert json.loads(path.read_text())["value"] == 2
        control = TrainingControl(directory)
        handle = lock(control.status_path)
        try:
            control._publish()  # A longer reader lock must not kill training.
            assert control._status_write_failed
            request(directory, "stop")
            try:
                control.poll("locked status stop")
            except TrainingStopped:
                atomic_json(directory / "checkpoint.json", {"saved": True})
            else:
                raise AssertionError("Locked status prevented stop acknowledgement")
        finally:
            kernel.CloseHandle(handle)
            control.close("stopped")
        assert not control._status_write_failed
        assert json.loads(control.status_path.read_text())["state"] == "stopped"
        assert (directory / "checkpoint.json").exists()


def main():
    check_windows_reader_lock()
    worker = '''
import json, socket, sys, time
from pathlib import Path
from training_control import TrainingControl, TrainingStopped, atomic_json
from fheroes2_env import _recv_message
p = Path(sys.argv[1])
c = TrainingControl(p)
server = socket.socket()
server.bind(("127.0.0.1", 0)); server.listen(); server.settimeout(10)
atomic_json(p / "port.json", server.getsockname()[1])
try:
    client, _ = server.accept(); client.settimeout(5)
    packet = _recv_message(client, c)
    assert packet == {"value": 42}
    n = 0
    while True:
        c.poll("test training"); n += 1
        atomic_json(p / "progress.json", n); time.sleep(.03)
except TrainingStopped:
    atomic_json(p / "checkpoint.json", n)
    c.close("stopped")
finally:
    server.close()
'''
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        proc = subprocess.Popen([sys.executable, "-X", "utf8", "-u", "-c", worker, str(directory)],
                                cwd=Path(__file__).parent, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            wait_until(lambda: (directory / "port.json").exists())
            port = json.loads((directory / "port.json").read_text())
            with socket.create_connection(("127.0.0.1", port), timeout=5) as connection:
                payload = json.dumps(dict(value=42)).encode()
                packet = struct.pack(">I", len(payload)) + payload
                connection.sendall(packet[:2])
                request(directory, "pause")
                status = lambda: json.loads((directory / "control_status.json").read_text())["state"]
                wait_until(lambda: status() == "paused")
                connection.sendall(packet[2:])
                time.sleep(.3)
                assert not (directory / "progress.json").exists(), "Paused receiver advanced"
                request(directory, "resume")
                wait_until(lambda: (directory / "progress.json").exists())
                request(directory, "pause")
                wait_until(lambda: status() == "paused")
                progress = (directory / "progress.json").read_text()
                time.sleep(.3)
                assert (directory / "progress.json").read_text() == progress
                request(directory, "resume")
                wait_until(lambda: (directory / "progress.json").read_text() != progress)
                request(directory, "pause")
                wait_until(lambda: status() == "paused")
                request(directory, "stop")
                stdout, stderr = proc.communicate(timeout=10)
                assert proc.returncode == 0, (stdout, stderr)
                assert status() == "stopped" and (directory / "checkpoint.json").exists()
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)
    print("PASS: Windows reader lock retry/recovery, stop/save while locked, partial packet pause, training freeze and resume")


if __name__ == "__main__":
    main()
