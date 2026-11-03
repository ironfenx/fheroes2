"""Collect expert labels in chunks and merge them.

The exporter accumulates every observation in memory, so 30k battles (~14 GB) exceeded
available RAM and the process died mid-run.  Chunking keeps each child under 3 GB; the merge
concatenates the arrays in the same order the scenes were supplied.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PARTS = 6
ROOT = HERE / "runs" / "bc_30k_chunks"
OUT = HERE / "runs" / "bc_data_30k.npz"


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    obs, mask, action, episode, step, side = [], [], [], [], [], []
    for k in range(PARTS):
        target = ROOT / ("chunk%d" % k)
        if not (target / "expert.npz").is_file():
            cmd = [sys.executable, "-X", "utf8", "-u", "export_rule_actions.py",
                   "--scenarios", "narrow_part%d.json" % k,
                   "--run-dir", str(target),
                   "--hero-power", "20", "--skip-states"]
            print("chunk %d 开始" % k, flush=True)
            done = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
            if done.returncode != 0:
                print(done.stderr[-1200:], flush=True)
                raise SystemExit("chunk %d 失败" % k)
        d = np.load(target / "expert.npz")
        obs.append(d["obs"]); mask.append(d["mask"]); action.append(d["action"])
        episode.append(d["episode"]); step.append(d["step"]); side.append(d["side"])
        print("chunk %d 累计 %d 条" % (k, sum(len(a) for a in action)), flush=True)

    merged = dict(obs=np.concatenate(obs), mask=np.concatenate(mask),
                  action=np.concatenate(action), episode=np.concatenate(episode),
                  step=np.concatenate(step), side=np.concatenate(side))
    np.savez(OUT, **merged)
    print("合并完成 %d 条 -> %s" % (len(merged["action"]), OUT), flush=True)


if __name__ == "__main__":
    main()
