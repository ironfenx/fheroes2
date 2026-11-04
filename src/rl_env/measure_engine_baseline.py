"""用「双方都由原生 Rule AI 控制」的方式，测引擎在标准评估场景集上的固有侧别胜率。

复用 diagnose_stage2_rule_vs_rule 的 observer 观察逻辑，但场景换成
evaluate_large_policy 用的同一套 batch(800, N)，这样：
    模型守 0.725 / 攻 0.4333  ←→  引擎守 X / 攻 1-X
才有可比性。
"""
import argparse
import json
from pathlib import Path

from diagnose_stage2_rule_vs_rule import observe, summarize
from train_large_policy import batch


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--battles", type=int, default=120)
    ap.add_argument("--run-dir", type=Path, required=True)
    args = ap.parse_args()

    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)

    scenes = batch(800, args.battles)
    rows = observe(scenes, directory)
    summary = summarize(rows)

    payload = dict(
        battles=args.battles,
        scene_source="train_large_policy.batch(800, N)",
        policy="native_rule_vs_native_rule",
        summary=summary,
    )
    (directory / "engine_baseline.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
