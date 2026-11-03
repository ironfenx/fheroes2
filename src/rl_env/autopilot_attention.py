"""Unattended B-scheme run: train, evaluate, break down by pairing, write a report.

Why this exists: the attention experiment takes over an hour, and no one is awake to poll it.
Everything the morning check needs must be produced automatically, including the per-pairing
breakdown -- judging by the overall score alone is exactly the mistake that made an earlier
report claim "defender is weak" when 3 of 5 pairings were actually stronger than the engine.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
BASE = HERE / "runs" / "bc_fixed_20261030_v7" / "large_1200.zip"
RUN = HERE / "runs" / "bc_attn_20261031_v3"
BATTLES = 250

PAIRINGS = {
    22: "半人马+矮人+独角兽",
    4: "长枪+弓手+狼",
    48: "铁人+法师+狼",
    6: "剑士+弓手+鬼",
    41: "狮鹫+十字军+德鲁伊",
}
# 2026-10-30 用 30 局/配对测得的同口径基准（模型 / 引擎）
BASELINE = {
    "半人马+矮人+独角兽": (0.29, 0.00),
    "长枪+弓手+狼": (0.60, 1.00),
    "铁人+法师+狼": (0.81, 0.10),
    "剑士+弓手+鬼": (0.48, 0.27),
    "狮鹫+十字军+德鲁伊": (0.98, 1.00),
}
BASELINE_TOTAL = 0.510


def run(cmd, log_path):
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
    return proc.returncode


def curve(run_dir):
    """Per-20-round means from the driver log."""
    text = (run_dir / "driver.log").read_text(encoding="utf-8", errors="ignore")
    wins = [int(m) for m in re.findall(r"^r\d+ defender: (\d+)/120", text, re.M)]
    out = []
    for i in range(0, len(wins), 20):
        chunk = wins[i:i + 20]
        out.append((i + 1, i + len(chunk), sum(chunk) / len(chunk) / 120))
    return out, wins


def breakdown(results_path):
    d = json.loads(results_path.read_text(encoding="utf-8"))
    agg = {}
    for e in d["defender"]["episodes"]:
        key = PAIRINGS.get(e["scenario"]["defender"][0]["monster"], "?")
        n, w = agg.get(key, (0, 0))
        agg[key] = (n + 1, w + (1 if e["win"] else 0))
    return d, {k: (n, w / n) for k, (n, w) in agg.items()}


def main():
    lines = ["# B 方案（动作间注意力）无人值守结果", ""]
    rc = 0

    lines.append("## 1. 训练")
    code = run([PY, "-X", "utf8", "-u", "train_large_policy.py", "120",
                "--resume", str(BASE), "--run-dir", str(RUN),
                "--envs", "6", "--max-cpus", "12", "--max-envs", "6",
                "--max-memory", "6G", "--priority", "below-normal",
                "--checkpoint-every", "20", "--learning-rate", "2e-5",
                "--target-kl", "0.004", "--epochs", "2", "--action-attention"],
               HERE / "attn_v3_train.log")
    if code != 0:
        lines.append("- 训练退出码 %d（详见 attn_v3_train.log）" % code)
        rc = code
    else:
        lines.append("- 训练完成")
    segs, wins = curve(RUN)
    if wins:
        lines.append("")
        lines.append("| 轮次 | 守方均值 |")
        lines.append("|---|---:|")
        for a, b, v in segs:
            lines.append("| r%d-%d | %.1f%% |" % (a, b, v * 100))
        lines.append("")
        lines.append("最后 20 轮均值 **%.1f%%**（起点 58.4%%）" % (segs[-1][2] * 100))
    else:
        lines.append("- 无曲线数据")

    ckpts = sorted(RUN.glob("large_*.zip"))
    if not ckpts:
        lines.append("")
        lines.append("**没有 checkpoint，无法评估。**")
        (HERE / "attn_v3_report.md").write_text("\n".join(lines), encoding="utf-8")
        return rc
    best = ckpts[-1]
    lines.append("")
    lines.append("最新 checkpoint：`%s`" % best.name)

    lines.append("")
    lines.append("## 2. 评估（%d 局）" % BATTLES)
    evaldir = RUN / "eval"
    code = run([PY, "-X", "utf8", "-u", "evaluate_large_policy.py",
                "--checkpoint", str(best), "--run-dir", str(evaldir),
                "--battles", str(BATTLES), "--max-cpus", "8"],
               HERE / "attn_v3_eval.log")
    if code != 0 or not (evaldir / "results.json").is_file():
        lines.append("- 评估失败，退出码 %d（详见 attn_v3_eval.log）" % code)
        (HERE / "attn_v3_report.md").write_text("\n".join(lines), encoding="utf-8")
        return code
    data, per = breakdown(evaldir / "results.json")
    dsum = data["defender"]["summary"]["three"]
    asum = data["attacker"]["summary"]["three"]
    total = (dsum["win_rate"] + asum["win_rate"]) / 2
    lines.append("")
    lines.append("| 侧 | 胜率 |")
    lines.append("|---|---:|")
    lines.append("| 守方 | %.3f |" % dsum["win_rate"])
    lines.append("| 攻方 | %.3f |" % asum["win_rate"])
    lines.append("| **合计** | **%.3f** |" % total)
    lines.append("")
    lines.append("对照 large_1200（原架构）：**%.3f** → 变化 **%+.3f**"
                 % (BASELINE_TOTAL, total - BASELINE_TOTAL))

    lines.append("")
    lines.append("## 3. 分对阵（守方）")
    lines.append("")
    lines.append("| 对阵 | 本次 | 原架构 | 变化 | 引擎 |")
    lines.append("|---|---:|---:|---:|---:|")
    for name in sorted(per, key=lambda k: -per[k][1]):
        n, wr = per[name]
        base, engine = BASELINE.get(name, (None, None))
        delta = "%+.2f" % (wr - base) if base is not None else "—"
        lines.append("| %s | **%.2f** (%d 局) | %s | %s | %s |"
                     % (name, wr, n, "%.2f" % base if base is not None else "—",
                        delta, "%.2f" % engine if engine is not None else "—"))

    focus = per.get("长枪+弓手+狼")
    lines.append("")
    lines.append("## 4. 结论")
    if focus:
        n, wr = focus
        if wr >= BASELINE["长枪+弓手+狼"][0] + 0.10:
            lines.append("- ✅ **目标对阵提升明显**：长枪+弓手+狼 %.2f → %.2f（+%.2f）"
                         % (BASELINE["长枪+弓手+狼"][0], wr, wr - BASELINE["长枪+弓手+狼"][0]))
            lines.append("- B 方案（动作间注意力）值得继续投入")
        elif wr >= BASELINE["长枪+弓手+狼"][0]:
            lines.append("- ⚠️ 目标对阵小幅提升：%.2f → %.2f，但幅度有限"
                         % (BASELINE["长枪+弓手+狼"][0], wr))
            lines.append("- 需要更长训练或更大注意力容量才能判定")
        else:
            lines.append("- ❌ **目标对阵未提升**：%.2f → %.2f" % (BASELINE["长枪+弓手+狼"][0], wr))
            lines.append("- 说明「让动作互相看一眼」不足以解决这个问题，应考虑 C 方案")
    lines.append("- 整体 %.3f vs 原架构 %.3f" % (total, BASELINE_TOTAL))

    (HERE / "attn_v3_report.md").write_text("\n".join(lines), encoding="utf-8")
    (HERE / "attn_v3_report.json").write_text(json.dumps(dict(
        checkpoint=str(best), defender=dsum, attacker=asum, total=total,
        per_pairing={k: v[1] for k, v in per.items()},
        curve=[(a, b, v) for a, b, v in segs]), indent=2), encoding="utf-8")
    return rc


if __name__ == "__main__":
    sys.exit(main())
