"""把守方侧与攻方侧的搜索标签合并成一个训练集。

背景：前三轮蒸馏只采了 `--side defender`，攻方从未被覆盖。
实测引擎基准攻 0.7083 / 守 0.2917，而模型攻方只有 0.4333，
所以第四轮把两侧标签合并后一起 BC，避免只训攻方把守方洗掉。

键必须与 collect_search_labels.py 的输出一致：obs / mask / action / episode / step / side。
`side` 在采集端恒为 0，这里按来源改写（守 0 / 攻 1），便于事后分析；训练不使用该字段。
"""
import argparse
from pathlib import Path

import numpy as np

REQUIRED = ("obs", "mask", "action")


def load(path):
    with np.load(path) as d:
        return {k: np.array(d[k]) for k in d.files}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--defender", type=Path, required=True)
    ap.add_argument("--attacker", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    d = load(args.defender)
    a = load(args.attacker)

    for name, part in (("守方", d), ("攻方", a)):
        missing = [k for k in REQUIRED if k not in part]
        if missing:
            raise SystemExit("%s 标签缺少键: %s（实际有 %s）" % (name, missing, sorted(part)))

    keys = [k for k in d if k in a]
    dropped = sorted(set(d) - set(a)) + sorted(set(a) - set(d))
    merged = {k: np.concatenate([d[k], a[k]], axis=0) for k in keys}

    # 来源标记：守 0 / 攻 1
    if "side" in merged:
        merged["side"] = np.concatenate([
            np.zeros(len(d["action"]), dtype=np.int32),
            np.ones(len(a["action"]), dtype=np.int32),
        ])
    # episode 偏移，避免两侧编号重叠
    if "episode" in merged:
        offset = int(d["episode"].max()) + 1 if len(d["episode"]) else 0
        merged["episode"] = np.concatenate([
            d["episode"].astype(np.int64),
            a["episode"].astype(np.int64) + offset,
        ])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **merged)

    print("守方 %d 条 + 攻方 %d 条 = %d 条" % (len(d["action"]), len(a["action"]), len(merged["action"])))
    print("obs 形状 %s，键 %s" % (merged["obs"].shape, sorted(merged)))
    if dropped:
        print("只在单侧出现的键（已丢弃）: %s" % dropped)


if __name__ == "__main__":
    main()
