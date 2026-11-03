"""Locate the hanging scene from inside a single engine session.

Why not subprocesses: each one pays the full engine startup cost (tens of seconds), so a
per-scene timeout cannot distinguish "slow to start" from "actually hung".  Keeping one engine
alive and timing each battle isolates the real signal -- a battle whose per-step time explodes
or that never terminates.

Prints progress per battle so if the process is killed externally, the last line names the
guilty scene.  Also records the longest single step, since a battle that almost hangs is more
informative than one that never returns.
"""
import json
import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_curriculum import engine, write_json  # noqa: E402

logging.getLogger("fheroes2_env").setLevel(logging.CRITICAL)
os.environ.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER="20",
                  FHEROES2_RL_HERO_EXTRA_SPELLS="1")

MAX_STEPS = 150
SCAN = int(sys.argv[1]) if len(sys.argv) > 1 else 80

pool = json.loads(Path("runs/random_pool_3000.json").read_text(encoding="utf-8"))
subset = pool[:SCAN]
write_json(Path("scan_scenes.json"), subset)
print("扫描 %d 个场景，单局上限 %d 步" % (len(subset), MAX_STEPS), flush=True)

slow = []
t_all = time.perf_counter()
with engine(Path("scan_scenes.json"), "defender") as ar:
    for i, scene in enumerate(subset):
        d_mon = [u["monster"] for u in scene["defender"]]
        a_mon = [u["monster"] for u in scene["attacker"]]
        cnt = scene["defender"][0]["count"]
        t0 = time.perf_counter()
        s, _ = ar.reset()
        n = 0
        worst = 0.0
        try:
            while s and not s.get("battle_over") and n < MAX_STEPS:
                v = s.get("valid_actions") or []
                if not v:
                    print("局%d 无合法动作 @步%d  守%s 攻%s" % (i, n, d_mon, a_mon), flush=True)
                    break
                ts = time.perf_counter()
                s, _, d, _, _ = ar.step(v[0])
                worst = max(worst, time.perf_counter() - ts)
                n += 1
                if d:
                    break
            dur = time.perf_counter() - t0
            over = bool((s or {}).get("battle_over"))
            print("局%-3d 步%-3d 用时%5.2fs 最慢单步%5.2fs over=%s 守%s 攻%s"
                  % (i, n, dur, worst, over, d_mon, a_mon), flush=True)
            if dur > 5 or not over:
                slow.append(dict(index=i, steps=n, seconds=round(dur, 2),
                                 worst_step=round(worst, 3), over=over,
                                 defender=d_mon, attacker=a_mon, count=cnt))
        except Exception as e:
            print("局%-3d 异常 %s 守%s 攻%s" % (i, type(e).__name__, d_mon, a_mon), flush=True)
            slow.append(dict(index=i, kind="exception", error=type(e).__name__,
                             defender=d_mon, attacker=a_mon, count=cnt))
            break

total = time.perf_counter() - t_all
print("\n总用时 %.0fs  平均 %.2fs/局" % (total, total / max(1, len(subset))), flush=True)
Path("runs/scan_slow.json").write_text(
    json.dumps(dict(scanned=len(subset), total_seconds=round(total, 1), slow=slow),
               indent=1, ensure_ascii=False), encoding="utf-8")
print("慢局 %d 个，已写入 runs/scan_slow.json" % len(slow), flush=True)
