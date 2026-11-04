"""Find which random scenes hang the engine.

The 2-hour random training froze at round 5 and stayed frozen for 5.5 hours -- processes alive,
logs untouched.  A single bad scene is the likely cause: if one battle can never reach a
terminal state, the worker blocks forever waiting for a state that never arrives.

Strategy: run scenes one at a time in a subprocess with a hard timeout.  A scene that exceeds the
timeout is guilty.  We record the monster composition of every timeout so the failure pattern
can be examined (specific monsters? specific counts? many-stack boards?).

Run with --limit to check only the first N scenes; run with --all to sweep the whole pool.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable

CHILD = r'''
import json, os, sys, logging
sys.path.insert(0, r"{here}")
from pathlib import Path
from train_curriculum import engine, write_json
logging.getLogger("fheroes2_env").setLevel(logging.CRITICAL)
os.environ.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER="20",
                  FHEROES2_RL_HERO_EXTRA_SPELLS="1")
scene = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
write_json(Path(sys.argv[2]), [scene])
MAX_STEPS = 120
with engine(Path(sys.argv[2]), "defender") as ar:
    s, _ = ar.reset()
    n = 0
    while s and not s.get("battle_over") and n < MAX_STEPS:
        v = s.get("valid_actions") or []
        if not v:
            print("NO_ACTIONS at step %d" % n, flush=True)
            break
        s, _, d, _, _ = ar.step(v[0])
        n += 1
        if d:
            break
    print("DONE steps=%d over=%s winner=%s"
          % (n, (s or {{}}).get("battle_over"), (s or {{}}).get("winner_side")), flush=True)
'''.replace("{here}", str(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, default=Path("runs/random_pool_3000.json"))
    ap.add_argument("--limit", type=int, default=120)
    ap.add_argument("--timeout", type=float, default=25.0)
    ap.add_argument("--out", type=Path, default=Path("runs/hang_report.json"))
    args = ap.parse_args()

    pool = json.loads(args.pool.read_text(encoding="utf-8"))
    subset = pool[: args.limit]
    child_py = HERE / "_hang_child.py"
    child_py.write_text(CHILD, encoding="utf-8")

    stats = {"total": len(subset), "ok": 0, "timeout": 0, "error": 0,
             "hang_scenes": [], "no_action_scenes": []}
    started = time.perf_counter()

    for i, scene in enumerate(subset):
        one = HERE / "_one_scene.json"
        out = HERE / "_one_out.json"
        one.write_text(json.dumps([scene]), encoding="utf-8")
        try:
            r = subprocess.run([PY, "-X", "utf8", "-u", str(child_py), str(one), str(out)],
                               capture_output=True, text=True, timeout=args.timeout, cwd=HERE)
            txt = (r.stdout or "") + (r.stderr or "")
            if "DONE" in txt:
                stats["ok"] += 1
                if "NO_ACTIONS" in txt:
                    stats["no_action_scenes"].append(
                        dict(index=i, defender=[u["monster"] for u in scene["defender"]],
                             attacker=[u["monster"] for u in scene["attacker"]],
                             count=scene["defender"][0]["count"], note=txt.strip()[-120:]))
            else:
                stats["error"] += 1
                stats["hang_scenes"].append(
                    dict(index=i, kind="error",
                         defender=[u["monster"] for u in scene["defender"]],
                         attacker=[u["monster"] for u in scene["attacker"]],
                         count=scene["defender"][0]["count"], note=txt.strip()[-200:]))
        except subprocess.TimeoutExpired:
            stats["timeout"] += 1
            stats["hang_scenes"].append(
                dict(index=i, kind="timeout",
                     defender=[u["monster"] for u in scene["defender"]],
                     attacker=[u["monster"] for u in scene["attacker"]],
                     count=scene["defender"][0]["count"], note="exceeded %.0fs" % args.timeout))
        if (i + 1) % 20 == 0:
            el = time.perf_counter() - started
            print("进度 %d/%d  ok=%d  timeout=%d  error=%d  用时 %.0fs"
                  % (i + 1, len(subset), stats["ok"], stats["timeout"], stats["error"], el),
                  flush=True)

    stats["seconds"] = round(time.perf_counter() - started, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")

    print("\n=== 汇总 ===")
    print("总数 %d  ok %d  超时 %d  错误 %d  用时 %.0fs"
          % (stats["total"], stats["ok"], stats["timeout"], stats["error"], stats["seconds"]))
    for h in stats["hang_scenes"][:10]:
        print("  卡死 #%d 守%s 攻%s 数量%d  %s"
              % (h["index"], h["defender"], h["attacker"], h["count"], h["note"][:60]))


if __name__ == "__main__":
    main()
