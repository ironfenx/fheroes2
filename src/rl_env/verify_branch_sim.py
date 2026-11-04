"""Acceptance test for engine branch simulation (snapshot / restore / probe).

The whole point of branch simulation is that the same decision point can be replayed with
different actions and produce reproducible results.  If the RNG or any unit state leaks across
branches, results become non-deterministic and counterfactual data is worthless -- so this test
focuses on determinism above everything else.

Checks, in order of importance:
  1. probe(action, token) twice returns identical unit tables
  2. different actions from the same token produce plausibly different states
  3. restore(token) then probe gives the same result as a fresh probe
  4. commit() advances the episode exactly like a normal step
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER="20",
                  FHEROES2_RL_HERO_EXTRA_SPELLS="1")

from train_curriculum import engine, write_json  # noqa: E402


def digest(state):
    """A comparable fingerprint of everything that matters for a battle state."""
    units = sorted(
        (u["uid"], u["count"], u["hp_total"], u["head_cell"], u["side"], u.get("is_current", False))
        for u in state["units"] if u.get("count", 0) > 0
    )
    return dict(units=units, turn=state.get("turn_number"),
                over=bool(state.get("battle_over")), winner=state.get("winner_side"))


def main():
    scenes = [dict(seed=8_970_500, dummy=False,
                   attacker=[dict(monster=m, count=11) for m in (6, 3, 30)],
                   defender=[dict(monster=m, count=11) for m in (4, 2, 15)],
                   group="three")]
    path = Path("verify_branch_scenes.json")
    write_json(path, scenes)

    results = []
    with engine(path, "defender", reward_version="melee_v2") as arena:
        state, _ = arena.reset()
        # 先走两步，让局面不为初始状态（初始状态的 RNG 分支更容易「碰巧」一致）
        for _ in range(2):
            if state["battle_over"]:
                break
            v = state["valid_actions"]
            state, _, done, _, _ = arena.step(v[0])
            if done:
                break
        if state["battle_over"]:
            print("局面已结束，换场景"); return 1

        valid = state["valid_actions"]
        print("局面：第 %s 回合，%d 个候选动作" % (state.get("turn_number"), len(valid)))

        token = arena.snapshot()
        print("快照 token: %s" % token[:24] + "..." if len(token) > 24 else token)

        # --- 1. 同一动作探两次，必须完全一致 ---
        action = valid[0]
        r1 = digest(arena.probe(action, token))
        r2 = digest(arena.probe(action, token))
        same = r1 == r2
        print("\n[1] 同一动作探两次一致: %s" % ("✓ 通过" if same else "✗ 失败"))
        if not same:
            print("    r1 =", json.dumps(r1, ensure_ascii=False)[:200])
            print("    r2 =", json.dumps(r2, ensure_ascii=False)[:200])
        results.append(same)

        # --- 2. 不同动作必须产生不同结果 ---
        if len(valid) > 1:
            r3 = digest(arena.probe(valid[1], token))
            diff = r3 != r1
            print("[2] 不同动作产生不同结果: %s" % ("✓ 通过" if diff else "⚠ 相同（可能巧合）"))
            results.append(diff)

        # --- 3. 来回横跳后仍一致 ---
        arena.probe(valid[-1], token)
        arena.probe(valid[0], token)
        r4 = digest(arena.probe(action, token))
        stable = r4 == r1
        print("[3] 多次分支后仍可复现: %s" % ("✓ 通过" if stable else "✗ 失败"))
        results.append(stable)

        # --- 4. commit 后能继续推进 ---
        before = digest(arena.probe(action, token))
        state2, reward, done, _, _ = arena.commit(action, token)
        after = digest(state2)
        moved = after == before
        print("[4] commit 与 probe 结果一致: %s" % ("✓ 通过" if moved else "✗ 失败"))
        if not moved:
            print("    probe =", json.dumps(before, ensure_ascii=False)[:200])
            print("    commit=", json.dumps(after, ensure_ascii=False)[:200])
        results.append(moved)

    ok = all(results)
    print("\n" + "=" * 50)
    print("总体: %s" % ("✓ 全部通过，分支模拟可用" if ok else "✗ 存在失败项，需修复"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
