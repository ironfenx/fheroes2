"""开游戏窗口，让模型接管一方，观看（或单步控制）一局真实战斗。

原理：fheroes2 引擎启动时读取环境变量 FHEROES2_RL_PORT，战斗一开始就主动连到
Python 的 TCP 服务端。引擎在等 Python 发动作时是阻塞的，所以：
  - 默认模式：AI 自动连续行动；
  - --step 模式：每一步等你按回车才行动（游戏画面会停在原地等你）。

场景两种：
  - 默认：与训练/评估同一批固定对阵（保证观战内容和报告数字同源）；
  - --random：从全部 66 种兵里分档随机抽 3v3，每局都不一样。

用法示例：
    python watch_battle.py --model models/battle-ai-0650.zip --side defender
    python watch_battle.py --model models/battle-ai-0650.zip --side attacker --random --step
"""
import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

# Keep the battle rules aligned with the power-20 checkpoints used by this watcher.
os.environ.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER="20",
                  FHEROES2_RL_HERO_MANA="20", FHEROES2_RL_HERO_EXTRA_SPELLS="1")
os.environ.pop("FHEROES2_RL_HERO_ALL_SPELLS", None)

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from large_candidate_policy import build_large_model          # noqa: E402
from train_curriculum import engine, write_json               # noqa: E402
from vt2_observation import encode_observation, action_masks  # noqa: E402

# 与训练/评估同一批固定对阵
SCENES = [([4, 2, 15], [6, 3, 30]),
          ([6, 2, 31], [4, 3, 32]),
          ([48, 13, 15], [51, 14, 30]),
          ([22, 24, 40], [23, 25, 59]),
          ([41, 44, 20], [42, 45, 43])]

SIDE_CN = {"defender": "守方", "attacker": "攻方"}
NAMES = {
    1: "农民", 2: "弓箭手", 3: "游侠", 4: "戟兵", 5: "老戟兵", 6: "剑士", 7: "剑士长",
    8: "骑兵", 9: "冠军骑士", 10: "圣骑士", 11: "十字军", 12: "哥布林", 13: "兽人",
    14: "兽人头目", 15: "狼", 16: "食人魔", 17: "食人魔首领", 18: "巨魔", 19: "战巨魔",
    20: "独眼巨人", 21: "小精灵", 22: "矮人", 23: "战斗矮人", 24: "精灵", 25: "大精灵",
    26: "德鲁伊", 27: "大德鲁伊", 28: "独角兽", 29: "凤凰", 30: "半人马", 31: "石像鬼",
    32: "狮鹫", 33: "牛头人", 34: "牛头王", 35: "九头蛇", 36: "绿龙", 37: "红龙",
    38: "黑龙", 39: "半身人", 40: "野猪", 41: "铁人", 42: "钢人", 43: "大鹏",
    44: "法师", 45: "大法师", 46: "巨人", 47: "泰坦", 48: "骷髅", 49: "僵尸",
    50: "变异僵尸", 51: "木乃伊", 52: "皇家木乃伊", 53: "吸血鬼", 54: "吸血鬼领主",
    55: "巫妖", 56: "大巫妖", 57: "骨龙", 58: "盗贼", 59: "游牧骑兵", 60: "幽灵",
    61: "神灯精灵", 62: "美杜莎", 63: "土元素", 64: "气元素", 65: "火元素", 66: "水元素",
}


def mname(mid):
    return NAMES.get(int(mid), "兵种%s" % mid)


def side_hp(state, side):
    return sum(float(u.get("hp_total") or 0) for u in state.get("units", [])
               if u.get("side") == side and float(u.get("count") or 0) > 0)


def brief_units(state, side):
    parts = []
    for u in state.get("units", []):
        if u.get("side") == side and float(u.get("count") or 0) > 0:
            tag = "远程" if u.get("is_archer") else ("飞行" if u.get("is_flying") else "")
            parts.append("%s×%d(%.0f血)%s" % (mname(u.get("monster_id")),
                                              int(u.get("count")), float(u.get("hp_total") or 0), tag))
    return " ".join(parts)


def describe_action(action, uid2name):
    t = action.get("type")
    bits = [t]
    tid = action.get("target_uid")
    if tid in uid2name:
        bits.append("→ %s" % uid2name[tid])
    if action.get("spell_id"):
        bits.append("法术#%s" % action.get("spell_id"))
    if action.get("move_cell") is not None and action.get("target_uid") is None:
        bits.append("移动到格%s" % action.get("move_cell"))
    ed, ek = action.get("expected_damage"), action.get("expected_kills")
    if ed:
        bits.append("预期伤害%.0f" % ed)
    if ek:
        bits.append("预期击杀%.0f" % ek)
    return " ".join(str(b) for b in bits)


def pause(prompt):
    """单步模式的等待。非交互环境（管道测试）下自动继续。"""
    try:
        if sys.stdin is not None and sys.stdin.isatty():
            input(prompt)
    except (EOFError, OSError, AttributeError):
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="模型 .zip 路径")
    ap.add_argument("--side", default="defender", choices=("defender", "attacker"),
                    help="模型控制哪一方。攻方=画面左侧，守方=右侧")
    ap.add_argument("--battles", type=int, default=1, help="连打几局")
    ap.add_argument("--size", type=int, default=12, help="每种兵的数量（固定对阵时）")
    ap.add_argument("--scenario", type=int, default=0, help="固定对阵：从第几组开始（0-4）")
    ap.add_argument("--random", action="store_true",
                    help="随机场景：全部 66 种兵分档抽 3v3，每局不同")
    ap.add_argument("--seedbase", type=int, default=0,
                    help="随机场景的种子；0 表示按当前时间（每次运行都不同）")
    ap.add_argument("--step", action="store_true",
                    help="单步模式：每一步按回车才执行")
    ap.add_argument("--delay", type=float, default=0.0, help="每步额外停顿秒数")
    ap.add_argument("--out", type=Path,
                    help="结果 JSON 路径；默认保存到 runs/ 下的新文件")
    args = ap.parse_args()

    from stable_baselines3.common.save_util import load_from_zip_file
    _, params, _ = load_from_zip_file(Path(args.model), device="cpu")
    has_attn = any("action_attn" in k for k in params["policy"])
    model = build_large_model(Path(args.model), action_attention=has_attn)

    if args.random:
        from random_scenes import make_scenes
        base = args.seedbase if args.seedbase else int(time.time()) % 1_000_000
        scenes = make_scenes(args.battles, seed=base)
        scene_desc = "随机 66 兵种分档 3v3，种子 %d（每局不同）" % base
    else:
        scenes = []
        for i in range(args.battles):
            mine, theirs = SCENES[(args.scenario + i) % len(SCENES)]
            scenes.append(dict(seed=7_700_000 + i, dummy=False,
                               attacker=[dict(monster=int(m), count=args.size) for m in theirs],
                               defender=[dict(monster=int(m), count=args.size) for m in mine],
                               group="watch"))
        scene_desc = "固定 5 组，从第 %d 组开始，每种 %d 个" % (args.scenario, args.size)

    run_id = "%d_%d" % (os.getpid(), time.time_ns())
    temp_dir = tempfile.TemporaryDirectory(prefix="fheroes2_watch_%s_" % run_id)
    scene_file = Path(temp_dir.name) / "scenes.json"
    write_json(scene_file, scenes)
    if args.out is None:
        args.out = Path(__file__).resolve().parent / "runs" / ("watch_%s.json" % run_id)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    foe_side = "attacker" if args.side == "defender" else "defender"
    print("=" * 62)
    print("模型      : %s" % args.model)
    print("模型执    : %s（%s）" % (SIDE_CN[args.side],
                                    "画面左侧" if args.side == "attacker" else "画面右侧"))
    print("对手      : %s（引擎规则 AI）" % SIDE_CN[foe_side])
    print("局数      : %d    场景：%s" % (args.battles, scene_desc))
    print("模式      : %s" % ("单步——每步按回车执行" if args.step else "自动连续"))
    print("=" * 62)
    for i, s in enumerate(scenes):
        print("  第 %d 局  攻方: %s  ｜  守方: %s" % (
            i + 1,
            "/".join("%s×%d" % (mname(t["monster"]), t["count"]) for t in s["attacker"]),
            "/".join("%s×%d" % (mname(t["monster"]), t["count"]) for t in s["defender"])))
    print()
    print("游戏窗口即将打开。%s" % ("每一步等你在本窗口按回车。" if args.step else "AI 会自动连续行动。"))
    print()

    rows = []
    with engine(scene_file, agent_side=args.side, reward_version="melee_v2",
                show_window=True) as arena:
        for i in range(args.battles):
            state, _ = arena.reset()
            steps = 0
            print("———— 第 %d 局开始 ————" % (i + 1))
            while state and not state["battle_over"]:
                cur = next((u for u in state.get("units", [])
                            if u.get("uid") == state.get("current_unit_uid")), {})
                if args.step:
                    uid2name = {u.get("uid"): "%s×%d" % (mname(u.get("monster_id")),
                                                         int(u.get("count") or 0))
                                for u in state.get("units", [])
                                if float(u.get("count") or 0) > 0}
                    print()
                    print("[第 %d 步 / 回合 %d]  我方(%.0f血): %s" % (
                        steps + 1, state.get("turn_number"),
                        side_hp(state, args.side), brief_units(state, args.side)))
                    print("                    对方(%.0f血): %s" % (
                        side_hp(state, foe_side), brief_units(state, foe_side)))
                    pause("按回车让 [%s×%d] 行动 > " % (mname(cur.get("monster_id")),
                                                       int(cur.get("count") or 0)))
                mask = action_masks(state)
                obs = encode_observation(state)
                with torch.no_grad():
                    idx = int(model.predict(obs, action_masks=mask, deterministic=True)[0])
                idx = min(idx, len(state["valid_actions"]) - 1)
                action = state["valid_actions"][idx]
                if args.step:
                    uid2name = {u.get("uid"): "%s×%d" % (mname(u.get("monster_id")),
                                                         int(u.get("count") or 0))
                                for u in state.get("units", [])
                                if float(u.get("count") or 0) > 0}
                    print("  AI 选择: %s" % describe_action(action, uid2name))
                state, _, done, _, _ = arena.step(action)
                steps += 1
                if args.delay:
                    time.sleep(args.delay)
                if done:
                    break
            winner = state.get("winner_side") if state else None
            won = winner == args.side
            rows.append(dict(episode=i + 1, winner=winner, model_side=args.side,
                             model_won=won, steps=steps, seed=scenes[i]["seed"]))
            print("第 %d 局：胜者 %-8s  %s   步数 %d"
                  % (i + 1, winner, "模型赢" if won else "模型输", steps))

    write_json(args.out, rows)
    win = sum(1 for r in rows if r["model_won"])
    print()
    print("结果：模型胜 %d / %d" % (win, len(rows)))
    print("明细：%s" % args.out)
if __name__ == "__main__":
    main()
