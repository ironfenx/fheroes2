"""Bounded P80 power-20 acceptance runner; never publishes a release model.

Office: --max-cpus 6 --max-envs 3 --priority below-normal.
Video: --max-cpus 8 --max-envs 4. Overnight: --max-cpus 16 --max-envs 8.
RSS is a soft process-tree budget; at least 2G is reserved for the system.
"""
import argparse
import json
import logging
import os
import time
from pathlib import Path

import numpy as np

from training_resources import ResourceBudget, ResourcePressure, memory_bytes


SHAPES = [([4, 2, 15], [6, 3, 30]), ([6, 2, 31], [4, 3, 32]),
          ([48, 13, 15], [51, 14, 30]), ([22, 24, 40], [23, 25, 59]),
          ([41, 44, 20], [42, 45, 43])]


_SCENE_POOL = None


def batch(index, count=120, shapes=None, advantage=1.0):
    """The existing P80 bank, including its actual equal-count configuration.

    *shapes* lets a focused run over-sample one pairing without dropping the others: repeat
    the entry in the list to raise its probability.
    """
    if SHAPES is None:
        raise RuntimeError("unreachable")
    bank = shapes if shapes else SHAPES
    rng = np.random.default_rng(9_000_000 + index)
    scenes = []
    for i in range(count):
        mine, theirs = bank[int(rng.integers(0, len(bank)))]
        size = int(rng.integers(8, 15))
        # advantage > 1 让我方开局兵力更多，用于增加「顺风局」样本
        my_size = max(1, int(round(size * advantage)))
        scenes.append(dict(seed=9_100_000 + index * 1000 + i, dummy=False,
                           attacker=[dict(monster=int(m), count=size) for m in theirs],
                           defender=[dict(monster=int(m), count=my_size) for m in mine], group="three"))
    return scenes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rounds", type=int, nargs="?", default=5)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--max-cpus", type=int, default=max(2, (os.cpu_count() or 2) // 2))
    parser.add_argument("--max-memory", type=memory_bytes, default="8G")
    parser.add_argument("--max-envs", type=int)
    parser.add_argument("--priority", choices=("idle", "below-normal", "normal"), default="below-normal")
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--battles", type=int, default=120)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=4, help="PPO update epochs per round")
    parser.add_argument("--batch-size", type=int, default=32, help="PPO minibatch size")
    parser.add_argument("--target-kl", type=float, default=None,
                        help="KL early-stop threshold; default 0.03 is loose enough to erase a cloned policy")
    parser.add_argument("--advantage", type=float, default=1.0,
                        help="multiply the agent's starting stack size; >1 creates more winning positions")
    parser.add_argument("--reward-version", default="melee_v2",
                        help="reward profile; melee_v6 adds a small per-step archer-safety term")
    parser.add_argument("--focus-shape", type=int, action="append", default=None,
                        help="index into SHAPES to over-sample; repeat the flag for several")
    parser.add_argument("--focus-repeat", type=int, default=6,
                        help="how many extra copies of each focused pairing to add")
    parser.add_argument("--action-attention", action="store_true",
                        help="let candidate actions attend to each other before scoring")
    parser.add_argument("--spatial", action="store_true",
                        help="opt-in relational residual; all original layers and default behaviour are preserved")
    parser.add_argument("--random-scenes", action="store_true",
                        help="sample from the full monster roster instead of five fixed pairings")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    # 加权采样：焦点配对在场景库里出现 focus_repeat+1 次，其余各 1 次。
    # 只提高采样概率而不剔除其它配对，避免在单一局面上过拟合。
    # 预先写成文件再由各 worker 读，避免把 3000 个 dict 通过 multiprocessing 传参
    args.scene_file = None
    if args.random_scenes:
        pool_path = Path("runs/random_pool_3000.json")
        if not pool_path.is_file():
            import random_scenes as _rs
            pool_path.write_text(json.dumps(_rs.make_scenes(3000, seed=args.seed)), encoding="utf-8")
        args.scene_file = str(pool_path)
        print("[场景] 随机机制池 %s" % pool_path, flush=True)
    if args.focus_shape:
        bank = list(SHAPES)
        for _ in range(args.focus_repeat):
            bank.extend(SHAPES[i] for i in args.focus_shape if 0 <= i < len(SHAPES))
        args.shape_bank = bank
        print("[场景] 焦点配对 %s 权重 %d/%d" % (args.focus_shape, len(bank), len(SHAPES)), flush=True)
    else:
        args.shape_bank = None
    if min(args.rounds, args.envs, args.checkpoint_every, args.battles, args.epochs, args.batch_size) < 1:
        parser.error("rounds/envs/checkpoint-every/battles/epochs/batch-size must be positive")
    if args.learning_rate <= 0:
        parser.error("learning-rate must be positive")
    budget = ResourceBudget(args.max_cpus, args.max_memory,
                            args.max_envs if args.max_envs is not None else max(1, args.max_cpus // 2), args.priority)
    budget.apply()
    os.environ.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER="20", FHEROES2_RL_HERO_EXTRA_SPELLS="1")
    logging.getLogger("fheroes2_env").setLevel(logging.WARNING)
    from large_candidate_policy import build_large_model
    from train_stage2 import train_update
    from train_curriculum import write_json, sha256, EXE

    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    model = None
    rounds = []
    status = "running"
    error = None
    started = time.perf_counter()

    def log(message):
        print(message, flush=True)
        with (directory / "driver.log").open("a", encoding="utf-8") as stream:
            stream.write(message + "\n")

    try:
        model = build_large_model(args.resume, args.learning_rate, fresh=args.fresh,
                                  seed=args.seed, action_attention=args.action_attention, spatial=args.spatial)
        model.n_epochs, model.batch_size = args.epochs, args.batch_size
        if args.target_kl is not None:
            model.target_kl = args.target_kl
        model.learning_audit_enabled = True
        start = getattr(model, "acceptance_round", 0) if not args.fresh else 0
        selected_envs = budget.choose_envs(args.envs)
        write_json(directory / "manifest.json", dict(arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                   architecture=getattr(model, "architecture", "large_candidate_v1"), observation_shape=[9768], actions=256, reward=args.reward_version,
                   parameters=sum(p.numel() for p in model.policy.parameters()),
                   initialization=model.initialization_reason, source_sha256=sha256(args.resume) if args.resume else None,
                   engine_sha256=sha256(EXE), resource_spec=budget.spec, initial_envs=selected_envs,
                   initial_memory_plan=budget.last_plan,
                   publication=False))
        log(f"[启动] 参数 {sum(p.numel() for p in model.policy.parameters()):,}；环境 {selected_envs}/{args.envs}；CPU {budget.spec['cpus']}；优先级 {args.priority}")
        for index in range(start, start + args.rounds):
            begin = time.perf_counter()
            if getattr(args, "scene_file", None):
                # 随机机制池：每个 worker 只读一次文件，之后复用内存中的列表。
                # 每轮重读 3000 条 JSON 在多 worker 下会造成大量 IO 争用。
                global _SCENE_POOL
                if _SCENE_POOL is None:
                    _SCENE_POOL = json.loads(Path(args.scene_file).read_text(encoding="utf-8"))
                pool = _SCENE_POOL
                rng = np.random.default_rng(9_000_000 + index)
                picks = rng.integers(0, len(pool), args.battles)
                scenes = [dict(pool[int(i)], seed=9_000_000 + index * 1000 + j)
                          for j, i in enumerate(picks)]
            else:
                scenes = batch(index, args.battles, args.shape_bank, getattr(args, "advantage", 1.0))
            row = dict(round=index + 1, sides={})
            for side in ("defender", "attacker"):
                st = train_update(model, directory, side, index * 2 + (side == "attacker"), scenes,
                                  args.learning_rate, 0.01, args.reward_version, envs=selected_envs, resource_budget=budget)
                row["sides"][side] = st
                audit = st["learning"]
                log(f"r{index+1} {side}: {st['wins']}/{st['battles']}，{st['elapsed_seconds']:.2f}s，pg={audit.get('train/policy_gradient_loss',float('nan')):.5g}，delta={audit.get('parameter_delta_l2',0):.5g}")
                selected_envs = budget.choose_envs(st["envs"])
            model.acceptance_round = index + 1
            row["elapsed_seconds"] = time.perf_counter() - begin
            rounds.append(row)
            write_json(directory / "rounds.json", rounds)
            if (index + 1) % args.checkpoint_every == 0 or index == start + args.rounds - 1:
                model.save(directory / f"large_{index+1:03d}.zip")
            log(f"[轮次] {index+1} 用时 {row['elapsed_seconds']:.2f}s")
            recent = [s["learning"].get("train/policy_gradient_loss", 0) for s in row["sides"].values()]
            if all(abs(x) <= 1e-8 for x in recent):
                status = "stopped_negligible_policy_loss"
                log("[停止] 双侧策略损失仍在1e-9附近；保留真实指标，停止而不继续扩容。")
                break
        else:
            status = "completed"
    except (Exception, KeyboardInterrupt) as exc:
        status, error = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", repr(exc)
        if model is not None:
            model._resource_budget = None
            model.save(directory / "interrupted.zip")
        raise
    finally:
        if model is not None:
            model._resource_budget = None
        write_json(directory / "resources.json", budget.samples)
        write_json(directory / "status.json", dict(status=status, error=error, completed_rounds=len(rounds),
                   elapsed_seconds=time.perf_counter() - started, publication=False))


if __name__ == "__main__":
    main()
