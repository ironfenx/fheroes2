"""Frozen paired regression matrix; never updates or publishes a model.

Defaults to five independent banks and 48 battles per cell/bank. Smaller
3x16 runs are engineering smoke checks, not statistically conclusive acceptance.
"""
import argparse
import json
import logging
import os
from pathlib import Path
from unittest.mock import patch

import torch

from diagnose_stage2_rule_vs_rule import observe
from release_gate import BENCHMARK_ARMIES, validate_release_evidence
from train_curriculum import EXE, BattleBatchMaskablePPO, evaluate, sha256, write_json
from train_ppo import validate_model_spaces


def run(args):
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    candidate = BattleBatchMaskablePPO.load(args.candidate, device="cpu")
    baseline = BattleBatchMaskablePPO.load(args.baseline, device="cpu")
    for model in (candidate, baseline):
        validate_model_spaces(model)
        if not all(torch.isfinite(p).all() for p in model.policy.parameters()):
            raise ValueError("Non-finite policy parameters")
    evidence = dict(kind="paired_engine_evaluation", status="running", weights_updated=False,
        candidate_sha256=sha256(args.candidate), baseline_sha256=sha256(args.baseline),
        engine_sha256=sha256(args.engine), baseline_engine_sha256=sha256(args.baseline_engine or args.engine),
        candidate=str(args.candidate.resolve()), baseline=str(args.baseline.resolve()),
        banks=args.banks, battles_per_cell_bank=args.battles, seed_start=args.seed_start,
        profile=args.profile, require_identical=args.require_identical, cells=[], artifacts=[])
    write_json(directory / "evidence.json", evidence)

    def keep(path):
        evidence["artifacts"].append(dict(path=str(path.relative_to(directory)), sha256=sha256(path)))

    # Reset inherited experimental spell switches for a reproducible v018 benchmark.
    profile_env = {k: v for k, v in os.environ.items() if not k.startswith("FHEROES2_RL_HERO")}
    if args.profile == "hero_power20_default3spells":
        profile_env.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER="20", FHEROES2_RL_HERO_MANA="20",
                           FHEROES2_RL_HERO_ALL_SPELLS="0", FHEROES2_RL_HERO_EXTRA_SPELLS="1")
    try:
        with patch.dict(os.environ, profile_env, clear=True):
            for bank in range(args.banks):
                scenes = []
                for family_index, (family, troops) in enumerate(BENCHMARK_ARMIES.items()):
                    army = [dict(monster=m, count=c) for m, c in troops]
                    scenes.extend(dict(seed=args.seed_start + bank * 100000 + family_index * 1000 + i,
                                       group=family, dummy=False, attacker=army, defender=army)
                                  for i in range(args.battles))
                bank_dir = directory / f"bank{bank}"
                bank_dir.mkdir()
                rule = observe(scenes, bank_dir, executable=args.engine)
                rule_file = bank_dir / "rule_episodes.json"
                write_json(rule_file, rule)
                keep(rule_file)
                old_rule = rule
                if args.baseline_engine is not None:
                    old_dir = bank_dir / "baseline_rule"
                    old_dir.mkdir()
                    old_rule = observe(scenes, old_dir, executable=args.baseline_engine)
                    old_file = old_dir / "rule_episodes.json"
                    write_json(old_file, old_rule)
                    keep(old_file)
                for side in ("attacker", "defender"):
                    new = evaluate(candidate, scenes, bank_dir, f"candidate_{side}", agent_side=side,
                                   diagnostics=True, executable=args.engine)
                    old = evaluate(baseline, scenes, bank_dir, f"baseline_{side}", agent_side=side,
                                   diagnostics=True, executable=args.baseline_engine or args.engine)
                    for label in ("candidate", "baseline"):
                        keep(bank_dir / f"{label}_{side}.json")
                    keys = lambda rows: [(r["group"], r["seed"]) for r in rows]
                    if not keys(new["episodes"]) == keys(old["episodes"]) == keys(rule) == keys(old_rule):
                        raise ValueError("Unpaired scene identities")
                    if args.require_identical:
                        fields = ("winner", "win", "termination_reason", "steps", "actions", "reward",
                                  "remaining_hp", "initial_obs_sha256", "layout_sha256")
                        for a, b in zip(new["episodes"], old["episodes"]):
                            if any(a[k] != b[k] for k in fields):
                                raise ValueError(f"Exact regression differs at {side}/{a['group']}/seed={a['seed']}")
                        if any(a != b for a, b in zip(rule, old_rule)):
                            raise ValueError("Exact Rule-vs-Rule regression differs")
                    for family in BENCHMARK_ARMIES:
                        nrows = [r for r in new["episodes"] if r["group"] == family]
                        orows = [r for r in old["episodes"] if r["group"] == family]
                        rrows = [r for r in rule if r["group"] == family]
                        brows = [r for r in old_rule if r["group"] == family]
                        if any(r["layout_sha256"] != q["layout_sha256"] for r, q in zip(nrows, orows)):
                            raise ValueError("Candidate and baseline initial layouts differ")
                        normal = all(r["termination_reason"] == "army_defeated" for r in nrows + orows + rrows + brows)
                        evidence["cells"].append(dict(family=family, side=side, bank=bank,
                            battles=len(nrows), paired_seeds=True, protocol_errors=0 if normal else 1,
                            candidate=sum(r["win"] for r in nrows) / len(nrows),
                            baseline=sum(r["win"] for r in orows) / len(orows),
                            rule=sum(r["winner"] == side for r in rrows) / len(rrows),
                            baseline_rule=sum(r["winner"] == side for r in brows) / len(brows)))
                    write_json(directory / "evidence.json", evidence)
        evidence["status"] = "complete"
        try:
            validate_release_evidence(evidence, sha256(args.candidate), sha256(args.engine), sha256(args.baseline))
            evidence["regression_gate"] = "passed"
        except ValueError as error:
            evidence.update(regression_gate="blocked", regression_reason=str(error))
    except BaseException as error:
        evidence.update(status="failed", error=repr(error))
        raise
    finally:
        write_json(directory / "evidence.json", evidence)
    print(json.dumps(dict(status=evidence["status"], gate=evidence["regression_gate"],
                          evidence=str(directory / "evidence.json")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--engine", type=Path, default=EXE)
    parser.add_argument("--baseline-engine", type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--banks", type=int, default=5)
    parser.add_argument("--battles", type=int, default=48)
    parser.add_argument("--seed-start", type=int, default=3272000000)
    parser.add_argument("--profile", choices=("hero_power20_default3spells", "no_heroes"), default="hero_power20_default3spells")
    parser.add_argument("--require-identical", action="store_true", help="Require paired per-episode outcomes/actions/observations to match exactly")
    args = parser.parse_args()
    if args.banks < 3 or args.battles < 16 or args.battles > 1000 or not 0 <= args.seed_start <= 2**32 - args.banks * 100000 - 4000:
        parser.error("requires >=3 banks, 16..1000 battles and disjoint uint32 seed ranges")
    logging.getLogger("fheroes2_env").setLevel(logging.WARNING)
    torch.set_num_threads(1)
    run(args)
