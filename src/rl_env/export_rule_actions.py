"""Collect native expert (obs, mask, action) samples without training a model.

Example: .venv/Scripts/python.exe export_rule_actions.py --scenarios scenes.json
         --run-dir runs/<new-directory> --hero-power 20
"""
import argparse
from collections import Counter
from contextlib import nullcontext
from datetime import datetime
import gzip
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

from train_curriculum import EXE, engine, sha256, write_json
from vt2_observation import OBS_DIM, SPELL_OBS_DIM, encode_observation, encode_spell_observation, action_masks


class _NullSink:
    """Accepts and discards the per-step state log."""

    def write(self, _text):
        return 0


def collect(scenario_path, directory, *, executable=EXE, observation_schema="vt2", skip_states=False):
    """Write a new directory, retaining every raw state and all missing-label reasons."""
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    scenes = json.loads(Path(scenario_path).read_text(encoding="utf-8"))
    if not isinstance(scenes, list) or not scenes:
        raise ValueError("A nonempty finite scene list is required")
    scene_file = directory / "scenarios.json"
    write_json(scene_file, scenes)
    encoder = encode_spell_observation if observation_schema == "vt2_spell_v1" else encode_observation
    dim = SPELL_OBS_DIM if observation_schema == "vt2_spell_v1" else OBS_DIM
    manifest = dict(status="running", started=datetime.now().isoformat(),
                    teacher="native_rule_vs_native_rule", weights_updated=False,
                    observation_schema=observation_schema, obs_dim=dim,
                    executable=str(Path(executable).resolve()), executable_sha256=sha256(executable),
                    scenarios_sha256=sha256(scene_file),
                    hero_environment={k: v for k, v in os.environ.items() if k.startswith("FHEROES2_RL_HERO")})
    write_json(directory / "manifest.json", manifest)
    observations, masks, labels, episodes, steps, sides = [], [], [], [], [], []
    reasons, actions, by_side = Counter(), Counter(), Counter()
    missing_details, fallback_methods = Counter(), Counter()
    battles_starting_unlabelled = 0
    rows = []
    started = time.perf_counter()
    try:
        # states.jsonl.gz dominates collection time: every decision serialises the whole
        # board and unit table to JSON.  Nothing downstream reads it (expert.npz carries the
        # tensors the trainer actually consumes), so skipping it is a pure speed win when
        # collecting at volume.
        raw_context = nullcontext(_NullSink()) if skip_states else gzip.open(
            directory / "states.jsonl.gz", "wt", encoding="utf-8")
        with raw_context as raw, engine(
                scene_file, "rule", diagnostics=True, executable=executable,
                observation_schema=observation_schema) as arena:
            for episode, scene in enumerate(scenes):
                state, _ = arena.reset()
                total = labelled = 0
                while True:
                    raw.write(json.dumps(dict(episode=episode, seed=scene["seed"], step=total, state=state)) + "\n")
                    if state["battle_over"]:
                        break
                    if total >= 2000:
                        raise RuntimeError(f"Teacher exceeded 2000 decisions: {scene['seed']}")
                    index = state["ai_action_index"]
                    reasons[state["ai_action_reason"]] += 1
                    if index < 0:
                        battles_starting_unlabelled += int(total == 0)
                        missing_details[state.get("ai_action_detail", {}).get("code", state["ai_action_reason"])] += 1
                        fallback = state.get("ai_action_fallback")
                        if fallback is not None:
                            fallback_methods[fallback["match"]] += 1
                    if index >= 0:
                        obs, mask = encoder(state), action_masks(state)
                        assert obs.shape == (dim,) and np.isfinite(obs).all() and mask[index]
                        observations.append(obs)
                        masks.append(mask)
                        labels.append(index)
                        episodes.append(episode)
                        steps.append(total)
                        sides.append(state["perspective_side"])
                        actions[state["valid_actions"][index]["type"]] += 1
                        by_side[state["perspective_side"]] += 1
                        labelled += 1
                    state, _, done, truncated, info = arena.step()
                    assert not truncated and not info["protocol_error"]
                    assert done == bool(state["battle_over"])
                    total += 1
                rows.append(dict(episode=episode, seed=scene["seed"], group=scene.get("group"),
                                 decisions=total, labelled=labelled, winner=state["winner_side"],
                                 termination_reason=state["termination_reason"]))
        np.savez_compressed(directory / "expert.npz",
                            obs=np.asarray(observations, dtype=np.float32).reshape(-1, dim),
                            mask=np.asarray(masks, dtype=bool).reshape(-1, 256),
                            action=np.asarray(labels, dtype=np.int64),
                            episode=np.asarray(episodes, dtype=np.int64),
                            step=np.asarray(steps, dtype=np.int64), side=np.asarray(sides, dtype="U8"))
        write_json(directory / "episodes.json", rows)
        manifest.update(status="complete", battles=len(rows), decisions=sum(r["decisions"] for r in rows),
                        samples=len(labels), reasons=dict(reasons), action_types=dict(actions),
                        samples_by_side=dict(by_side), winners=dict(Counter(r["winner"] for r in rows)),
                        zero_decision_battles=sum(r["decisions"] == 0 for r in rows),
                        zero_label_battles=sum(r["labelled"] == 0 for r in rows),
                        mean_trajectory=float(np.mean([r["decisions"] for r in rows])),
                        mean_labelled_trajectory=float(np.mean([r["labelled"] for r in rows])),
                        exact_ratio=len(labels) / max(1, sum(r["decisions"] for r in rows)),
                        missing_decisions=sum(missing_details.values()), missing_details=dict(missing_details),
                        battles_starting_unlabelled=battles_starting_unlabelled,
                        fallback_suggestions=sum(fallback_methods.values()), fallback_methods=dict(fallback_methods),
                        approximate_samples_in_dataset=0,
                        expert_sha256=sha256(directory / "expert.npz"))
    except BaseException as error:
        manifest.update(status="failed", error=repr(error), completed_battles=len(rows))
        raise
    finally:
        manifest.update(elapsed_seconds=time.perf_counter() - started)
        write_json(directory / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--executable", type=Path, default=EXE)
    parser.add_argument("--observation-schema", choices=("vt2", "vt2_spell_v1"), default="vt2")
    parser.add_argument("--skip-states", action="store_true",
                        help="do not write states.jsonl.gz (much faster; expert.npz is unaffected)")
    parser.add_argument("--hero-power", type=int, default=None,
                        help="0 disables heroes; positive enables this power and the standard extra spells; omitted inherits environment")
    args = parser.parse_args()
    profile = {k: v for k, v in os.environ.items() if not k.startswith("FHEROES2_RL_HERO")}
    if args.hero_power is not None and args.hero_power > 0:
        profile.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER=str(args.hero_power),
                       FHEROES2_RL_HERO_EXTRA_SPELLS="1")
    with patch.dict(os.environ, profile, clear=True) if args.hero_power is not None else nullcontext():
        result = collect(args.scenarios, args.run_dir, executable=args.executable,
                         observation_schema=args.observation_schema, skip_states=args.skip_states)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
