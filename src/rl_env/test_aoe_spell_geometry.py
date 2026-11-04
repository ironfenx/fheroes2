"""Real-engine check for empty-centre Fireball candidates and actual multi-target damage."""
import argparse
import json
import logging
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

from train_curriculum import EXE, engine, sha256, write_json
from vt2_observation import (ACTION_OFFSET, OBS_DIM, SPELL_OBS_SCHEMA,
                             encode_observation, encode_spell_observation, validate_state)


def check(directory, executable):
    directory.mkdir(parents=True, exist_ok=False)
    scene = dict(seed=9995000, dummy=False, group="archer",
                 attacker=[dict(monster=m, count=10) for m in (6, 3, 30)],
                 defender=[dict(monster=m, count=10) for m in (4, 2, 15)])
    path = directory / "scene.json"
    write_json(path, [scene])
    environment = {k: v for k, v in os.environ.items() if not k.startswith("FHEROES2_RL_HERO")}
    environment.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER="20", FHEROES2_RL_HERO_EXTRA_SPELLS="1")
    results = {}
    with patch.dict(os.environ, environment, clear=True):
        for schema in ("vt2", SPELL_OBS_SCHEMA):
            with engine(path, "both", diagnostics=True, executable=executable, observation_schema=schema) as arena:
                state, _ = arena.reset()
                validate_state(state, strict=True)
                assert state["current_unit_uid"] == 6
                assert next(u for u in state["units"] if u["uid"] == 5)["hp_total"] == 100
                casts = [a for a in state["valid_actions"] if a.get("spell_id") == 1]
                legacy = encode_observation(state)[ACTION_OFFSET:OBS_DIM].reshape(256, 16)
                spell_indexes = [i for i, a in enumerate(state["valid_actions"]) if a["type"] == "SPELLCAST"]
                assert (legacy[spell_indexes][:, [10, 13, 15]] == 0).all()
                write_json(directory / f"{schema}_before.json", state)
                if schema == "vt2":
                    assert not any(a["target_cell"] == 11 for a in casts)
                    assert max(a["expected_damage"] for a in casts) == 200
                    results[schema] = dict(fireball_centres=[a["target_cell"] for a in casts], max_damage=200)
                    continue
                cast = next(a for a in casts if a["target_cell"] == 11)
                assert cast["is_target_empty_cell"] and cast["affected_units"] == 2
                assert (cast["expected_damage"], cast["expected_friendly_damage"]) == (300, 0)
                index = state["valid_actions"].index(cast)
                encoded = encode_spell_observation(state)
                assert encoded[ACTION_OFFSET + 16 * index + 13] > 0
                assert encoded[OBS_DIM:].reshape(256, 3)[index, 2] == 1
                before = {u["uid"]: u for u in state["units"]}
                state, _, _, truncated, info = arena.step(cast)
                assert not truncated and not info["protocol_error"]
                assert info["last_action_feedback"]["status"] == "executed"
                validate_state(state, strict=True)
                damage = {u["uid"]: before[u["uid"]]["hp_total"] - u["hp_total"] for u in state["units"]}
                assert damage == {1: 200, 2: 100, 3: 0, 4: 0, 5: 0, 6: 0}, damage
                write_json(directory / f"{schema}_after.json", state)
                results[schema] = dict(cast=cast, damage_by_uid=damage,
                                       archer_hp=next(u for u in state["units"] if u["uid"] == 5)["hp_total"])
    write_json(directory / "result.json", dict(status="passed", engine_sha256=sha256(executable), results=results))
    print(json.dumps(results, ensure_ascii=False), flush=True)
    print("PASS: legacy compatibility preserved; extended Fireball at empty cell 11 executes 300 enemy HP damage", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=EXE)
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    logging.getLogger("fheroes2_env").setLevel(logging.WARNING)
    if args.run_dir:
        check(args.run_dir.resolve(), args.engine.resolve())
    else:
        with tempfile.TemporaryDirectory() as temporary:
            check(Path(temporary) / "probe", args.engine.resolve())
