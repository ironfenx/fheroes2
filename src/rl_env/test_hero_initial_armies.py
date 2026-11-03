"""Real-engine probe: initial army setup versus the first controlled-side decision.

The normal defender reset may follow an enemy spell. Assert setup counts on the
pre-action snapshot, and separately verify the exact reported 240 -> 40 HP case.
"""
import argparse
import json
import logging
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

from train_curriculum import EXE, engine, sha256, write_json
from vt2_observation import validate_state


CASES = {
    "iron_golem": ((41, 8, 30),),
    "swordsmen": ((6, 12, 25),),
    "peasants": ((1, 12, 1),),
    "swordsmen_peasants": ((6, 12, 25), (1, 12, 1)),
}


def units(state):
    fields = ("side", "uid", "monster_id", "count", "hp_total", "hp_per_unit")
    return [{key: u[key] for key in fields} for u in state["units"]]


def assert_setup(state, troops):
    expected = [(side, monster, count, count * hp, hp)
                for side in ("attacker", "defender") for monster, count, hp in troops]
    actual = [(u["side"], u["monster_id"], u["count"], u["hp_total"], u["hp_per_unit"])
              for u in state["units"]]
    assert actual == expected, (actual, expected)


def run(directory, executable=EXE):
    directory.mkdir(parents=True, exist_ok=False)
    clean = {key: value for key, value in os.environ.items() if not key.startswith("FHEROES2_RL_HERO")}
    rows, setups = [], {}
    for name, troops in CASES.items():
        army = [dict(monster=m, count=count) for m, count, _ in troops]
        scene = dict(seed=1234567, dummy=False, attacker=army, defender=army, group=name)
        path = directory / f"{name}_scenarios.json"
        write_json(path, [scene])
        for hero in (False, True):
            profile = dict(clean)
            if hero:
                profile.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER="20", FHEROES2_RL_HERO_EXTRA_SPELLS="1")
            with patch.dict(os.environ, profile, clear=True):
                # Control BOTH sides so reset cannot be preceded by an unobserved Rule action.
                with engine(path, "both", diagnostics=True, executable=executable) as base:
                    state, info = base.reset()
                    validate_state(state, strict=True)
                    assert_setup(state, troops)
                    assert_setup(info["battle_initial_state"], troops)
                    assert info["observation_phase"] == "agent_decision"
                    assert not state.get("combat_events"), state.get("combat_events")
                    setups[name, hero] = units(state)
                    row = dict(case=name, hero=hero, control="both", units=units(state))
                    rows.append(row)
                    write_json(directory / f"{name}_{hero}_both.json", state)
                    print(json.dumps(row, ensure_ascii=False), flush=True)
                if name == "iron_golem":
                    with engine(path, "defender", diagnostics=True, executable=executable) as base:
                        state, info = base.reset()
                        validate_state(state, strict=True)
                        initial = info["battle_initial_state"]
                        assert_setup(initial, troops)
                        defender = next(u for u in state["units"] if u["side"] == "defender")
                        if hero:
                            assert (defender["count"], defender["hp_total"]) == (2, 40), defender
                            effects = [e for e in state["combat_events"] if e["type"] == "spell_effect"
                                       and e["target_uid"] == defender["uid"]]
                            assert any(e["spell_id"] == 26 and e["actor_side"] == "attacker"
                                       and (e["hp_before"], e["hp_after"], e["count_before"], e["count_after"]) == (240, 40, 8, 2)
                                       for e in effects), effects
                            casts = [e for e in state["combat_events"] if e["type"] == "spellcast"]
                            assert any(e["spell_id"] == 26 and (e["mana_before"], e["mana_after"]) == (20, 17) for e in casts), casts
                            assert initial["heroes"]["attacker"]["spell_points"] == 20
                            assert state["heroes"]["attacker"]["spell_points"] == 17
                        else:
                            assert_setup(state, troops)
                        row = dict(case=name, hero=hero, control="defender", units=units(state),
                                   initial_units=units(initial), events=state.get("combat_events", []))
                        rows.append(row)
                        write_json(directory / f"{name}_{hero}_defender.json", state)
                        print(json.dumps(row, ensure_ascii=False), flush=True)
        assert setups[name, False] == setups[name, True], name
    result = dict(status="passed", executable_sha256=sha256(executable),
                  initial_armies_identical_with_and_without_heroes=True,
                  defender_first_decision_explained_by_magic_arrow=True, rows=rows)
    write_json(directory / "result.json", result)
    print(f"PASS: {len(CASES)} army setups; hero/no-hero equal before actions; defender damage attributed to spell 26", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--engine", type=Path, default=EXE)
    args = parser.parse_args()
    logging.getLogger("fheroes2_env").setLevel(logging.WARNING)
    if args.run_dir:
        run(args.run_dir.resolve(), args.engine.resolve())
    else:
        with tempfile.TemporaryDirectory() as temp:
            run(Path(temp) / "probe", args.engine.resolve())
