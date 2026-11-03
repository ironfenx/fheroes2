"""VT2 wire validation and pure, current-side observation encoding.

Offsets and feature names are the executable index reference for the protocol.
Board channels are channel-major; all other blocks are slot-major.
"""
import math
import os

import numpy as np

# Which action types the wire may carry.  Evaluated per call so the hero switch
# set by a caller (or a launcher) is honoured; without it SPELLCAST stays off.
def allowed_actions():
    return ("SKIP", "MOVE", "ATTACK") + (
        ("SPELLCAST",) if os.environ.get("FHEROES2_RL_HERO") else ())

OBS_SCHEMA = "vt2"
MAX_UNITS, UNIT_FEATURES, GLOBAL_FEATURES = 40, 96, 48
BOARD_CELLS, BOARD_CHANNELS, RELATION_FEATURES = 99, 8, 12
MAX_SPELL_IDS, SPELL_FEATURES, MAX_ACTIONS, ACTION_FEATURES = 128, 4, 256, 16
UNIT_OFFSET = 0
GLOBAL_OFFSET = MAX_UNITS * UNIT_FEATURES
BOARD_OFFSET = GLOBAL_OFFSET + GLOBAL_FEATURES
RELATION_OFFSET = BOARD_OFFSET + BOARD_CELLS * BOARD_CHANNELS
SPELL_OFFSET = RELATION_OFFSET + MAX_UNITS * RELATION_FEATURES
ACTION_OFFSET = SPELL_OFFSET + MAX_SPELL_IDS * SPELL_FEATURES
OBS_DIM = ACTION_OFFSET + MAX_ACTIONS * ACTION_FEATURES
assert OBS_DIM == 9768
SPELL_OBS_SCHEMA = "vt2_spell_v1"
SPELL_ACTION_NAMES = ("spell_category", "is_target_dead", "is_target_empty_cell")
# Append a semantic block instead of shifting legacy fields. Old archives remain usable.
SPELL_OBS_DIM = OBS_DIM + MAX_ACTIONS * len(SPELL_ACTION_NAMES)
SPELL_CATEGORIES = ("damage", "heal", "buff", "debuff", "resurrect", "summon", "dispel", "global")

# MonsterAbilityType numeric values from monster_info.h (raw parameters stay in JSON).
ABILITY_TYPES = (10, 11, 12, 13, 14, 15, 16, 17, 21, 21, 22, 23, 24, 25,
                 26, 27, 28, 29, 30, 31, 32, 8, 9, 3, 4, 5, 6, 7)
MODES = ("BLOODLUST", "BLESS", "HASTE", "SHIELD", "STONESKIN", "DRAGONSLAYER",
         "STEELSKIN", "ANTIMAGIC", "CURSE", "SLOW", "BERSERKER", "HYPNOTIZE",
         "BLIND", "PARALYZE", "STONE", "CAP_MIRROROWNER", "CAP_MIRRORIMAGE")
UNIT_NAMES = tuple("slot_present alive relative_side is_current monster_id count dead_count hp_total hp_per_unit top_unit_hp_ratio head_cell tail_cell is_wide is_reflected is_flying is_archer is_hand_fighting speed remaining_speed attack defense shots_left damage_min damage_max strength morale luck retaliation_allowed has_moved has_attacked DOUBLE_SHOOTING DOUBLE_MELEE_ATTACK DOUBLE_DAMAGE_TO_UNDEAD MAGIC_RESISTANCE MIND_SPELL_IMMUNITY ELEMENTAL_SPELL_IMMUNITY FIRE_SPELL_IMMUNITY COLD_SPELL_IMMUNITY SPELL_CASTER SPELL_CASTER_probability HP_REGENERATION TWO_CELL_MELEE_ATTACK UNLIMITED_RETALIATION ALL_ADJACENT_CELL_MELEE_ATTACK NO_MELEE_PENALTY NO_ENEMY_RETALIATION HP_DRAIN AREA_SHOT MORAL_DECREMENT ENEMY_HALVING SOUL_EATER UNDEAD ELEMENTAL DRAGON EARTH_CREATURE AIR_CREATURE FIRE_CREATURE WATER_CREATURE CAP_SUMMONELEM TELEPORT_ABILITY".split()) + MODES + tuple(f"{m}_duration" for m in MODES[:15]) + ("is_under_threat", "enemy_threat_count", "turn_order_rank", "reserved")
HERO_NAMES = tuple("present attack defense power knowledge spell_points max_spell_points spell_point_ratio have_spellbook combat_spell_count max_direct_spell_damage".split())
GLOBAL_NAMES = tuple("battle_over turn_number perspective_side_is_attacker is_siege valid_action_count move_count attack_count skip_count friendly_hp enemy_hp hp_ratio friendly_alive enemy_alive friendly_archers enemy_archers friendly_strength enemy_strength strength_ratio friendly_speed enemy_speed reachable_cells current_slot turn_order_length spellcast_disabled".split()) + tuple(f"{s}_{n}" for s in ("friendly", "enemy") for n in HERO_NAMES) + ("can_retreat", "can_surrender")
BOARD_NAMES = tuple("blocked friendly_occupancy enemy_occupancy reachable enemy_threat moat defense_condition gate_passable".split())
RELATION_NAMES = tuple("present path_distance can_attack_from_current_position can_attack_this_turn damage_min damage_max expected_kill_fraction expected_retaliation target_expected_damage target_can_reach_current_next_turn target_threat target_strength_ratio".split())
SPELL_NAMES = ("friendly_has", "friendly_castable_now", "enemy_has", "enemy_castable_in_principle")
ACTION_NAMES = tuple("valid SKIP MOVE ATTACK SPELLCAST RETREAT SURRENDER target_cell move_cell destination_cell target_unit_slot spell_id move_distance expected_damage expected_retaliation expected_kill_fraction".split())
assert tuple(map(len, (UNIT_NAMES, GLOBAL_NAMES, BOARD_NAMES, RELATION_NAMES, SPELL_NAMES, ACTION_NAMES))) == (96, 48, 8, 12, 4, 16)


def finite(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else 0.0
    except (TypeError, ValueError, OverflowError):
        return 0.0


def clip01(value):
    return min(1.0, max(0.0, finite(value)))


def scale_nonnegative(value, cap):
    cap = finite(cap)
    return min(1.0, max(0.0, finite(value) / cap)) if cap > 0 else 0.0


def scale_signed(value, cap):
    cap = finite(cap)
    return max(-1.0, min(1.0, finite(value) / cap)) if cap > 0 else 0.0


def scale_log(value, cap):
    cap = finite(cap)
    return math.log1p(min(cap, max(0.0, finite(value)))) / math.log1p(cap) if cap > 0 else 0.0


def scale_cell(index):
    # Zero denotes absent; cell zero must remain distinguishable from absent.
    try:
        return (int(index) + 1) / BOARD_CELLS if math.isfinite(float(index)) and 0 <= float(index) < BOARD_CELLS else 0.0
    except (TypeError, ValueError, OverflowError):
        return 0.0


def scale_id(value, count):
    return scale_nonnegative(finite(value) + 1, count) if value is not None and finite(value) >= 0 else 0.0


class VT2ProtocolError(ValueError):
    """A malformed/oversized episode must stop, including during reset."""
    truncated = True


def validate_state(state, strict=False):
    if not isinstance(state, dict) or state.get("schema_version") != OBS_SCHEMA:
        raise VT2ProtocolError("schema_version must be vt2; rebuild fheroes2 and use --fresh")
    if state.get("capacity_error"):
        raise VT2ProtocolError(str(state["capacity_error"]))
    for key in ("units", "unit_relations", "valid_actions", "action_features", "board_cells"):
        if not isinstance(state.get(key, []), list) or any(not isinstance(x, dict) for x in state.get(key, [])):
            raise VT2ProtocolError(f"{key} must be an array of objects")
    units, actions = state.get("units", []), state.get("valid_actions", [])
    if len(units) > MAX_UNITS:
        raise VT2ProtocolError("unit_capacity_exceeded")
    if len(actions) > MAX_ACTIONS:
        raise VT2ProtocolError("action_capacity_exceeded")
    uids = [u.get("uid") for u in units]
    if any(not isinstance(uid, int) or uid < 0 for uid in uids):
        raise VT2ProtocolError("unit UID must be a nonnegative integer")
    if len(set(uids)) != len(uids) or uids != sorted(uids) or state.get("unit_slot_uids") != uids:
        raise VT2ProtocolError("unit slots must contain all UIDs in ascending order")
    relations = state.get("unit_relations", [])
    if [r.get("uid") for r in relations] != uids:
        raise VT2ProtocolError("unit_relations must match unit slots")
    slots = {uid: i for i, uid in enumerate(uids)}
    order = state.get("turn_order", [])
    if len(order) != len(set(order)) or any(uid not in slots for uid in order):
        raise VT2ProtocolError("turn_order contains an unknown UID")
    features = state.get("action_features", [])
    if len(features) != len(actions):
        raise VT2ProtocolError("action_features length differs from valid_actions")
    for action, feature in zip(actions, features):
        if action.get("type") not in allowed_actions():
            raise VT2ProtocolError("unsupported valid action (reserved types are not enabled)")
        if any(feature.get(k) != v for k, v in action.items()):
            raise VT2ProtocolError("action_features do not describe valid_actions at the same index")
        expected_type_bits = {t: action.get("type") == t for t in ("SKIP", "MOVE", "ATTACK", "SPELLCAST", "RETREAT", "SURRENDER")}
        if feature.get("valid") is not True or any(feature.get(t) is not bit for t, bit in expected_type_bits.items()):
            raise VT2ProtocolError("action_features valid/type bits do not match valid_actions")
        if action["type"] == "MOVE" and feature.get("move_cell") != action.get("target_cell"):
            raise VT2ProtocolError("MOVE target_cell and move_cell differ")
        if action["type"] == "ATTACK":
            uid = action.get("target_uid")
            if uid not in slots or feature.get("target_slot") != slots[uid]:
                raise VT2ProtocolError("ATTACK target_slot does not match target_uid")
        if action["type"] == "SPELLCAST":
            if not isinstance(action.get("spell_id"), int) or not 0 < action["spell_id"] < MAX_SPELL_IDS:
                raise VT2ProtocolError("invalid spell_id")
            if action["spell_id"] == 5 and "destination_cell" not in action:
                raise VT2ProtocolError("TELEPORT requires destination_cell")
            if "spell_category" in action and action["spell_category"] not in range(len(SPELL_CATEGORIES)):
                raise VT2ProtocolError("invalid spell_category")
            if "target_uid" in action and (action["target_uid"] not in slots or feature.get("target_slot") != slots[action["target_uid"]]):
                raise VT2ProtocolError("SPELLCAST target_slot does not match target_uid")
        for key in ("target_cell", "move_cell", "destination_cell"):
            if key in feature and (not isinstance(feature[key], int) or not -1 <= feature[key] < BOARD_CELLS):
                raise VT2ProtocolError(f"invalid {key}")
    for hero in state.get("heroes", {}).values():
        if hero:
            for key in ("spells", "castable_spells"):
                for spell_id in hero.get(key, []):
                    if not isinstance(spell_id, int) or not 0 <= spell_id < MAX_SPELL_IDS:
                        raise VT2ProtocolError("spell_capacity_exceeded")
                if len(hero.get(key, [])) != len(set(hero.get(key, []))):
                    raise VT2ProtocolError("duplicate spell ID")
            if not set(hero.get("castable_spells", [])).issubset(hero.get("spells", [])):
                raise VT2ProtocolError("castable spell is absent from spellbook")
    for unit in units:
        spell_ids = list(unit.get("spell_effects", [])) + [s.get("id") for s in unit.get("spell_effects_detail", [])]
        spell_ids += [a.get("value") for a in unit.get("abilities", []) if a.get("type") in (18, 20, 21)]
        spell_ids += [w.get("value") for w in unit.get("weaknesses", []) if w.get("type") == 7]
        if any(not isinstance(s, int) or not 0 <= s < MAX_SPELL_IDS for s in spell_ids):
            raise VT2ProtocolError("spell_capacity_exceeded")
    board = state.get("board_cells", [])
    indices = [c.get("index") for c in board]
    if len(set(indices)) != len(indices) or any(not isinstance(i, int) or not 0 <= i < BOARD_CELLS for i in indices):
        raise VT2ProtocolError("invalid board cell indices")
    if strict:
        required = {"perspective_side", "capacity_error", "unit_slot_uids", "unit_relations", "units",
                    "board_cells", "valid_actions", "action_features"}
        if not required.issubset(state):
            raise VT2ProtocolError(f"missing VT2 fields: {sorted(required - state.keys())}")
        if len(board) != BOARD_CELLS:
            raise VT2ProtocolError("board_cells must contain 99 cells")
        if state.get("perspective_side") not in ("attacker", "defender"):
            raise VT2ProtocolError("missing perspective_side")
        if not state.get("battle_over"):
            current = next((u for u in units if u["uid"] == state.get("current_unit_uid")), None)
            if current is None or current["side"] != state["perspective_side"] or not actions:
                raise VT2ProtocolError("invalid current unit/perspective/actions")
        elif actions:
            raise VT2ProtocolError("terminal packet must not contain actions")
        for cell in board:
            if cell.get("occupant_uid", -1) != -1 and cell["occupant_uid"] not in slots:
                raise VT2ProtocolError("unknown board occupant")


def action_masks(state):
    validate_state(state)
    mask = np.zeros(MAX_ACTIONS, dtype=bool)
    mask[:len(state.get("action_features", []))] = True
    return mask


def encode_observation(state):
    validate_state(state)
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    units = state.get("units", [])
    uid_to_slot = {u["uid"]: i for i, u in enumerate(units)}
    current_uid = state.get("current_unit_uid", -1)
    current = next((u for u in units if u["uid"] == current_uid), {})
    side = current.get("side", state.get("perspective_side", "attacker"))
    enemy_side = "defender" if side == "attacker" else "attacker"
    order = {uid: rank for rank, uid in enumerate(state.get("turn_order", []))}
    for slot, u in enumerate(units):
        f = obs[slot * UNIT_FEATURES:(slot + 1) * UNIT_FEATURES]
        hp, count, single = finite(u.get("hp_total")), finite(u.get("count")), finite(u.get("hp_per_unit"))
        f[:30] = [1, count > 0 and hp > 0, 1 if u.get("side") == side else -1, u["uid"] == current_uid,
                  scale_id(u.get("monster_id"), state.get("monster_count", 72)), scale_log(count, 10000),
                  scale_log(u.get("dead"), 10000), scale_log(hp, 1e6), scale_log(single, 10000),
                  scale_nonnegative(hp - (count - 1) * single, single) if count > 0 else 0,
                  scale_cell(u.get("head_cell")), scale_cell(u.get("tail_cell")),
                  bool(u.get("is_wide")), bool(u.get("is_reflected")), bool(u.get("is_flying")),
                  bool(u.get("is_archer")), bool(u.get("is_hand_fighting")),
                  scale_nonnegative(u.get("speed"), 30), scale_nonnegative(u.get("remaining_speed"), 30),
                  scale_nonnegative(u.get("attack"), 100), scale_nonnegative(u.get("defense"), 100),
                  scale_nonnegative(u.get("shots_left"), 100), scale_log(u.get("base_damage_min"), 10000),
                  scale_log(u.get("base_damage_max"), 10000), scale_log(u.get("strength"), 1e9),
                  scale_signed(u.get("morale"), 10), scale_signed(u.get("luck"), 10),
                  bool(u.get("retaliation_allowed")), bool(u.get("has_moved")), bool(u.get("has_attacked"))]
        abilities = {a["type"]: a for a in u.get("abilities", [])}
        for i, ability in enumerate(ABILITY_TYPES, 30):
            f[i] = scale_nonnegative(abilities.get(ability, {}).get("percentage"), 100) if i in (33, 39) else ability in abilities
        modes = u.get("modes", {})
        durations = u.get("mode_durations", {})
        f[58:60] = [bool(modes.get("CAP_SUMMONELEM")), bool(modes.get("TELEPORT_ABILITY"))]
        f[60:77] = [bool(modes.get(m)) for m in MODES]
        f[77:92] = [scale_nonnegative(durations.get(m), 20) for m in MODES[:15]]
        f[92:95] = [bool(u.get("is_under_threat")), scale_nonnegative(u.get("enemy_threat_count"), 20),
                    (order[u["uid"]] + 1) / MAX_UNITS if u["uid"] in order else 0]
    actions = state.get("valid_actions", [])
    groups = [[u for u in units if u.get("side") == s and finite(u.get("count")) > 0 and finite(u.get("hp_total")) > 0] for s in (side, enemy_side)]
    hp = [sum(finite(u.get("hp_total")) for u in g) for g in groups]
    strength = [sum(finite(u.get("strength")) for u in g) for g in groups]
    g = obs[GLOBAL_OFFSET:BOARD_OFFSET]
    g[:24] = [bool(state.get("battle_over")), scale_nonnegative(state.get("turn_number"), 200), side == "attacker", bool(state.get("is_siege")),
              len(actions) / MAX_ACTIONS, *(sum(a["type"] == t for a in actions) / MAX_ACTIONS for t in ("MOVE", "ATTACK", "SKIP")),
              *(scale_log(h, 1e6) for h in hp), scale_signed(hp[0] - hp[1], sum(hp)),
              *(len(group) / MAX_UNITS for group in groups), *(sum(bool(u.get("is_archer")) for u in group) / MAX_UNITS for group in groups),
              *(scale_log(s, 1e9) for s in strength), scale_signed(strength[0] - strength[1], sum(strength)),
              *(scale_nonnegative(sum(finite(u.get("remaining_speed")) for u in group), len(group) * 30) for group in groups),
              sum(bool(c.get("reachable")) for c in state.get("board_cells", [])) / BOARD_CELLS,
              (uid_to_slot[current_uid] + 1) / MAX_UNITS if current_uid in uid_to_slot else 0,
              len(order) / MAX_UNITS, bool(state.get("spellcast_disabled"))]
    for i, s in enumerate((side, enemy_side)):
        h = state.get("heroes", {}).get(s)
        if h:
            g[24 + i * 11:35 + i * 11] = [1, *(scale_nonnegative(h.get(k), 100) for k in ("attack", "defense", "power", "knowledge")),
                scale_nonnegative(h.get("spell_points"), 1000), scale_nonnegative(h.get("max_spell_points"), 1000),
                scale_nonnegative(h.get("spell_points"), h.get("max_spell_points")), bool(h.get("have_spellbook")),
                len(h.get("spells", [])) / MAX_SPELL_IDS, scale_nonnegative(h.get("max_direct_spell_damage"), 10000)]
            spells = obs[SPELL_OFFSET:ACTION_OFFSET].reshape(MAX_SPELL_IDS, SPELL_FEATURES)
            for spell_id in h.get("spells", []):
                spells[spell_id, i * 2] = 1
            for spell_id in h.get("castable_spells", []):
                spells[spell_id, i * 2 + 1] = 1
    g[46:48] = [bool(state.get("can_retreat")), bool(state.get("can_surrender"))]
    board = obs[BOARD_OFFSET:RELATION_OFFSET].reshape(BOARD_CHANNELS, BOARD_CELLS)
    by_uid = {u["uid"]: u for u in units}
    for cell in state.get("board_cells", []):
        occupant = by_uid.get(cell.get("occupant_uid"))
        board[:, cell["index"]] = [bool(cell.get("blocked")), bool(occupant and occupant.get("side") == side),
            bool(occupant and occupant.get("side") != side), bool(cell.get("reachable")),
            scale_nonnegative(cell.get("enemy_threat_count"), len(groups[1])), bool(cell.get("is_moat")),
            clip01(cell.get("defense_condition")), bool(cell.get("gate_passable"))]
    for i, r in enumerate(state.get("unit_relations", [])):
        target = units[i]
        f = obs[RELATION_OFFSET + i * RELATION_FEATURES:RELATION_OFFSET + (i + 1) * RELATION_FEATURES]
        distance = finite(r.get("path_distance", -1))
        f[:2] = [1, -1 if distance < 0 else scale_nonnegative(distance, 30)]
        if target.get("side") != side:
            f[2:] = [bool(r.get("can_attack_from_current_position")), bool(r.get("can_attack_this_turn")),
                scale_nonnegative(r.get("damage_min"), target.get("hp_total")), scale_nonnegative(r.get("damage_max"), target.get("hp_total")),
                scale_nonnegative(r.get("expected_kills"), target.get("count")), scale_nonnegative(r.get("expected_retaliation"), current.get("hp_total")),
                scale_nonnegative(r.get("target_expected_damage"), current.get("hp_total")), bool(r.get("target_can_reach_current_next_turn")),
                scale_log(r.get("target_threat"), 1e9), scale_nonnegative(target.get("strength"), current.get("strength"))]
    for i, action in enumerate(state.get("action_features", [])):
        f = obs[ACTION_OFFSET + i * ACTION_FEATURES:ACTION_OFFSET + (i + 1) * ACTION_FEATURES]
        target_uid = action.get("target_uid")
        target = by_uid.get(target_uid, {})
        f[:] = [1, *(action["type"] == t for t in ("SKIP", "MOVE", "ATTACK", "SPELLCAST", "RETREAT", "SURRENDER")),
            *(scale_cell(action.get(k)) for k in ("target_cell", "move_cell", "destination_cell")),
            (uid_to_slot[target_uid] + 1) / MAX_UNITS if target_uid in uid_to_slot else 0,
            scale_nonnegative(action.get("spell_id"), MAX_SPELL_IDS),
            scale_nonnegative(action.get("move_distance"), 30), scale_nonnegative(action.get("expected_damage"), target.get("hp_total")),
            scale_nonnegative(action.get("expected_retaliation"), current.get("hp_total")), scale_nonnegative(action.get("expected_kills"), target.get("count"))]
        if action["type"] == "SPELLCAST":
            # VT2 checkpoints were trained without spell target_uid: all three fields were zero.
            # New target/effect semantics belong exclusively to the opt-in version below.
            f[[10, 13, 15]] = 0
    assert obs.shape == (9768,) and obs.dtype == np.float32
    assert np.isfinite(obs).all()
    assert (obs >= -1.0).all() and (obs <= 1.0).all()
    return obs


def encode_spell_observation(state):
    """10536 fields: VT2 block layout plus three explicit semantic fields per action.

    For SPELLCAST only, expected_damage's legacy feature slot contains signed
    expected_effect (an explicitly heuristic descriptor for status/position spells).
    Raw wire expected_damage continues to mean enemy HP damage.
    """
    if state.get("spell_feature_version") != 1 or state.get("legacy_spell_observation"):
        raise VT2ProtocolError("vt2_spell_v1 requires the updated spell bridge (spell_feature_version=1)")
    obs = np.zeros(SPELL_OBS_DIM, dtype=np.float32)
    obs[:OBS_DIM] = encode_observation(state)
    extra = obs[OBS_DIM:].reshape(MAX_ACTIONS, len(SPELL_ACTION_NAMES))
    rows = obs[ACTION_OFFSET:OBS_DIM].reshape(MAX_ACTIONS, ACTION_FEATURES)
    hp_scale = max(1.0, sum(finite(u.get("hp_total")) + finite(u.get("dead")) * finite(u.get("hp_per_unit"))
                            for u in state.get("units", [])))
    for i, action in enumerate(state.get("action_features", [])):
        if action["type"] == "SPELLCAST":
            if "spell_category" not in action:
                raise VT2ProtocolError("missing spell semantics")
            extra[i] = ((action["spell_category"] + 1) / len(SPELL_CATEGORIES),
                        bool(action.get("is_target_dead")), bool(action.get("is_target_empty_cell")))
            rows[i, ACTION_NAMES.index("expected_damage")] = scale_signed(action.get("expected_effect"), hp_scale)
            target = next((u for u in state.get("units", []) if u["uid"] == action.get("target_uid")), {})
            rows[i, 10] = (action["target_slot"] + 1) / MAX_UNITS if target else 0
            rows[i, 15] = scale_nonnegative(action.get("expected_kills"), target.get("count"))
    return obs


def observation_encoder(schema):
    if schema == OBS_SCHEMA:
        return OBS_DIM, encode_observation
    if schema == SPELL_OBS_SCHEMA:
        return SPELL_OBS_DIM, encode_spell_observation
    raise ValueError(f"Unsupported observation schema: {schema}")
