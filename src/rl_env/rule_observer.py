"""Passive native Rule-AI trajectories, with exact labels for the current candidates.

Use ``engine(path, "rule")``; reset() receives the first packet and step() only
receives the next packet. Both sides are native AI. The Gym-shaped reward is
always a documented 0 placeholder: this alternating-side stream is not a PPO env.
"""
from melee_env import MeleeTrainingEnv
from vt2_observation import action_masks


def validate_teacher_label(state):
    """Fail closed on corrupt labels; -1 is an explicit, untrainable sample."""
    index = state.get("ai_action_index")
    if type(index) is not int or index < -1:
        raise ValueError("Missing or invalid ai_action_index; use the export-enabled engine")
    fallback = state.get("ai_action_fallback")
    if fallback is not None:
        if index != -1 or not isinstance(fallback, dict):
            raise ValueError("Approximate suggestions must be separate from exact labels")
        fallback_index = fallback.get("index")
        valid = state.get("valid_actions", [])
        if (type(fallback_index) is not int or not 0 <= fallback_index < len(valid)
                or not action_masks(state)[fallback_index]
                or fallback.get("action") != valid[fallback_index]
                or fallback.get("approximate") is not True
                or fallback.get("used_for_execution") is not False
                or not fallback.get("match")):
            raise ValueError("Invalid approximate candidate suggestion")
        requested, action = fallback.get("requested_action", {}), valid[fallback_index]
        if (not isinstance(requested, dict) or requested.get("type") != action["type"]
                or (action["type"] == "SPELLCAST" and requested.get("spell_id") != action.get("spell_id"))
                or (action["type"] == "ATTACK" and requested.get("target_uid") != action.get("target_uid"))):
            raise ValueError("Approximate suggestion changed the command type, spell or target unit")
    if state.get("battle_over"):
        if index != -1:
            raise ValueError("Terminal packets cannot carry an action label")
        return
    if index == -1:
        if not state.get("ai_action_reason") or state["ai_action_reason"] == "exact":
            raise ValueError("Unlabelled teacher state needs an explicit reason")
        return
    valid = state["valid_actions"]
    if index >= len(valid) or not action_masks(state)[index]:
        raise ValueError("Teacher index is outside the current legal mask")
    if state.get("ai_action_reason") != "exact" or valid[index] != state.get("ai_action"):
        raise ValueError("Teacher label does not match the exact exported action")
    if sum(action == state["ai_action"] for action in valid) != 1:
        raise ValueError("Teacher candidate is ambiguous")
    commands = state.get("teacher_commands", [])
    if len(commands) != 1:
        raise ValueError("A single candidate cannot label a native command batch")
    command, action = commands[0], valid[index]
    uid = state["current_unit_uid"]
    kind = action["type"]
    if kind == "SKIP":
        expected = (8, [uid])
    elif kind == "MOVE":
        expected = (0, [uid, action["target_cell"]])
    elif kind == "ATTACK":
        # C++ checks the two remaining geometry arguments against the same
        # automatic target/direction helpers used by execution.
        expected = (1, [uid, action["target_uid"], action["move_cell"]])
    elif kind == "SPELLCAST":
        parameters = [action["spell_id"], action["target_cell"]]
        if "destination_cell" in action:
            parameters.append(action["destination_cell"])
        expected = (2, parameters)
    elif kind in ("RETREAT", "SURRENDER"):
        expected = (6 if kind == "RETREAT" else 7, [])
    else:
        raise ValueError("Unsupported teacher action type")
    actual = command.get("parameters", [])
    if kind == "ATTACK":
        if len(actual) != 5:
            raise ValueError("Invalid native attack parameter count")
        actual = actual[:3]
    if (command.get("type"), actual) != expected:
        raise ValueError("Teacher label differs from the actual native command parameters")


class RuleObserverEnv(MeleeTrainingEnv):
    return_terminal_on_reset = True

    def _receive_state(self):
        state = super()._receive_state()
        if state is not None:
            if state.get("battle_over"):
                state.update(ai_action_index=-1, ai_action_reason="terminal", ai_action=None)
            validate_teacher_label(state)
        return state

    def reset(self, **kwargs):
        state, info = super().reset(**kwargs)
        info.update(observer_only=True, observation_phase="rule_decision",
                    reward_is_placeholder=True)
        return state, info

    def step(self, action=None):
        previous = self._current_state
        if previous is None or self._client_sock is None or previous.get("battle_over"):
            raise RuntimeError("Call reset() before reading a Rule AI decision")
        # Accept the document's old step(valid_actions[idx]) form only as an
        # assertion. It never sends bytes or controls either army. step() also
        # advances unrepresentable (-1) decisions without negative indexing.
        if action is not None:
            index = previous["ai_action_index"]
            if index < 0 or action != previous["valid_actions"][index]:
                raise ValueError("Rule observation does not accept external actions; use step()")
        state = self._receive_state()
        if state is None:
            raise RuntimeError("Rule observer disconnected before its terminal packet")
        self._step_count += 1
        self._current_state = state
        return state, 0.0, bool(state["battle_over"]), False, dict(
            observer_only=True, reward_is_placeholder=True, protocol_error=False,
            step_count=self._step_count, winner_side=state.get("winner_side"),
            termination_reason=state.get("termination_reason"),
            labelled=previous["ai_action_index"] >= 0)

    def query_teacher(self):
        raise RuntimeError("Rule observer already exports actual decisions; it accepts no control requests")
