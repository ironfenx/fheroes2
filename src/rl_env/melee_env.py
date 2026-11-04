"""Normalized rewards used only by the opt-in basic melee curriculum."""
import numpy as np
from candidate_policy import route_distances
from fheroes2_env import Fheroes2Env, _side_hp_total
from vt2_observation import encode_observation, BOARD_OFFSET, RELATION_OFFSET
from contact_duel import swordsman_solution, swordsman_action_values


class MeleeTrainingEnv(Fheroes2Env):
    """Melee curriculum env.

    Branch simulation is inherited from :class:`Fheroes2Env`:
    ``snapshot()`` / ``restore(token)`` / ``probe(action, token)`` / ``commit(action, token)``.
    Use ``probe`` for counterfactual trials and ``commit`` for the one real action.
    """

    reward_version = "melee_v2"
    terminal_weight = 1.0

    def reset(self, **kwargs):
        state, info = super().reset(**kwargs)
        if getattr(self, "scenario_bank", None):
            # A scene whose battle is already over in the first packet (for example an
            # archer stack against a peasant stack) is consumed by the engine and never
            # becomes an episode.  The previous code raised here, which killed the run;
            # worse, it returned before advancing _scene_index, so every later battle
            # loaded the wrong scene.  Advance past the skipped ones and carry on.
            skipped = int(info.get("skipped_terminal_connections", 0) or 0)
            if skipped:
                self.skipped_scenes = getattr(self, "skipped_scenes", 0) + skipped
            self._scene_index = getattr(self, "_scene_index", -1) + 1 + skipped
            scene = self.scenario_bank[self._scene_index % len(self.scenario_bank)]
            self.opponent_is_dummy = scene["dummy"]
        self._last_move_cell = None
        self._last_move_backtrack = False
        self._last_action_actor_uid = None
        self._move_source_by_uid = {}
        self._last_action = None
        self.initial_hp = {side: max(1, sum((u.get("count", 0) + u.get("dead", 0)) * u.get("hp_per_unit", 1)
                                           for u in state["units"] if u["side"] == side))
                           for side in ("attacker", "defender")}
        # Baseline for the ranged-survival term in melee_v5.
        self._archer_hp_start = sum(u.get("hp_total", 0) for u in state["units"]
                                    if u.get("side") == self.agent_side and u.get("is_archer")) or None
        return state, info

    def step(self, action):
        self._record_action_context(action)
        return super().step(action)

    def _record_action_context(self, action):
        current_state = getattr(self, "_current_state", None) or {}
        self._last_action_actor_uid = current_state.get("current_unit_uid")
        self._last_move_backtrack = False
        if action["type"] == "MOVE":
            current = next((u for u in current_state.get("units", [])
                            if u.get("uid") == self._last_action_actor_uid), None)
            self._last_move_cell = action.get("target_cell")
            if current is not None:
                source = current.get("head_cell")
                previous_source = self._move_source_by_uid.get(self._last_action_actor_uid)
                self._last_move_backtrack = self._last_move_cell == previous_source
                self._move_source_by_uid[self._last_action_actor_uid] = source
        else:
            self._last_move_cell = None
        self._last_action = dict(action)

    def _archer_survival(self, state):
        """Fraction of the initial ranged strength still alive on our side.

        Counts total HP of our archer stacks, normalised by what they had at the start, so a
        partial loss registers proportionally instead of only when a stack disappears.
        """
        if state is None:
            return 0.0
        archers = [u for u in state.get("units", [])
                   if u.get("side") == self.agent_side and u.get("is_archer")]
        if not archers:
            return 0.0
        total = sum(u.get("hp_total", 0) for u in archers)
        if not hasattr(self, "_archer_hp_start") or self._archer_hp_start is None:
            return 1.0 if total > 0 else 0.0
        if self._archer_hp_start <= 0:
            return 0.0
        return min(1.0, total / self._archer_hp_start)

    def _calculate_reward(self, state, next_state):
        if self.reward_version in ("melee_stage1_o_win", "melee_stage1_o_win_push", "melee_stage1_o_win_progress", "melee_stage1_o_win_guard"):
            terminal = 0.0
            if next_state["battle_over"]:
                normal_win = (next_state.get("termination_reason") == "army_defeated"
                              and next_state.get("winner_side") == self.agent_side)
                terminal = self.terminal_weight * (10.0 if normal_win else -10.0)
            action_quality = 0.0
            if self.reward_version == "melee_stage1_o_win_push" and getattr(self, "opponent_is_dummy", False) and not next_state["battle_over"]:
                if self._last_action_type == "MOVE":
                    action_quality = self._action_quality_shaping(state)
                elif self._last_action_type == "SKIP":
                    action_quality = -getattr(self, "dummy_skip_penalty", .2)
            progress = 0.0
            if self.reward_version == "melee_stage1_o_win_progress" and getattr(self, "opponent_is_dummy", False):
                # Apply the same state potential to every action, including
                # retreats from attack range. Closed walks cannot farm progress.
                progress = getattr(self, "approach_potential_weight", .5) * (
                    getattr(self, "shaping_gamma", .99) * self._potential(next_state, safety=False)
                    - self._potential(state, safety=False))
                action_quality = -getattr(self, "step_cost", .02)
            if self.reward_version == "melee_stage1_o_win_guard":
                # The previous sparse-win approach update produced a visible
                # 96 <-> 92 MOVE loop in an advantage duel.  Keep every legal
                # action available, but make observable progress and retreat
                # loops costly for every training side.  These are engine
                # facts, not opponent action labels.
                if self._last_action_type == "MOVE":
                    progress = self._move_progress(state)
                action_quality = -getattr(self, "step_cost", .02)
                if self._last_action_type == "MOVE":
                    action_quality += self._action_quality_shaping(state)
                    if getattr(self, "_last_move_backtrack", False):
                        action_quality -= .35
                elif self._last_action_type == "SKIP" and not any(
                        action.get("type") == "ATTACK" for action in state.get("valid_actions", [])):
                    action_quality -= .05
                if self._steps_since_last_damage > 20:
                    action_quality -= min(.75, .02 * (self._steps_since_last_damage - 20))
                if any(action.get("type") == "ATTACK" for action in state.get("valid_actions", [])) \
                        and self._last_action_type != "ATTACK":
                    action_quality -= .15
            breakdown = dict(hp_efficiency=0.0, kill_value=0.0, position_value=progress,
                             threat_management=0.0, action_quality=action_quality, terminal=terminal)
            breakdown["total"] = sum(breakdown.values())
            return breakdown["total"], breakdown
        if self.reward_version not in ("melee_v2", "melee_v3", "melee_v4", "melee_v6"):
            if self.reward_version == "melee_stage1_m_contact":
                return self._stage1_m_contact_reward(state, next_state)
            return self._stage1_reward(state, next_state)
        enemy = self._get_enemy_side()
        enemy_loss = max(0, _side_hp_total(state, enemy) - _side_hp_total(next_state, enemy)) / self.initial_hp[enemy]
        own_loss = max(0, _side_hp_total(state, self.agent_side) - _side_hp_total(next_state, self.agent_side)) / self.initial_hp[self.agent_side]
        damage = 4.0 * (enemy_loss - 1.25 * own_loss)
        quality = -0.04
        if self._last_action_type == "ATTACK" and enemy_loss > 0:
            quality += 0.1
        if self._last_action_type == "SKIP":
            quality -= 0.1
        can_attack = any(a["type"] == "ATTACK" for a in state["valid_actions"])
        if can_attack and self._last_action_type != "ATTACK":
            quality -= 0.25
        if self.reward_version == "melee_v4" and self._last_action_type == "SKIP":
            # Holding ground is not a mistake when the opponent is about to
            # arrive: stepping into its reach means eating the first hit, and
            # the equal-swordsman reference that waits then strikes scores far
            # above every model trained with melee_v2.  Waive the SKIP cost
            # whenever no attack is available.  Dummy opponents are excluded on
            # purpose: waiting against a passive stack is the regression this
            # project already fixed once, and it must not come back here.
            #
            # v4b note: the first version additionally required
            # _enemy_reaches_next_turn(), which almost never held at the turns
            # where the policy actually chose to advance (both sides still out
            # of reach), so the waiver never fired.  Restricting by reach was
            # removed; the dummy exclusion is what carries the safety.
            if not can_attack and not getattr(self, "opponent_is_dummy", False):
                quality += 0.1
        # Unlike the older early-return branches, inactivity applies to MOVE
        # and SKIP as well. Cap it so defeat is never preferable to winning.
        if self._steps_since_last_damage > 20:
            quality -= min(0.5, 0.02 * (self._steps_since_last_damage - 20))
        progress = terminal = 0.0
        if self._last_action_type == "MOVE" and getattr(self, "_last_move_cell", None) is not None:
            # current_unit_uid 可能指向已阵亡单位（引擎不立即切换），next() 会抛 StopIteration。
            unit = next((u for u in state["units"] if u["uid"] == state.get("current_unit_uid")), None)
            if unit is None:
                unit = {"head_cell": 0}
            board = encode_observation(state)[BOARD_OFFSET:RELATION_OFFSET].reshape(1, 8, 99)
            distances = route_distances(board, np.array([unit["head_cell"]]))[0].clip(max=30)
            improvement = int(distances[unit["head_cell"]] - distances[self._last_move_cell])
            if not can_attack:
                # Use the chosen destination on the *previous* board: an
                # opponent advancing later cannot earn a MOVE progress bonus.
                # v3 weakens nearest-enemy progress so it cannot dominate the
                # terminal signal when tactically useful moves hold position.
                # v4 inherits that weakening, which is what lets the existing
                # -0.25 "moved into a threatened cell" term become decisive.
                weak = self.reward_version in ("melee_v3", "melee_v4", "melee_v6")
                progress = (0.05 if weak else 0.2) * improvement
            if improvement <= 0:
                quality -= 0.05 if self.reward_version in ("melee_v3", "melee_v4", "melee_v6") else 0.2
            if board[0, 4, self._last_move_cell] > 0:
                quality -= 0.25
        if next_state["battle_over"]:
            winner = next_state.get("winner_side")
            remaining = _side_hp_total(next_state, self.agent_side) / self.initial_hp[self.agent_side]
            terminal = self.terminal_weight * ((10.0 + 2.0 * remaining) if winner == self.agent_side else (-10.0 if winner != "draw" else 0.0))
        breakdown = dict(hp_efficiency=damage, kill_value=0.0, position_value=progress,
                         threat_management=0.0, action_quality=quality, terminal=terminal)
        # Protecting fragile ranged units needs its own signal.  Moving an archer behind the
        # line changes nothing this turn — no damage, no kill — and only pays off two or three
        # turns later when it survives to shoot again.  With the reward above being almost
        # entirely immediate damage, that credit never reaches the move that earned it: at
        # power 20 the defender scored 0.92 with an all-melee line-up but 0.00 as soon as one
        # archer joined (same creatures otherwise), while the engine scored 0.92 there.
        # Paying a small amount every step for keeping archers alive turns the delayed benefit
        # into a signal the policy can actually attribute.
        # melee_v5 experiment, kept but off by default: paying for archer survival did not
        # lift the archer line-up off 0.00 after four rounds, and it cost the all-melee
        # line-up 0.42 (1.00 -> 0.58).  Extra shaping diluted the signal instead of adding
        # to it.  Left in place so the weights can be revisited with a longer run, but no
        # curriculum should select it until it actually helps.
        if self.reward_version == "melee_v5_off":
            archer_value = self._archer_survival(state) - self._archer_survival(next_state)
            breakdown["archer_survival"] = 1.5 * archer_value
        # melee_v6: pay a small, bounded amount every step for each archer that is both
        # alive and outside every enemy's reach.  BC taught the policy to pull archers back,
        # but melee_v2 only rewards damage, so any PPO update deleted the move: three
        # fine-tunes (lr 1e-3, 1e-4, and 3e-5 with target_kl 0.005) all scored below the BC
        # checkpoint.  Converting "will survive later" into "is safe now" gives the gradient
        # something to hold on to.  The coefficient is deliberately tiny (0.01 per archer,
        # <=3 archers seen) so it cannot dominate damage or the terminal term -- melee_v5
        # already showed what happens when survival shaping outweighs the win signal.
        if self.reward_version == "melee_v6":
            safe = sum(1 for u in next_state["units"]
                       if u.get("side") == self.agent_side and u.get("is_archer")
                       and u.get("count", 0) > 0 and u.get("enemy_threat_count", 0) == 0)
            breakdown["archer_safety"] = 0.01 * min(safe, 3)
        breakdown["total"] = sum(breakdown.values())
        return breakdown["total"], breakdown

    def _stage1_m_contact_reward(self, state, next_state):
        """Conservative contact-only exchange signal for Stage 1.

        The inherited ``melee_v2`` profile charges a fixed penalty whenever a
        legal attack is declined.  That is useful for the dummy curriculum but
        makes a low-HP contact SKIP impossible to learn.  This profile keeps
        the same material, terminal, and anti-stall terms, while removing that
        penalty only for the restricted two-stack swordsman contact state and
        subtracting a model-based regret only when ATTACK is worse than SKIP.
        The legal action mask and all engine actions remain unchanged.
        """
        enemy = self._get_enemy_side()
        enemy_loss = max(0, _side_hp_total(state, enemy) - _side_hp_total(next_state, enemy)) / self.initial_hp[enemy]
        own_loss = max(0, _side_hp_total(state, self.agent_side) - _side_hp_total(next_state, self.agent_side)) / self.initial_hp[self.agent_side]
        contact = self._exchange_hp(state) is not None
        quality = -0.04
        if self._last_action_type == "ATTACK" and enemy_loss > 0:
            quality += 0.1
        if self._last_action_type == "SKIP" and not contact:
            quality -= 0.1
        can_attack = any(a["type"] == "ATTACK" for a in state["valid_actions"])
        if can_attack and self._last_action_type != "ATTACK" and not contact:
            quality -= 0.25
        if self._steps_since_last_damage > 20:
            quality -= min(0.5, 0.02 * (self._steps_since_last_damage - 20))
        regret = self.exchange_regret_weight * self._exchange_regret_for_contact(state)
        if getattr(self, "opponent_is_dummy", False) and not can_attack and self._last_action_type == "SKIP":
            quality -= getattr(self, "dummy_skip_penalty", .2)
        terminal = 0.0
        if next_state["battle_over"]:
            winner = next_state.get("winner_side")
            remaining = _side_hp_total(next_state, self.agent_side) / self.initial_hp[self.agent_side]
            terminal = self.terminal_weight * ((10.0 + 2.0 * remaining) if winner == self.agent_side else (-10.0 if winner != "draw" else 0.0))
        breakdown = dict(hp_efficiency=4.0 * (enemy_loss - 1.25 * own_loss), kill_value=0.0,
                         position_value=0.0, threat_management=regret,
                         action_quality=quality, terminal=terminal)
        breakdown["total"] = sum(breakdown.values())
        return breakdown["total"], breakdown

    def _exchange_regret_for_contact(self, state):
        """Return negative regret for an inferior contact ATTACK/SKIP choice."""
        hp = self._exchange_hp(state)
        if hp is None or self._last_action_type not in ("ATTACK", "SKIP"):
            return 0.0
        attack, skip = swordsman_action_values()[:, hp[0], hp[1]]
        chosen = attack if self._last_action_type == "ATTACK" else skip
        return float(chosen - max(attack, skip))

    def _potential(self, state, safety=True):
        """Bounded approach/safety estimate for narrow walking melee only."""
        if state["battle_over"]:
            return 0.0
        unit = next(u for u in state["units"] if u["uid"] == state["current_unit_uid"])
        board = encode_observation(state)[BOARD_OFFSET:RELATION_OFFSET].reshape(1, 8, 99)
        distance = float(route_distances(board, np.array([unit["head_cell"]]))[0, unit["head_cell"]])
        if not safety:
            return -min(distance, 30) / 30
        can_attack = any(a["type"] == "ATTACK" for a in state["valid_actions"])
        units = {u["uid"]: u for u in state["units"]}
        imminent = any(units[r["uid"]]["side"] != self.agent_side
                       and r.get("target_can_reach_current_next_turn", False)
                       and (not units[r["uid"]]["has_moved"] or units[r["uid"]]["speed"] >= unit["speed"])
                       for r in state["unit_relations"] if r.get("uid") in units)
        return float(np.clip(-min(distance, 30) / 30 - (0.5 if imminent and not can_attack else 0), -1, 0))

    def _move_progress(self, state):
        """Score the selected move using both cells on the same visible board."""
        uid = getattr(self, "_last_action_actor_uid", None)
        unit = next((u for u in state.get("units", []) if u.get("uid") == uid), None)
        target = getattr(self, "_last_move_cell", None)
        if unit is None or target is None:
            return 0.0
        try:
            source = int(unit["head_cell"])
            target = int(target)
            if not 0 <= source < 99 or not 0 <= target < 99:
                return 0.0
            board = encode_observation(state)[BOARD_OFFSET:RELATION_OFFSET].reshape(1, 8, 99)
            distances = route_distances(board, np.array([source]))[0].clip(max=30)
            improvement = float(distances[source] - distances[target])
        except (KeyError, TypeError, ValueError, IndexError):
            return 0.0
        return getattr(self, "approach_potential_weight", .5) * improvement / 30.0

    def _stage1_reward(self, state, next_state):
        versions = ("melee_stage1_b", "melee_stage1_b_equal_cost", "melee_stage1_c", "melee_stage1_e_exchange", "melee_stage1_f_regret", "melee_stage1_g_contact", "melee_stage1_h_mutual", "melee_stage1_i_initiative", "melee_stage1_j_action", "melee_stage1_k_tactical", "melee_stage1_l_exchange_advantage", "melee_stage1_n_timing", "melee_stage1_p_defender_contact")
        if self.reward_version not in versions:
            raise ValueError(f"Unknown reward version: {self.reward_version}")
        enemy = self._get_enemy_side()
        # Signed changes cancel restoration; action types receive no bonus or
        # penalty. The ordinary four-mode environment keeps its own rewards.
        enemy_loss = (_side_hp_total(state, enemy) - _side_hp_total(next_state, enemy)) / self.initial_hp[enemy]
        own_loss = (_side_hp_total(state, self.agent_side) - _side_hp_total(next_state, self.agent_side)) / self.initial_hp[self.agent_side]
        own_weight = 1.0 if self.reward_version in ("melee_stage1_b_equal_cost", "melee_stage1_e_exchange", "melee_stage1_f_regret", "melee_stage1_g_contact", "melee_stage1_h_mutual", "melee_stage1_i_initiative", "melee_stage1_k_tactical", "melee_stage1_l_exchange_advantage", "melee_stage1_n_timing") else 1.25
        potential = 0.2 * (getattr(self, "shaping_gamma", 0.99) * self._potential(next_state) - self._potential(state)) if self.reward_version == "melee_stage1_c" else 0.0
        if self.reward_version == "melee_stage1_e_exchange":
            potential = 2.0 * (getattr(self, "shaping_gamma", 0.99) * self._exchange_potential(next_state)
                               - self._exchange_potential(state))
        if self.reward_version in ("melee_stage1_g_contact", "melee_stage1_h_mutual", "melee_stage1_k_tactical", "melee_stage1_l_exchange_advantage"):
            potential = getattr(self, "approach_potential_weight", .5) * (getattr(self, "shaping_gamma", .99) * self._potential(next_state)
                                                                         - self._potential(state))
        terminal = 0.0
        if next_state["battle_over"]:
            reason = next_state.get("termination_reason", "army_defeated")
            remaining = _side_hp_total(next_state, self.agent_side) / self.initial_hp[self.agent_side]
            winner = next_state.get("winner_side")
            terminal = self.terminal_weight * (-10.0 if reason.endswith("guard") else
                        10.0 + 2.0 * remaining if winner == self.agent_side else -10.0 if winner != "draw" else 0.0)
        regret = self._exchange_regret(state) if self.reward_version in ("melee_stage1_f_regret", "melee_stage1_g_contact", "melee_stage1_h_mutual", "melee_stage1_i_initiative", "melee_stage1_k_tactical") else 0.
        if self.reward_version in ("melee_stage1_g_contact", "melee_stage1_h_mutual", "melee_stage1_k_tactical") and getattr(self, "opponent_is_dummy", False):
            regret = 0.
        if self.reward_version == "melee_stage1_l_exchange_advantage":
            regret = self._exchange_action_advantage(state)
        if self.reward_version == "melee_stage1_p_defender_contact" and self.agent_side == "defender":
            regret = self._exchange_action_advantage(state)
        quality = -getattr(self, "step_cost", .02) if self.reward_version in ("melee_stage1_g_contact", "melee_stage1_h_mutual", "melee_stage1_i_initiative", "melee_stage1_k_tactical", "melee_stage1_l_exchange_advantage", "melee_stage1_n_timing", "melee_stage1_p_defender_contact") else 0.
        if self.reward_version == "melee_stage1_i_initiative":
            # A temporary, explicitly scoped curriculum signal: in an equal
            # two-stack swordsman duel, preserve the current unit's action
            # while no attack is available.  The signal is removed in later
            # stages; it does not alter the legal action mask or supply an
            # opponent action label.  Dummy and advantage scenes are excluded
            # so this cannot be farmed by waiting against a weak opponent.
            living = [u for u in state["units"] if u.get("hp_total", 0) > 0]
            equal_swordsmen = (len(living) == 2 and
                               all(u.get("monster_id") == 6 for u in living) and
                               self.initial_hp.get("attacker") == self.initial_hp.get("defender"))
            can_attack = any(a["type"] == "ATTACK" for a in state["valid_actions"])
            if equal_swordsmen and not can_attack and self._last_action_type == "SKIP":
                quality += getattr(self, "initiative_skip_bonus", .1)
        if self.reward_version == "melee_stage1_n_timing":
            current = next((u for u in state.get("units", []) if u.get("uid") == state.get("current_unit_uid")), None)
            enemies = {u.get("uid"): u for u in state.get("units", []) if u.get("side") != self.agent_side and u.get("hp_total", 0) > 0}
            imminent = bool(current and any(
                enemies.get(r.get("uid"), {}).get("side") != self.agent_side
                and r.get("target_can_reach_current_next_turn", False)
                and (not enemies.get(r.get("uid"), {}).get("has_moved", False)
                     or enemies.get(r.get("uid"), {}).get("speed", 0) >= current.get("speed", 0))
                for r in state.get("unit_relations", []) if r.get("uid") in enemies))
            can_attack = any(a.get("type") == "ATTACK" for a in state.get("valid_actions", []))
            if not can_attack and self._last_action_type == "SKIP":
                quality += getattr(self, "initiative_skip_bonus", .1) if imminent else -.03
            elif not can_attack and self._last_action_type == "MOVE" and not imminent:
                quality += .03 * min(1.0, max(0.0, self._action_quality_shaping(state) / max(.01, getattr(self, "action_quality_weight", 1.0))))
            if getattr(self, "opponent_is_dummy", False) and not can_attack and self._last_action_type == "SKIP":
                quality -= getattr(self, "dummy_skip_penalty", .2)
        if self.reward_version in ("melee_stage1_j_action", "melee_stage1_k_tactical"):
            quality += self._action_quality_shaping(state)
        if self.reward_version in ("melee_stage1_k_tactical", "melee_stage1_l_exchange_advantage"):
            # A dummy opponent never advances to meet us.  A small, scoped
            # SKIP penalty prevents the policy from collecting an effectively
            # neutral loop after the first move while leaving equal duels free
            # to preserve initiative through SKIP.
            can_attack = any(a.get("type") == "ATTACK" for a in state.get("valid_actions", []))
            if getattr(self, "opponent_is_dummy", False) and not can_attack and self._last_action_type == "SKIP":
                quality -= getattr(self, "dummy_skip_penalty", .2)
        breakdown = dict(hp_efficiency=4.0 * (enemy_loss - own_weight * own_loss), kill_value=0.0,
                         position_value=potential, threat_management=regret, action_quality=quality, terminal=terminal)
        breakdown["total"] = sum(breakdown.values())
        return breakdown["total"], breakdown

    def _action_quality_shaping(self, state):
        """Dense mechanics signal for choosing a strong legal action.

        The bridge already exposes expected damage, retaliation, and kills for
        each legal ATTACK.  Reward the selected attack relative to the best
        currently available attack, so the policy learns attack positions as
        well as attack timing.  MOVE receives a bounded distance improvement
        signal when no attack is available.  This reads engine facts only and
        does not copy Rule AI decisions or modify the legal mask.
        """
        features = state.get("action_features", [])
        actions = state.get("valid_actions", [])
        if not features or self._last_action is None:
            return 0.0
        selected = next((feature for action, feature in zip(actions, features)
                         if action == self._last_action), None)
        if selected is None:
            return 0.0
        attacks = [feature for action, feature in zip(actions, features)
                   if action.get("type") == "ATTACK"]
        enemy = self._get_enemy_side()
        enemy_hp = max(1.0, float(self.initial_hp[enemy]))
        if selected.get("type") == "ATTACK" and attacks:
            enemy_count = max(1.0, float(sum(u.get("count", 0) for u in state.get("units", [])
                                             if u.get("side") == enemy)))
            def score(feature):
                damage = float(feature.get("expected_damage", 0.0))
                retaliation = float(feature.get("expected_retaliation", 0.0))
                kills = float(feature.get("expected_kills", 0.0))
                return (damage - retaliation) / enemy_hp + 0.05 * kills / enemy_count
            best = max(score(feature) for feature in attacks)
            return getattr(self, "action_quality_weight", 1.0) * (score(selected) - best)
        if selected.get("type") == "MOVE" and not attacks:
            # move_distance is the cost of the selected route, so rewarding it
            # directly teaches the policy to take longer walks.  Recompute the
            # visible distance-to-enemy change instead; this is bounded and
            # uses the same engine board facts as the ordinary melee reward.
            target_cell = selected.get("target_cell")
            try:
                unit = next(u for u in state["units"] if u["uid"] == state["current_unit_uid"])
                current_cell = int(unit["head_cell"])
                board = encode_observation(state)[BOARD_OFFSET:RELATION_OFFSET].reshape(1, 8, 99)
                distances = route_distances(board, np.array([current_cell]))[0].clip(max=30)
                improvement = float(distances[current_cell] - distances[int(target_cell)])
            except (KeyError, TypeError, ValueError, StopIteration):
                return 0.0
            return getattr(self, "action_quality_weight", 1.0) * float(np.clip(0.01 * improvement, -0.05, 0.05))
        return 0.0

    def _exchange_potential(self, state):
        """Temporary visible-state value; never a label, mask or forced action."""
        hp = self._exchange_hp(state)
        if hp is None:
            return 0.
        values, _ = swordsman_solution()
        return float(values[hp] - .5)

    def _exchange_hp(self, state, allow_approach=False):
        if state["battle_over"] or state.get("is_siege"):
            return None
        living = [u for u in state["units"] if u["hp_total"] > 0]
        if len(living) != 2 or any(u.get("monster_id") != 6 or u.get("speed") != 4
                                   or u.get("attack") != 7 or u.get("defense") != 9
                                   or u.get("morale") != 0 or u.get("luck") != 0
                                   or u.get("spell_effects") or not 0 < u["hp_total"] <= 1200 for u in living):
            return None
        own = next(u for u in living if u["side"] == self.agent_side)
        enemy = next(u for u in living if u["side"] != self.agent_side)
        contact = any(a["type"] == "ATTACK" and a.get("move_cell", -1) < 0 for a in state["valid_actions"])
        if allow_approach and any(a["type"] == "ATTACK" for a in state["valid_actions"]):
            contact |= any(r["uid"] == enemy["uid"] and r.get("target_can_reach_current_next_turn", False)
                           for r in state.get("unit_relations", []))
        if not contact or not enemy["retaliation_allowed"]:
            return None
        return int(own["hp_total"]), int(enemy["hp_total"])

    def _exchange_regret(self, state):
        hp = self._exchange_hp(state, allow_approach=self.reward_version == "melee_stage1_h_mutual")
        if hp is None or self._last_action_type not in ("ATTACK", "SKIP"):
            return 0.
        attack, skip = swordsman_action_values()[:, hp[0], hp[1]]
        chosen = attack if self._last_action_type == "ATTACK" else skip
        return getattr(self, "exchange_regret_weight", 2.) * float(chosen - max(attack, skip))

    def _exchange_action_advantage(self, state):
        """Symmetric temporary advantage for the two legal contact choices.

        The restricted exchange DP provides two action values for the same
        visible HP state.  Giving the selected action its signed advantage
        makes the signal learnable even when both choices eventually win;
        this remains scoped to ordinary two-stack swordsman contact and never
        changes the action mask.
        """
        hp = self._exchange_hp(state)
        if hp is None or self._last_action_type not in ("ATTACK", "SKIP"):
            return 0.0
        attack, skip = swordsman_action_values()[:, hp[0], hp[1]]
        advantage = attack - skip if self._last_action_type == "ATTACK" else skip - attack
        return getattr(self, "exchange_advantage_weight", 4.0) * float(advantage)
