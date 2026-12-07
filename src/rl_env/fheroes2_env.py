"""
fheroes2 Battle Reinforcement Learning Environment
====================================================

This module wraps the fheroes2 battle engine into a Gymnasium-compatible
environment. Communication with the C++ game engine is done via TCP socket:

    - Python acts as the **TCP Server** (binds 127.0.0.1:port, listens).
    - C++ (fheroes2) acts as the **TCP Client** (connects on battle start).

Wire protocol (identical on both directions):
    [4 bytes big-endian length prefix] + [JSON UTF-8 payload]

State JSON (C++ -> Python) contains:
    turn_number, current_unit_uid, attacker_color, defender_color,
    is_siege, board_width, board_height, units[], heroes,
    turn_order[], board_obstacles[], valid_actions[], battle_over

Action JSON (Python -> C++) format:
    {"type": "action", "action": {"type": "SKIP"|"MOVE"|"ATTACK"|...,
                                  "target_cell"/"target_uid"/... : ...}}

Usage:
    env = Fheroes2Env(port=8080)
    obs, info = env.reset()
    done = False
    while not done:
        action = random.choice(obs["valid_actions"])
        obs, reward, done, truncated, info = env.step(action)
"""

import json
from vt2_observation import validate_state, VT2ProtocolError
import logging
import socket
import struct
import time
from typing import Any, Dict, List, Optional, Tuple

try:
    import gymnasium as gym
    from gymnasium import spaces
    import numpy as np
    GYM_AVAILABLE = True
except ImportError:
    try:
        import gym
        from gym import spaces
        import numpy as np
        GYM_AVAILABLE = True
    except ImportError:
        GYM_AVAILABLE = False
        gym = None
        spaces = None
        np = None

logger = logging.getLogger("fheroes2_env")


# ---------------------------------------------------------------------------
# Socket helpers — 4-byte big-endian length prefix + JSON UTF-8 payload
# ---------------------------------------------------------------------------

def _send_message(sock: socket.socket, data: bytes) -> bool:
    """
    Send a length-prefixed message over the socket.

    Args:
        sock: Connected TCP socket.
        data: Raw bytes of the JSON payload.

    Returns:
        True if all bytes were sent, False on failure.
    """
    length = len(data)
    prefix = struct.pack(">I", length)  # 4-byte big-endian (htonl equivalent)

    try:
        # Send length prefix
        total_sent = 0
        while total_sent < len(prefix):
            sent = sock.send(prefix[total_sent:])
            if sent == 0:
                logger.error("Socket connection broken during prefix send")
                return False
            total_sent += sent

        # Send JSON payload
        total_sent = 0
        while total_sent < len(data):
            sent = sock.send(data[total_sent:])
            if sent == 0:
                logger.error("Socket connection broken during payload send")
                return False
            total_sent += sent

        return True
    except (OSError, BrokenPipeError) as e:
        logger.error("Send error: %s", e)
        return False


def _wait_readable(sock, control, phase):
    """Honor controls even while waiting for the game; pauses suspend timeout."""
    import select
    import time
    remaining = sock.gettimeout()
    while True:
        control.poll(phase)
        started = time.monotonic()
        delay = 0.1 if remaining is None else min(0.1, max(0, remaining))
        if select.select([sock], [], [], delay)[0]:
            return True
        if remaining is not None:
            remaining -= time.monotonic() - started
            if remaining <= 0:
                return False


def _recv_exact(sock: socket.socket, num_bytes: int, control=None) -> Optional[bytes]:
    """
    Receive exactly *num_bytes* from the socket.

    Returns:
        The received bytes, or None if the connection closed prematurely.
    """
    chunks: List[bytes] = []
    remaining = num_bytes
    while remaining > 0:
        if control is not None and not _wait_readable(sock, control, "receiving game state"):
            return None
        try:
            chunk = sock.recv(remaining)
        except (OSError, ConnectionResetError) as e:
            logger.error("Recv error: %s", e)
            return None
        if not chunk:
            # Connection closed by peer
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _recv_message(sock: socket.socket, control=None) -> Optional[Dict[str, Any]]:
    """
    Receive a length-prefixed JSON message from the socket.

    Returns:
        Parsed dict, or None if connection closed / parse failed.
    """
    # Step 1: Read 4-byte length prefix
    prefix = _recv_exact(sock, 4, control)
    if prefix is None:
        return None

    length = struct.unpack(">I", prefix)[0]  # ntohl equivalent
    if length == 0 or length > 50 * 1024 * 1024:
        logger.error("Invalid message length: %d", length)
        return None

    # Step 2: Read JSON payload
    payload = _recv_exact(sock, length, control)
    if payload is None:
        return None

    # Step 3: Parse JSON
    try:
        return json.loads(payload.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        logger.error("JSON parse error: %s\nRaw: %s", e, payload[:200])
        return None


# ---------------------------------------------------------------------------
# VT2 Reward helpers — module-level utility functions
# ---------------------------------------------------------------------------

# Monster ID -> approximate strength value (from Monster::GetMonsterStrength)
MONSTER_STRENGTH_MAP: Dict[int, float] = {
    1: 10,   # Peasant
    2: 25,   # Archer
    3: 30,   # Ranger
    4: 20,   # Pikeman
    5: 25,   # Veteran Pikeman
    6: 40,   # Swordsman
    7: 50,   # Master Swordsman
    8: 50,   # Cavalry
    9: 60,   # Champion
    10: 55,  # Paladin
    11: 70,  # Crusader
    12: 25,  # Archer (alt index)
    14: 15,  # Goblin
    15: 15,  # Orc
    16: 20,  # Orc Chief
    17: 18,  # Wolf
    18: 40,  # Swordsman (alt index)
    19: 45,  # Ogre
    20: 55,  # Ogre Lord
    34: 15,  # Orc (alt index)
    36: 45,  # Ogre (alt index)
    38: 18,  # Wolf (alt index)
}


def _side_hp_total(state: Dict[str, Any], side: str) -> int:
    return sum(u.get("hp_total", 0) for u in state.get("units", []) if u.get("side") == side)


def _count_enemies_can_attack_from_here(state: Dict[str, Any]) -> int:
    return sum(1 for e in state.get("distance_matrix", {}).get("enemies", [])
               if e.get("can_attack_from_here"))


def _count_units_under_threat(state: Dict[str, Any], side: str) -> int:
    return sum(1 for u in state.get("units", [])
               if u.get("side") == side and u.get("is_under_threat"))


def _nearest_enemy_distance(state: Dict[str, Any]) -> Optional[int]:
    enemies = state.get("distance_matrix", {}).get("enemies", [])
    valid = [e.get("distance") for e in enemies if e.get("distance", -1) >= 0]
    return min(valid) if valid else None


def _get_unit_by_uid(state: Dict[str, Any], uid: Optional[int]) -> Optional[Dict]:
    if uid is None:
        return None
    for u in state.get("units", []):
        if u.get("uid") == uid:
            return u
    return None


def _count_alive_units(state: Dict[str, Any], side: str) -> int:
    return sum(1 for u in state.get("units", [])
               if u.get("side") == side and u.get("count", 0) > 0 and u.get("hp_total", 0) > 0)


def _count_total_units(state: Dict[str, Any], side: str) -> int:
    return sum(1 for u in state.get("units", []) if u.get("side") == side)


# ---------------------------------------------------------------------------
# Gymnasium Environment
# ---------------------------------------------------------------------------

class Fheroes2Env(gym.Env if GYM_AVAILABLE else object):
    """
    fheroes2 Battle RL Environment.

    Lifecycle:
        1. __init__  -> creates TCP server socket (listening, not yet accepting)
        2. reset()   -> accepts C++ client connection, receives first state
        3. step()    -> sends action, receives next state
        4. close()   -> tears down socket

    The C++ game connects when a battle starts (triggered by the
    FHEROES2_RL_PORT environment variable).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        port: int = 8080,
        host: str = "127.0.0.1",
        accept_timeout: float = 120.0,
        recv_timeout: float = 60.0,
        agent_side: str = "attacker",
        self_play: bool = False,
        reward_hp_weight: float = 1.0,
        reward_kill_bonus: float = 50.0,
        reward_time_penalty: float = 0.1,
        reward_win_bonus: float = 500.0,
        reward_lose_penalty: float = 500.0,
        # ====== VT2 six-component reward parameters ======
        reward_kill_per_strength: float = 2.5,
        reward_kill_archer_multiplier: float = 1.3,
        reward_kill_special_multiplier: float = 1.5,
        reward_kill_low_hp_multiplier: float = 0.7,
        reward_kill_full_hp_multiplier: float = 1.5,
        reward_hp_no_retaliation_bonus: float = 1.5,
        reward_hp_high_value_target_bonus: float = 1.3,
        reward_hp_low_value_target_penalty: float = 0.7,
        reward_hp_bad_trade_penalty: float = 0.3,
        reward_stall_threshold_steps: int = 3,
        reward_stall_penalty_per_step: float = 0.3,
        reward_pointless_skip_penalty: float = 1.0,
        reward_pointless_move_penalty: float = 0.5,
        reward_effective_attack_bonus: float = 0.2,
        reward_position_improvement_weight: float = 0.05,
        reward_threat_attention_bonus: float = 0.3,
        reward_threat_ignore_penalty: float = 0.2,
        reward_threat_elimination_weight: float = 0.01,
        reward_terminal_quality_perfect: float = 1.5,
        reward_terminal_quality_pyrrhic: float = 0.6,
        strict_opponent: bool = False,
    ):
        """
        Args:
            port:         TCP port to listen on (must match FHEROES2_RL_PORT).
            host:         Bind address, default 127.0.0.1 (localhost only).
            accept_timeout: How long (seconds) to wait for C++ to connect
                            during reset(). Default 120s.
            recv_timeout:   Socket recv timeout in seconds. Default 60s
                            (matches C++ side SO_RCVTIMEO).
            agent_side:     Which side the RL agent learns from: "attacker" or
                            "defender". In self-play mode, the other side is
                            controlled by the same model in inference-only mode.
            self_play:      If True, the env internally handles opponent turns
                            using the inference callback (set via
                            set_inference_fn). PPO only sees agent_side states.
            reward_hp_weight:   Weight for HP differential reward component.
            reward_kill_bonus:  Bonus per enemy stack eliminated. Default 50.0.
            reward_time_penalty: Per-step time penalty. Default 0.1.
            reward_win_bonus:   Terminal bonus when the agent wins. Default 500.0.
            reward_lose_penalty: Terminal penalty when the agent loses. Default 500.0.
        """
        super().__init__()

        self.port = port
        self.host = host
        self.accept_timeout = accept_timeout
        self.recv_timeout = recv_timeout

        # Which side the RL agent controls / learns from
        self.agent_side = agent_side
        self.self_play = self_play
        self.strict_opponent = strict_opponent

        # Inference callback for self-play: set externally via set_inference_fn
        # Signature: fn(state_dict) -> action_dict
        self._inference_fn = None

        # Reward shaping coefficients
        self.reward_hp_weight = reward_hp_weight
        self.reward_kill_bonus = reward_kill_bonus
        self.reward_time_penalty = reward_time_penalty
        self.reward_win_bonus = reward_win_bonus
        self.reward_lose_penalty = reward_lose_penalty

        # VT2 six-component reward parameters
        self.reward_kill_per_strength = reward_kill_per_strength
        self.reward_kill_archer_multiplier = reward_kill_archer_multiplier
        self.reward_kill_special_multiplier = reward_kill_special_multiplier
        self.reward_kill_low_hp_multiplier = reward_kill_low_hp_multiplier
        self.reward_kill_full_hp_multiplier = reward_kill_full_hp_multiplier
        self.reward_hp_no_retaliation_bonus = reward_hp_no_retaliation_bonus
        self.reward_hp_high_value_target_bonus = reward_hp_high_value_target_bonus
        self.reward_hp_low_value_target_penalty = reward_hp_low_value_target_penalty
        self.reward_hp_bad_trade_penalty = reward_hp_bad_trade_penalty
        self.reward_stall_threshold_steps = reward_stall_threshold_steps
        self.reward_stall_penalty_per_step = reward_stall_penalty_per_step
        self.reward_pointless_skip_penalty = reward_pointless_skip_penalty
        self.reward_pointless_move_penalty = reward_pointless_move_penalty
        self.reward_effective_attack_bonus = reward_effective_attack_bonus
        self.reward_position_improvement_weight = reward_position_improvement_weight
        self.reward_threat_attention_bonus = reward_threat_attention_bonus
        self.reward_threat_ignore_penalty = reward_threat_ignore_penalty
        self.reward_threat_elimination_weight = reward_threat_elimination_weight
        self.reward_terminal_quality_perfect = reward_terminal_quality_perfect
        self.reward_terminal_quality_pyrrhic = reward_terminal_quality_pyrrhic

        # Socket state
        self._server_sock: Optional[socket.socket] = None
        self._client_sock: Optional[socket.socket] = None

        # Current state tracking
        self._current_state: Optional[Dict[str, Any]] = None
        self._step_count: int = 0
        self._episode_truncated = False
        self._last_protocol_error = None

        # VT2 reward tracking variables
        self._last_action_type: Optional[str] = None
        self._last_target_uid: Optional[int] = None
        self._steps_since_last_damage: int = 0
        self._protocol_errors: int = 0
        self._action_feedback_counts: Dict[str, int] = {"executed": 0, "fallback": 0, "rejected": 0}

        # Observation/action spaces are intentionally loose (dict-based) since
        # the state is variable-length JSON. Subclass or wrap for specific
        # observation encoding (e.g. CNN board tensor) as needed.
        if GYM_AVAILABLE:
            self.observation_space = spaces.Dict({})
            self.action_space = spaces.Discrete(1)

        # Create and bind the server socket immediately
        self._setup_server()

    # ------------------------------------------------------------------
    # Server socket setup
    # ------------------------------------------------------------------

    def _setup_server(self):
        """Create, bind, and start listening on the TCP server socket."""
        self._server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

        try:
            self._server_sock.bind((self.host, self.port))
        except OSError as e:
            logger.error("Failed to bind %s:%d — %s", self.host, self.port, e)
            raise

        self._server_sock.listen(1)
        logger.info("RL Env server listening on %s:%d (waiting for fheroes2...)", self.host, self.port)

    def _accept_client(self) -> bool:
        """
        Accept the C++ client connection (blocking up to accept_timeout).

        Returns:
            True if a client connected, False on timeout.
        """
        if self._server_sock is None:
            logger.error("Server socket not initialized")
            return False

        self._server_sock.settimeout(self.accept_timeout)
        logger.info("Waiting for fheroes2 to connect (timeout=%ds)...", int(self.accept_timeout))

        try:
            control = getattr(self, "control", None)
            if control is not None and not _wait_readable(self._server_sock, control, "waiting for game connection"):
                return False
            client_sock, addr = self._server_sock.accept()
        except socket.timeout:
            logger.error("Timed out waiting for fheroes2 to connect after %ds", int(self.accept_timeout))
            return False
        except OSError as e:
            logger.error("Accept failed: %s", e)
            return False

        self._client_sock = client_sock
        self._client_sock.settimeout(self.recv_timeout)
        logger.info("fheroes2 connected from %s:%d", addr[0], addr[1])
        return True

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Reset the environment for a new episode.

        This blocks until the C++ game connects and sends the first decision
        state for the controlled side. The opponent may already have moved or
        cast spells, so observation["units"] is NOT the pre-action army setup.
        With FHEROES2_RL_DIAGNOSTICS=1, info["battle_initial_state"] contains
        the separate snapshot captured before either side's first action.
        In self-play mode, if the first state is the opponent's turn, the env
        internally handles it via the inference callback until the agent's
        turn is reached.

        Returns:
            (observation, info) where observation is the first agent-side state.
        """
        super().reset(seed=seed) if GYM_AVAILABLE else None

        # Clean up any existing client connection from a previous episode
        self._close_client()

        self._step_count = 0
        self._episode_truncated = False
        self._last_protocol_error = None
        self._current_state = None

        # VT2: reset reward tracking variables
        self._last_action_type = None
        self._last_target_uid = None
        self._steps_since_last_damage = 0
        self._protocol_errors = 0
        self._action_feedback_counts = {"executed": 0, "fallback": 0, "rejected": 0}

        # A battle in which the selected RL side never acted can connect only
        # to deliver its terminal packet. It is not a usable PPO episode, so
        # consume it and wait for the next battle instead of sending an action
        # back to a bridge that has already closed.
        skipped_terminal_connections = 0
        while True:
            if not self._accept_client():
                raise RuntimeError("Failed to establish connection with fheroes2")

            state = self._receive_state()
            if state is None:
                raise RuntimeError("Failed to receive initial state from fheroes2")
            if not state.get("battle_over", False) or getattr(self, "return_terminal_on_reset", False):
                break

            skipped_terminal_connections += 1
            logger.warning(
                "Ignoring terminal-only battle connection (turn %d); waiting for the next battle",
                state.get("turn_number", 0),
            )
            self._close_client()

        self._current_state = state
        logger.info("Episode started — turn %d, %d units on field",
                    state.get("turn_number", 0),
                    len(state.get("units", [])))

        # In self-play mode, skip opponent turns until we reach the agent's side
        if self.self_play and self._get_current_side(state) != self.agent_side:
            state = self._handle_opponent_turns(state)

        info = {
            "raw_state": state,
            "skipped_terminal_connections": skipped_terminal_connections,
            "observation_phase": "agent_decision",
            "battle_initial_state": state.get("battle_initial_state"),
        }
        if state.get("battle_over"):
            info.update(terminal_only=True, observation_phase="terminal_without_decision")
        return state, info

    def step(
        self,
        action: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        """
        Execute one action in the environment.

        In self-play mode, after sending the agent's action, the env internally
        handles any subsequent opponent turns (using the inference callback)
        until the agent's side comes up again or the battle ends. PPO only
        sees agent-side states and actions.

        Args:
            action: A dict matching the C++ parseActionToCommands schema,
                    e.g. {"type": "ATTACK", "target_uid": 42, "move_cell": -1}
                    The env wraps it as {"type":"action","action":{...}}.

        Returns:
            (next_state, reward, terminated, truncated, info)
        """
        if self._client_sock is None:
            raise RuntimeError("step() called before reset() or after close()")

        self._step_count += 1

        # VT2: record action context for reward calculation
        self._last_action_type = action.get("type", "UNKNOWN")
        self._last_target_uid = action.get("target_uid", None)

        # --- 1. Wrap and send the agent's action ---
        action_msg: Dict[str, Any] = {
            "type": "action",
            "action": action,
        }
        payload = json.dumps(action_msg, ensure_ascii=False).encode("utf-8")

        if not _send_message(self._client_sock, payload):
            logger.warning("Failed to send action — truncating episode")
            self._protocol_errors += 1
            return self._current_state or {}, 0.0, False, True, {"error": "send_failed", "protocol_error": True}

        # --- 2. Receive next state ---
        next_state = self._receive_state()

        if next_state is None:
            # A normal episode now carries battle_over=true. Socket close means
            # the protocol failed before the terminal transition arrived.
            logger.warning("Connection closed before terminal state after %d steps", self._step_count)
            self._protocol_errors += 1
            return self._current_state or {}, 0.0, False, True, {
                "battle_end": "connection_closed_before_terminal",
                "protocol_error": True,
            }

        # --- 3. Determine termination ---
        terminated = bool(next_state.get("battle_over", False))
        prev_state = self._current_state
        self._current_state = next_state

        # --- 4. In self-play mode, handle opponent turns internally ---
        if self.self_play and not terminated:
            if self._get_current_side(next_state) != self.agent_side:
                # Opponent's turn — run inference loop until agent's side returns
                next_state = self._handle_opponent_turns(next_state)
                if next_state is None:
                    # The opponent connection ended without a terminal packet.
                    self._protocol_errors += 1
                    return self._current_state or {}, 0.0, False, True, {
                        "battle_end": "during_opponent_turn",
                        "protocol_error": True,
                    }
                terminated = bool(next_state.get("battle_over", False))

        # --- 5. Compute reward (only from agent's perspective) ---
        # VT2: track steps since last damage dealt to enemy
        if prev_state and next_state:
            prev_enemy_hp = _side_hp_total(prev_state, self._get_enemy_side())
            next_enemy_hp = _side_hp_total(next_state, self._get_enemy_side())
            if next_enemy_hp < prev_enemy_hp:
                self._steps_since_last_damage = 0
            else:
                self._steps_since_last_damage += 1

        reward, reward_breakdown = self._calculate_reward(prev_state, next_state)

        feedback = next_state.get("last_action_feedback", {}) if next_state else {}
        if isinstance(feedback, dict):
            status = feedback.get("status")
            if status in self._action_feedback_counts:
                self._action_feedback_counts[status] += 1
            if status == "fallback":
                self._action_feedback_counts["rejected"] += 1

        info: Dict[str, Any] = {
            "step_count": self._step_count,
            "turn_number": next_state.get("turn_number", 0) if next_state else 0,
            "action_taken": action.get("type", "UNKNOWN"),
            "reward_breakdown": reward_breakdown,
            "last_action_feedback": feedback,
            "winner_side": next_state.get("winner_side") if next_state else None,
            "termination_reason": next_state.get("termination_reason") if next_state else None,
            "agent_won": next_state.get("winner_side") == self.agent_side if next_state else False,
            "protocol_error": False,
            "protocol_error_count": self._protocol_errors,
            "action_feedback_counts": dict(self._action_feedback_counts),
            "spell_actions_truncated": bool(prev_state.get("spell_actions_truncated", False)),
            "spell_actions_dropped": int(prev_state.get("spell_actions_dropped", 0)),
            "actions_dropped": int(prev_state.get("actions_dropped", 0)),
        }

        return next_state, reward, terminated, False, info

    # ------------------------------------------------------------------
    # Self-play helpers
    # ------------------------------------------------------------------

    def set_inference_fn(self, fn):
        """
        Set the inference callback used in self-play mode to predict
        actions for the opponent's turns.

        Args:
            fn: A callable with signature fn(state_dict) -> action_dict.
                Typically: lambda obs: model.predict(obs_wrapper(obs))[0]
        """
        self._inference_fn = fn

    def _get_current_side(self, state: Dict[str, Any]) -> str:
        """Return 'attacker' or 'defender' for the current acting unit."""
        uid = state.get("current_unit_uid")
        for unit in state.get("units", []):
            if unit.get("uid") == uid:
                return unit.get("side", "attacker")
        if self.strict_opponent and not state.get("battle_over", False):
            raise VT2ProtocolError(f"current_unit_uid {uid!r} is not present in state units")
        return "attacker"

    def _handle_opponent_turns(self, state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        In self-play mode, handle one or more opponent turns internally.

        Uses the inference callback to predict actions, sends them to C++,
        and loops until the agent's side comes up or the battle ends.

        Returns:
            The next agent-side state, or None if the battle ended.
        """
        if self._inference_fn is None:
            if self.strict_opponent:
                raise VT2ProtocolError("strict opponent inference requires an inference_fn")
            logger.warning("Self-play mode but no inference_fn set — skipping opponent turn with SKIP")
            return self._send_and_recv({"type": "SKIP"})

        while True:
            current_side = self._get_current_side(state)
            if current_side == self.agent_side:
                # Agent's turn — return to PPO
                self._current_state = state
                return state

            if state.get("battle_over", False):
                # Battle ended
                self._current_state = state
                return state

            # Opponent's turn — predict action via inference callback
            try:
                opp_action = self._inference_fn(state)
            except VT2ProtocolError:
                raise
            except Exception as e:
                if self.strict_opponent:
                    raise VT2ProtocolError(f"strict opponent inference failed: {e}") from e
                logger.warning("Inference callback failed: %s — using SKIP", e)
                opp_action = {"type": "SKIP"}

            if self.strict_opponent and (not isinstance(opp_action, dict) or not opp_action or "type" not in opp_action):
                raise VT2ProtocolError("strict opponent inference must return a non-empty action dict with a type")

            # Send opponent action and receive next state
            next_state = self._send_and_recv(opp_action)
            if next_state is None:
                # Battle ended
                self._current_state = state
                return None

            state = next_state

    def _send_and_recv(self, action: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Send an action dict to C++ and receive the next state."""
        if self._client_sock is None:
            return None

        action_msg = {"type": "action", "action": action}
        payload = json.dumps(action_msg, ensure_ascii=False).encode("utf-8")

        if not _send_message(self._client_sock, payload):
            return None

        return self._receive_state()

    def query_teacher(self) -> Optional[Dict[str, Any]]:
        """Ask the native Rule AI what it would do here, without moving anything.

        The engine answers by re-sending the same decision state with an extra
        ``teacher_query`` field (status + commands).  Nothing is executed, so the battle is
        bit-identical afterwards and the caller still owes a real action.  The request must be
        the bare ``{"type":"query_teacher"}`` object: the normal action wrapper would be parsed
        as an ordinary action instead.
        """
        if self._client_sock is None:
            return None
        payload = json.dumps({"type": "query_teacher"}, ensure_ascii=False).encode("utf-8")
        if not _send_message(self._client_sock, payload):
            return None
        return self._receive_state()

    # ------------------------------------------------------------------
    # Decision-point snapshot / restore (branch simulation)
    # ------------------------------------------------------------------

    def _control_request(self, message: Dict[str, Any]) -> Dict[str, Any]:
        """Send a top-level control message and return the raw reply state.

        Control messages are not actions: the engine does not advance the
        battle. Python-side reward, step counters and ``_current_state`` are
        deliberately left untouched.
        """
        if self._client_sock is None:
            raise RuntimeError("control request before reset() or after close()")
        payload = json.dumps(message, ensure_ascii=False).encode("utf-8")
        if not _send_message(self._client_sock, payload):
            raise RuntimeError("failed to send control request")
        state = self._receive_state()
        if state is None:
            raise RuntimeError("connection closed during control request")
        return state

    def snapshot(self) -> str:
        """Capture the current decision point and return an opaque token.

        The engine state is unchanged. The token is bound to this battle and
        can be restored any number of times, in any order, until the battle
        ends. A branch probe must be rolled back before the episode continues.
        """
        state = self._control_request({"type": "snapshot"})
        token = (state.get("snapshot") or {}).get("token")
        if not token:
            raise RuntimeError("engine did not return a snapshot token")
        return token

    def restore(self, token: str) -> Dict[str, Any]:
        """Restore a previously captured decision point and return its state.

        This rewinds the engine only. Python-side bookkeeping is untouched:
        a branch probe is not a real transition. Use :meth:`commit` if the
        restored action should count as the episode's real action.
        """
        state = self._control_request({"type": "restore", "token": token})
        if state.get("status") == "restore_failed":
            raise ValueError(state.get("reason") or "restore failed")
        return state

    def probe(self, action: Dict[str, Any], token: Optional[str] = None) -> Dict[str, Any]:
        """Execute ``action`` on a throwaway branch and return the next raw state.

        With ``token`` the engine is restored first. Nothing on the Python side
        is recorded, so this can be called repeatedly for counterfactual
        simulation. Always finish with ``restore(token)`` before continuing the
        episode (or use :meth:`commit`).
        """
        if token is not None:
            self.restore(token)
        return self._control_request({"type": "action", "action": action})

    def commit(self, action: Dict[str, Any], token: str):
        """Restore ``token`` and execute ``action`` as the real episode step."""
        # The reward for the committed action must be computed from the
        # restored decision point, not from whatever branch was probed last.
        self._current_state = self.restore(token)
        return self.step(action)

    def _receive_state(self):
        state = _recv_message(self._client_sock, getattr(self, "control", None))
        if state is not None:
            try:
                validate_state(state, strict=True)
                if state.get("spell_actions_truncated"):
                    logger.debug("Spell candidate budget: kept %s/%s actions; dropped %s spell candidates",
                                 len(state.get("valid_actions", [])), state.get("actions_generated"), state.get("spell_actions_dropped"))
            except VT2ProtocolError as error:
                self._protocol_errors += 1
                self._episode_truncated = True
                self._last_protocol_error = str(error)
                self._close_client()
                raise
        return state

    def _get_enemy_side(self) -> str:
        return "defender" if self.agent_side == "attacker" else "attacker"

    def _calculate_reward(
        self,
        state: Optional[Dict[str, Any]],
        next_state: Optional[Dict[str, Any]],
    ) -> Tuple[float, Dict[str, float]]:
        """
        VT2 six-component reward system.

        total = hp_efficiency + kill_value + position_value
              + threat_management + action_quality + terminal
        """
        breakdown: Dict[str, float] = {
            "hp_efficiency": 0.0,
            "kill_value": 0.0,
            "position_value": 0.0,
            "threat_management": 0.0,
            "action_quality": 0.0,
            "terminal": 0.0,
            "total": 0.0,
            # backward compat (kept for old TensorBoard dashboards)
            "hp_diff": 0.0,
            "kill_bonus": 0.0,
            "time_penalty": 0.0,
        }

        if state is None or next_state is None:
            return 0.0, breakdown

        hp_eff = self._hp_efficiency(state, next_state)
        kill_val = self._kill_value(state, next_state)
        pos_val = self._position_value(state, next_state)
        threat_val = self._threat_management(state, next_state)
        action_val = self._action_quality(state, next_state)
        terminal = self._terminal_reward(next_state)

        total = hp_eff + kill_val + pos_val + threat_val + action_val + terminal

        breakdown["hp_efficiency"] = hp_eff
        breakdown["kill_value"] = kill_val
        breakdown["position_value"] = pos_val
        breakdown["threat_management"] = threat_val
        breakdown["action_quality"] = action_val
        breakdown["terminal"] = terminal
        breakdown["total"] = total
        breakdown["hp_diff"] = hp_eff
        breakdown["kill_bonus"] = kill_val
        breakdown["time_penalty"] = action_val

        return float(total), breakdown

    # ------------------------------------------------------------------
    # VT2 reward components
    # ------------------------------------------------------------------

    def _hp_efficiency(self, state: Dict, next_state: Dict) -> float:
        """Component 1: HP efficiency with multipliers (no-retaliation, target value)."""
        enemy_side = self._get_enemy_side()
        enemy_hp_lost = _side_hp_total(state, enemy_side) - _side_hp_total(next_state, enemy_side)
        friendly_hp_lost = _side_hp_total(state, self.agent_side) - _side_hp_total(next_state, self.agent_side)

        if enemy_hp_lost <= 0 and friendly_hp_lost <= 0:
            return 0.0

        mult = 1.0
        if self._last_action_type == "ATTACK" and enemy_hp_lost > 0:
            if friendly_hp_lost == 0:
                mult *= self.reward_hp_no_retaliation_bonus
            elif enemy_hp_lost > friendly_hp_lost:
                mult *= 1.0
            else:
                mult *= self.reward_hp_bad_trade_penalty

            target = _get_unit_by_uid(next_state, self._last_target_uid)
            if target:
                if target.get("is_archer") or target.get("is_flying"):
                    mult *= self.reward_hp_high_value_target_bonus
                hp_total = target.get("hp_total", 0)
                hp_per_unit = target.get("hp_per_unit", 1)
                count = target.get("count", 1)
                if count > 0 and hp_per_unit > 0:
                    max_hp = hp_per_unit * count
                    if hp_total < max_hp * 0.3:
                        mult *= self.reward_hp_low_value_target_penalty

        return self.reward_hp_weight * (enemy_hp_lost * mult - friendly_hp_lost)

    def _kill_value(self, state: Dict, next_state: Dict) -> float:
        """Component 2: Kill value based on monster strength and multipliers."""
        enemy_side = self._get_enemy_side()
        enemy_before = {u.get("uid"): u for u in state.get("units", []) if u.get("side") == enemy_side}
        enemy_after = {u.get("uid"): u for u in next_state.get("units", []) if u.get("side") == enemy_side}

        kills_total = 0.0
        for uid, unit_after in enemy_after.items():
            unit_before = enemy_before.get(uid)
            if not unit_before:
                continue
            was_alive = unit_before.get("count", 0) > 0 and unit_before.get("hp_total", 0) > 0
            is_dead = unit_after.get("count", 0) == 0 or unit_after.get("hp_total", 0) <= 0
            if not (was_alive and is_dead):
                continue

            strength = MONSTER_STRENGTH_MAP.get(unit_before.get("monster_id"), 20)
            value = strength * self.reward_kill_per_strength

            if unit_before.get("is_archer"):
                value *= self.reward_kill_archer_multiplier
            for key in ("is_double_attack", "ignores_retaliation", "is_undead", "is_dragon"):
                if unit_before.get(key):
                    value *= self.reward_kill_special_multiplier
                    break

            hp_before = unit_before.get("hp_total", 1)
            hp_per_unit = unit_before.get("hp_per_unit", 10)
            count = unit_before.get("count", 1)
            max_hp = hp_per_unit * count if hp_per_unit > 0 and count > 0 else hp_before
            if hp_before >= max_hp * 0.95:
                value *= self.reward_kill_full_hp_multiplier
            elif hp_before < max_hp * 0.5:
                value *= self.reward_kill_low_hp_multiplier

            kills_total += value

        return kills_total

    def _position_value(self, state: Dict, next_state: Dict) -> float:
        """Component 3: Position improvement (only on pure MOVE without damage taken)."""
        if self._last_action_type != "MOVE":
            return 0.0

        friendly_hp_before = _side_hp_total(state, self.agent_side)
        friendly_hp_after = _side_hp_total(next_state, self.agent_side)
        if friendly_hp_before != friendly_hp_after:
            return 0.0

        prev_in_range = _count_enemies_can_attack_from_here(state)
        new_in_range = _count_enemies_can_attack_from_here(next_state)
        offensive = new_in_range - prev_in_range

        prev_threatened = _count_units_under_threat(state, self.agent_side)
        new_threatened = _count_units_under_threat(next_state, self.agent_side)
        defensive = prev_threatened - new_threatened

        return (offensive + defensive) * self.reward_position_improvement_weight

    def _threat_management(self, state: Dict, next_state: Dict) -> float:
        """Component 4: Threat attention + threat elimination."""
        threat_attention = 0.0
        threat_elimination = 0.0
        enemy_side = self._get_enemy_side()

        if self._last_action_type == "ATTACK" and self._last_target_uid is not None:
            enemies = state.get("distance_matrix", {}).get("enemies", [])
            if enemies:
                ranked = sorted(enemies, key=lambda e: -e.get("predicted_damage_max", 0))
                highest_uid = ranked[0].get("uid")
                if self._last_target_uid == highest_uid:
                    threat_attention = self.reward_threat_attention_bonus
                else:
                    threat_attention = -self.reward_threat_ignore_penalty

        enemy_before = {u.get("uid"): u for u in state.get("units", []) if u.get("side") == enemy_side}
        enemy_after = {u.get("uid"): u for u in next_state.get("units", []) if u.get("side") == enemy_side}
        enemies_dm = state.get("distance_matrix", {}).get("enemies", [])
        for uid, unit_after in enemy_after.items():
            unit_before = enemy_before.get(uid)
            if not unit_before:
                continue
            was_alive = unit_before.get("count", 0) > 0 and unit_before.get("hp_total", 0) > 0
            is_dead = unit_after.get("count", 0) == 0 or unit_after.get("hp_total", 0) <= 0
            if was_alive and is_dead:
                entry = next((e for e in enemies_dm if e.get("uid") == uid), None)
                killed_threat = entry.get("predicted_damage_max", 0) if entry else 0
                threat_elimination += killed_threat * self.reward_threat_elimination_weight

        return threat_attention + threat_elimination

    def _action_quality(self, state: Dict, next_state: Dict) -> float:
        """Component 5: Action quality (replaces fixed time penalty)."""
        enemy_side = self._get_enemy_side()
        enemy_hp_before = _side_hp_total(state, enemy_side)
        enemy_hp_after = _side_hp_total(next_state, enemy_side)
        caused_damage = enemy_hp_after < enemy_hp_before

        if self._last_action_type == "ATTACK" and caused_damage:
            return self.reward_effective_attack_bonus

        if self._last_action_type == "MOVE":
            prev_dist = _nearest_enemy_distance(state)
            curr_dist = _nearest_enemy_distance(next_state)
            if curr_dist is not None and prev_dist is not None and curr_dist < prev_dist:
                return 0.0
            return -self.reward_pointless_move_penalty

        if self._last_action_type == "SKIP":
            enemies = state.get("distance_matrix", {}).get("enemies", [])
            can_attack_any = any(e.get("can_attack_from_here") for e in enemies)
            if can_attack_any:
                return -self.reward_pointless_skip_penalty
            return -self.reward_time_penalty

        if self._steps_since_last_damage >= self.reward_stall_threshold_steps:
            return -self.reward_stall_penalty_per_step * self._steps_since_last_damage
        return -self.reward_time_penalty

    def _terminal_reward(self, next_state: Dict) -> float:
        """Component 6: Graded terminal reward (perfect/standard/pyrrhic)."""
        if not next_state.get("battle_over", False):
            return 0.0

        # New protocol supplies the authoritative winner. Keep the unit-count
        # logic below as a compatibility fallback for old state packets.
        winner_side = next_state.get("winner_side")
        if winner_side in ("attacker", "defender", "draw"):
            if winner_side == self.agent_side:
                return self.reward_win_bonus
            if winner_side != "draw":
                return -self.reward_lose_penalty
            return 0.0

        enemy_side = self._get_enemy_side()
        friendly_alive = _count_alive_units(next_state, self.agent_side)
        enemy_alive = _count_alive_units(next_state, enemy_side)

        if enemy_alive == 0 and friendly_alive > 0:
            total_friendly = _count_total_units(next_state, self.agent_side)
            if friendly_alive == total_friendly:
                return self.reward_win_bonus * self.reward_terminal_quality_perfect
            elif friendly_alive <= 2:
                return self.reward_win_bonus * self.reward_terminal_quality_pyrrhic
            return self.reward_win_bonus

        elif friendly_alive == 0 and enemy_alive > 0:
            total_enemy = _count_total_units(next_state, enemy_side)
            if enemy_alive == total_enemy:
                return -self.reward_lose_penalty * self.reward_terminal_quality_perfect
            elif enemy_alive <= 2:
                enemy_hp = _side_hp_total(next_state, enemy_side)
                enemy_max_hp = sum(u.get("hp_per_unit", 10) * max(u.get("count", 0), u.get("dead", 0))
                                   for u in next_state.get("units", []) if u.get("side") == enemy_side)
                if enemy_max_hp > 0 and enemy_hp < 0.3 * enemy_max_hp:
                    return -self.reward_lose_penalty * self.reward_terminal_quality_pyrrhic
            return -self.reward_lose_penalty

        return 0.0

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def get_valid_actions(self) -> List[Dict[str, Any]]:
        """Return the valid_actions list from the current state."""
        if self._current_state is None:
            return []
        return self._current_state.get("valid_actions", [])

    def get_current_unit_name(self) -> str:
        """Return the monster_name of the current acting unit, or 'Unknown'."""
        if self._current_state is None:
            return "Unknown"
        uid = self._current_state.get("current_unit_uid")
        for unit in self._current_state.get("units", []):
            if unit.get("uid") == uid:
                return unit.get("monster_name", "Unknown")
        return "Unknown"

    def render(self):
        """No-op — fheroes2 renders its own battle graphics."""
        pass

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def _close_client(self):
        """Close the client socket if open."""
        if self._client_sock is not None:
            try:
                self._client_sock.close()
            except OSError:
                pass
            self._client_sock = None

    def close(self):
        """Close all sockets."""
        self._close_client()
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except OSError:
                pass
            self._server_sock = None
        logger.info("RL Env closed")
        super().close() if GYM_AVAILABLE else None


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")

    print("=== fheroes2_env self-test ===")
    print("This will start the TCP server and wait for a C++ connection.")
    print("Start fheroes2 with:  FHEROES2_RL_PORT=8080  fheroes2.exe")
    print()

    env = Fheroes2Env(port=8080)
    try:
        obs, info = env.reset()
        print(f"Connected! Initial state — turn {obs.get('turn_number', 0)}")
        print(f"Valid actions: {len(env.get_valid_actions())}")
        print(f"Current unit: {env.get_current_unit_name()}")
    except KeyboardInterrupt:
        print("\nInterrupted")
    finally:
        env.close()
