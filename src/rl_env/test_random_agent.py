"""
Random Agent Baseline Test for fheroes2 RL Environment
=======================================================

This script launches the fheroes2 RL environment and runs a **purely random**
agent — no neural network, no policy. At each step it randomly picks an action
from the state's valid_actions list and sends it to the C++ engine.

Use this to verify:
    1. The socket pipeline works end-to-end (Python <-> C++).
    2. The JSON protocol is correctly serialized/deserialized.
    3. The battle progresses to completion under random play.
    4. You can observe the battle visually in the fheroes2 window.

Prerequisites:
    - fheroes2.exe compiled with RL bridge support (battle_rl_bridge.cpp).
    - Python 3.8+ with gymnasium (or gym) installed.

Usage:
    1. Run this script:
           python test_random_agent.py
    2. In a separate terminal, launch fheroes2 with the RL port:
           FHEROES2_RL_PORT=8080  ./fheroes2.exe
    3. Start a battle in the game (e.g. attack an enemy hero).
    4. Watch the random agent play in real time.
"""

import argparse
import logging
import random
import sys
import time
from typing import Optional

from fheroes2_env import Fheroes2Env


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)-16s] %(levelname)-5s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("random_agent")


# ---------------------------------------------------------------------------
# Random agent main loop
# ---------------------------------------------------------------------------

def run_random_agent(
    port: int = 8080,
    seed: Optional[int] = None,
    max_steps: int = 10000,
    verbose: bool = True,
) -> dict:
    """
    Run a single battle episode with a random agent.

    Args:
        port:      TCP port matching FHEROES2_RL_PORT.
        seed:      Random seed for reproducibility (None = nondeterministic).
        max_steps: Safety limit to avoid infinite loops.
        verbose:   Print per-step details.

    Returns:
        Summary dict with episode statistics.
    """
    if seed is not None:
        random.seed(seed)
        logger.info("Random seed set to %d", seed)

    env = Fheroes2Env(port=port)

    episode_stats = {
        "total_steps": 0,
        "action_counts": {},
        "monster_turns": {},
        "port": port,
    }

    try:
        # ---- Reset: wait for C++ to connect and send initial state ----
        logger.info("=== Episode Start — waiting for fheroes2 on port %d ===", port)
        obs, info = env.reset()
        logger.info("fheroes2 connected! Turn %d, %d units on battlefield",
                    obs.get("turn_number", 0), len(obs.get("units", [])))

        # ---- Main loop ----
        step = 0
        terminated = False
        truncated = False

        while not terminated and not truncated and step < max_steps:
            step += 1

            # Extract valid actions from the current state
            valid_actions = env.get_valid_actions()

            if not valid_actions:
                logger.warning("Step %d: no valid actions returned — sending SKIP", step)
                action = {"type": "SKIP"}
            else:
                # Random agent: pick one uniformly at random
                action = random.choice(valid_actions)

            action_type = action.get("type", "UNKNOWN")
            monster_name = env.get_current_unit_name()
            turn_number = obs.get("turn_number", 0)

            # Track statistics
            episode_stats["action_counts"][action_type] = \
                episode_stats["action_counts"].get(action_type, 0) + 1
            episode_stats["monster_turns"][monster_name] = \
                episode_stats["monster_turns"].get(monster_name, 0) + 1

            # Print step details
            if verbose:
                # Format action details compactly
                if action_type == "ATTACK":
                    detail = f"target_uid={action.get('target_uid')}, move_cell={action.get('move_cell', -1)}"
                elif action_type == "MOVE":
                    detail = f"target_cell={action.get('target_cell')}"
                else:
                    detail = ""

                print(f"  [Step {step:>4d} | Turn {turn_number:>3d}] "
                      f"{monster_name:<20s} -> {action_type:<8s} {detail}")

            # Execute the action
            obs, reward, terminated, truncated, step_info = env.step(action)

            # Log any errors from the environment
            if step_info.get("error"):
                logger.error("Step %d error: %s", step, step_info["error"])

        # ---- Episode summary ----
        episode_stats["total_steps"] = step
        episode_stats["terminated"] = terminated
        episode_stats["truncated"] = truncated
        episode_stats["final_turn"] = obs.get("turn_number", 0)

        if terminated:
            logger.info("=== Battle ended after %d steps (turn %d) ===",
                        step, episode_stats["final_turn"])
        elif truncated:
            logger.warning("=== Episode truncated after %d steps (max_steps) ===", step)
        else:
            logger.warning("=== Episode ended unexpectedly after %d steps ===", step)

    except KeyboardInterrupt:
        logger.info("Interrupted by user after %d steps", episode_stats["total_steps"])
        episode_stats["interrupted"] = True

    except Exception as e:
        logger.exception("Episode failed: %s", e)
        episode_stats["error"] = str(e)

    finally:
        env.close()

    return episode_stats


def print_summary(stats: dict):
    """Print a human-readable episode summary."""
    print("\n" + "=" * 60)
    print("  EPISODE SUMMARY")
    print("=" * 60)
    print(f"  Total steps:      {stats.get('total_steps', 0)}")
    print(f"  Final turn:       {stats.get('final_turn', 'N/A')}")
    print(f"  Terminated:       {stats.get('terminated', False)}")
    print(f"  Interrupted:      {stats.get('interrupted', False)}")

    print("\n  Action distribution:")
    for action_type, count in sorted(stats.get("action_counts", {}).items()):
        pct = (count / max(stats["total_steps"], 1)) * 100
        print(f"    {action_type:<10s}: {count:>4d}  ({pct:5.1f}%)")

    print("\n  Units that acted:")
    for name, count in sorted(stats.get("monster_turns", {}).items(),
                              key=lambda x: -x[1]):
        print(f"    {name:<20s}: {count:>3d} turn(s)")

    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Random agent baseline test for fheroes2 RL environment",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python test_random_agent.py                      # default port 8080
    python test_random_agent.py --port 9090           # custom port
    python test_random_agent.py --seed 42             # reproducible run
    python test_random_agent.py --quiet               # less verbose output
        """,
    )
    parser.add_argument(
        "--port", type=int, default=8080,
        help="TCP port to listen on (must match FHEROES2_RL_PORT, default: 8080)",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Random seed for reproducibility (default: nondeterministic)",
    )
    parser.add_argument(
        "--max-steps", type=int, default=10000,
        help="Maximum steps before forcing truncation (default: 10000)",
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Suppress per-step output",
    )
    args = parser.parse_args()

    print()
    print("╔═══════════════════════════════════════════════════════════╗")
    print("║   fheroes2 RL — Random Agent Baseline Test               ║")
    print("╠═══════════════════════════════════════════════════════════╣")
    print(f"║  Port:      {args.port:<42d} ║")
    print(f"║  Seed:      {str(args.seed):<42s} ║")
    print(f"║  Max steps: {args.max_steps:<42d} ║")
    print("╠═══════════════════════════════════════════════════════════╣")
    print("║  Waiting for fheroes2 to connect...                      ║")
    print("║  Launch in another terminal:                             ║")
    print(f"║    FHEROES2_RL_PORT={args.port} fheroes2.exe            ║")
    print("╚═══════════════════════════════════════════════════════════╝")
    print()

    stats = run_random_agent(
        port=args.port,
        seed=args.seed,
        max_steps=args.max_steps,
        verbose=not args.quiet,
    )

    print_summary(stats)

    sys.exit(0 if stats.get("terminated") else 1)
