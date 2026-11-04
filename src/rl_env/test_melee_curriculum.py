"""Small regression checks for routes, learned candidate order and rewards."""
from copy import deepcopy
import numpy as np
import torch
import gymnasium as gym

from candidate_policy import CandidateActorCriticPolicy, route_distances, hex_distance
from melee_env import MeleeTrainingEnv
from vt2_observation import ACTION_OFFSET, ACTION_FEATURES, MAX_ACTIONS, encode_observation, action_masks
from train_curriculum import scenarios, training_scenarios, passed
from test_vt2_encode import fixture


def main():
    torch.set_num_threads(1)
    board = np.zeros((1, 8, 99))
    board[0, 2, 0] = 1
    board[0, 1, 10] = 1
    distances = route_distances(board, np.array([10]))[0]
    assert all(distances[i] == hex_distance(0, i) for i in range(99))
    board[0, 0, 1:10] = 1
    assert route_distances(board, np.array([10]))[0, 10] > distances[10]

    state = fixture()
    state["battle_over"] = False
    obs, mask = encode_observation(state), action_masks(state)
    policy = CandidateActorCriticPolicy(gym.spaces.Box(-1, 1, shape=(9768,), dtype=np.float32),
                                       gym.spaces.Discrete(256), lambda _: 5e-4)
    permutation = np.arange(MAX_ACTIONS)
    permutation[:mask.sum()] = permutation[:mask.sum()][::-1]
    permuted = obs.copy()
    permuted[ACTION_OFFSET:] = obs[ACTION_OFFSET:].reshape(MAX_ACTIONS, ACTION_FEATURES)[permutation].reshape(-1)
    with torch.no_grad():
        a = policy.get_distribution(torch.as_tensor(obs[None]), action_masks=mask).distribution.probs
        b = policy.get_distribution(torch.as_tensor(permuted[None]), action_masks=mask[permutation]).distribution.probs
    assert torch.allclose(a[:, permutation], b, atol=1e-7)
    assert (a[0, mask] > 0).all() and (a[0, ~mask] == 0).all()
    # Scorer receives gradients, so inference is a learned policy.
    _, logprob, _ = policy.evaluate_actions(torch.as_tensor(obs[None]), torch.tensor([1]), action_masks=mask)
    (-logprob.mean()).backward()
    assert policy.mlp_extractor.scorer[-1].weight.grad.abs().sum() > 0

    reward_env = MeleeTrainingEnv.__new__(MeleeTrainingEnv)
    reward_env.agent_side = "attacker"
    reward_env._last_action_type = "MOVE"
    reward_env._last_move_cell = next(a["target_cell"] for a in state["valid_actions"] if a["type"] == "MOVE")
    reward_env._steps_since_last_damage = 0
    reward_env.initial_hp = {side: sum(u["hp_total"] for u in state["units"] if u["side"] == side)
                             for side in ("attacker", "defender")}
    after_enemy_move = deepcopy(state)
    next(u for u in after_enemy_move["units"] if u["side"] == "defender")["head_cell"] += 1
    assert reward_env._calculate_reward(state, state) == reward_env._calculate_reward(state, after_enemy_move), "Opponent movement was credited to our MOVE"

    env = MeleeTrainingEnv.__new__(MeleeTrainingEnv)
    env.agent_side = "defender"
    env._last_action_type = "ATTACK"
    env._steps_since_last_damage = 0
    state = dict(current_unit_uid=2, battle_over=False, valid_actions=[dict(type="ATTACK")],
                 units=[dict(uid=1, side="attacker", hp_total=100), dict(uid=2, side="defender", hp_total=100)])
    after = deepcopy(state)
    after["units"][0]["hp_total"] = 80
    after["units"][1]["hp_total"] = 90
    env.initial_hp = dict(attacker=100, defender=100)
    reward, breakdown = env._calculate_reward(state, after)
    bigger, bigger_after = deepcopy(state), deepcopy(after)
    for packet in (bigger, bigger_after):
        for unit in packet["units"]:
            unit["hp_total"] *= 25
    env.initial_hp = dict(attacker=2500, defender=2500)
    assert np.isclose(reward, env._calculate_reward(bigger, bigger_after)[0])
    env._last_action_type = "MOVE"
    assert env._calculate_reward(bigger, bigger_after)[1]["action_quality"] < breakdown["action_quality"]
    env._steps_since_last_damage = 50
    assert env._calculate_reward(bigger, bigger_after)[1]["action_quality"] <= -0.54
    bigger_after.update(battle_over=True, winner_side="attacker")
    assert env._calculate_reward(bigger, bigger_after)[1]["terminal"] == -10

    train = {r["seed"] for r in training_scenarios(2, 0)}
    validation = {r["seed"] for r in scenarios(1000, 256, "equal")}
    test = {r["seed"] for r in scenarios(20000, 400, "equal")}
    assert not (train & validation or train & test or validation & test)
    # High win rates must not hide a deterministic stall regression, and a
    # failed final test must not qualify for model promotion.
    good = dict(win_rate=1.0, attack_use=1.0, mean_steps=10.0, stalls=0)
    scores = {f"{stage}/{monster}": good.copy() for stage in ("dummy", "advantage", "equal")
              for monster in ("peasant", "swordsman")}
    assert passed(2, scores, scores)
    scores["equal/swordsman"]["win_rate"] = 0.55
    assert not passed(2, scores, scores)
    scores["equal/swordsman"]["win_rate"] = 1.0
    scores["dummy/peasant"]["stalls"] = 1
    assert not passed(2, scores, scores)
    print("PASS: visible routes, candidate permutation/gradients/legal mask, normalized rewards and MOVE stall penalty")


if __name__ == "__main__":
    main()
