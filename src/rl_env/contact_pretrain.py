"""Model-based actor warm-up from real training states, followed by engine PPO.

The restricted exchange calculation supplies numerical values, never Rule AI
choices. Contact-value policies also use its ATTACK/SKIP value difference as
an input with a learned scalar weight. The full engine legal mask is retained.
"""
from pathlib import Path
import random

import numpy as np
import torch

from contact_duel import swordsman_action_values
from train_curriculum import engine, write_json, sha256, scenarios, BattleBatchMaskablePPO, TrainingLog
from vt2_observation import ACTION_OFFSET, MAX_ACTIONS, ACTION_FEATURES, encode_observation, action_masks


def collect_dummy_retention(source, directory, control, seed_start, battles, counts):
    """Freeze the foundation's distribution on real training-only dummy states."""
    states = torch.get_rng_state(), np.random.get_state(), random.getstate()
    try:
        teacher = BattleBatchMaskablePPO.load(source, device="cpu")
    finally:
        torch.set_rng_state(states[0])
        np.random.set_state(states[1])
        random.setstate(states[2])
    source_hash = sha256(source)
    bank = scenarios(seed_start, battles, "dummy", 1942, counts)
    scene_file = directory / "dummy_retention_scenarios.json"
    write_json(scene_file, bank)
    observations, masks = [], []
    with engine(scene_file, "defender", control, diagnostics=True) as base:
        for scene in bank:
            state, info = base.reset()
            assert not info["skipped_terminal_connections"]
            for step in range(2000):
                control.poll("collect dummy policy retention")
                obs, mask = encode_observation(state), action_masks(state)
                observations.append(obs)
                masks.append(mask)
                index = int(teacher.predict(obs, action_masks=mask, deterministic=True)[0])
                state, _, done, truncated, info = base.step(state["valid_actions"][index])
                assert not truncated and not info["protocol_error"] and info["last_action_feedback"]["status"] == "executed"
                if done:
                    break
            else:
                raise RuntimeError("Dummy retention collection timed out")
            # A frozen foundation may lose a legitimate dummy battle. This
            # pool preserves its action distribution, so a win is not a
            # collection invariant; only protocol, timeout, and termination
            # integrity matter here.
            if state["termination_reason"] not in ("army_defeated", "dummy_turn_guard"):
                raise RuntimeError(f"Unexpected dummy retention termination: {state['termination_reason']} ({scene})")
    obs = torch.as_tensor(np.stack(observations), device=teacher.device)
    masks = np.stack(masks)
    probabilities = []
    with torch.no_grad():
        for start in range(0, len(obs), 128):
            probabilities.append(teacher.policy.get_distribution(obs[start:start + 128],
                                 action_masks=masks[start:start + 128]).distribution.probs)
    assert sha256(source) == source_hash
    report = dict(method="Frozen foundation distribution on dummy battles; no Rule AI labels",
                  source_model_sha256=source_hash, scenario_sha256=sha256(scene_file),
                  scenario_file=str(scene_file), report_file=str(directory / "dummy_retention.json"),
                  battles=len(bank), states=len(obs), counts=list(counts),
                  seed_range=[seed_start, seed_start + battles - 1], updates=[])
    write_json(directory / "dummy_retention.json", report)
    print(f"Dummy retention collected {len(obs)} real states from {len(bank)} battles", flush=True)
    return obs, masks, torch.cat(probabilities), report


def retain_dummy_policy(model, data, control, rng, updates):
    if updates < 1:
        raise ValueError("Dummy retention requires at least one update")
    obs, masks, reference, _ = data
    obs, reference = obs.to(model.device), reference.to(model.device)

    def mean_kl():
        total = 0.
        with torch.no_grad():
            for start in range(0, len(obs), 128):
                probs = model.policy.get_distribution(obs[start:start + 128],
                    action_masks=masks[start:start + 128]).distribution.probs
                retained = reference[start:start + 128]
                total += float((retained * (retained.clamp(min=1e-12).log()
                    - probs.clamp(min=1e-12).log())).sum().detach())
        return total / len(obs)

    before_kl = mean_kl()
    model.policy.set_training_mode(True)
    losses = []
    for _ in range(updates):
        control.poll("retain dummy policy after PPO update")
        selected = rng.choice(len(obs), 64)
        probs = model.policy.get_distribution(obs[selected], action_masks=masks[selected]).distribution.probs
        retained = reference[selected]
        kl = (retained * (retained.clamp(min=1e-12).log() - probs.clamp(min=1e-12).log())).sum(1).mean()
        model.policy.optimizer.zero_grad(set_to_none=True)
        kl.backward()
        torch.nn.utils.clip_grad_norm_(model.policy.parameters(), .5)
        model.policy.optimizer.step()
        losses.append(float(kl.detach()))
    model.policy.set_training_mode(False)
    return dict(ppo_update=model.battle_batch_update, steps=updates,
                before_kl=before_kl, after_kl=mean_kl(),
                first_kl=losses[0], last_kl=losses[-1], mean_kl=float(np.mean(losses)))


def bounded_contact_steps(rollouts_seen, used_steps, per_update, budget, interval):
    """Return the contact replay steps due for this round-relative rollout."""
    if per_update < 1 or interval < 1 or rollouts_seen < 1 or rollouts_seen % interval:
        return 0
    if budget == 0:
        return per_update
    return max(0, min(per_update, budget - used_steps))


class DummyRetentionLog(TrainingLog):
    """Apply retention before the next rollout so PPO log probabilities match."""

    def __init__(self, path, stage, control, data, updates, seed, contact_data=None, contact_updates=0,
                 contact_budget=0, contact_interval=1):
        super().__init__(path, stage, control)
        self.retention_data, self.retention_updates = data, updates
        self.retention_rng = np.random.default_rng(seed)
        self.contact_data, self.contact_updates = contact_data, contact_updates
        self.contact_budget, self.contact_interval = contact_budget, contact_interval
        self.contact_rng = np.random.default_rng(seed + 100000)
        self.last_retained_update = None
        self.rollouts_seen = 0
        self.contact_steps_used = 0
        self.contact_triggers = 0
        if self.contact_data is not None:
            self.contact_data["report"].update(
                retention_budget=contact_budget, retention_interval=contact_interval,
                retention_steps_used=0, retention_triggers=0)

    def _on_training_start(self):
        self.last_retained_update = self.model.battle_batch_update

    def _retain_after_update(self):
        if self.model.battle_batch_update == self.last_retained_update:
            return
        self.rollouts_seen += 1
        if self.retention_updates:
            record = retain_dummy_policy(self.model, self.retention_data, self.control,
                                         self.retention_rng, self.retention_updates)
            self.retention_data[3]["updates"].append(record)
            write_json(Path(self.retention_data[3]["report_file"]), self.retention_data[3])
            self.logger.record("train/dummy_retention_kl", record["last_kl"])
            print(f"Dummy retention PPO update={record['ppo_update']} "
                  f"KL={record['before_kl']:.5f}->{record['after_kl']:.5f}", flush=True)
        contact_steps = bounded_contact_steps(self.rollouts_seen, self.contact_steps_used,
                                               self.contact_updates, self.contact_budget,
                                               self.contact_interval)
        if contact_steps:
            record = retain_contact_policy(self.model, self.contact_data, self.control,
                                           self.contact_rng, contact_steps)
            report = self.contact_data["report"]
            self.contact_triggers += 1
            self.contact_steps_used += record["steps"]
            record.update(retention_budget=self.contact_budget, retention_interval=self.contact_interval,
                          retention_steps_used=self.contact_steps_used,
                          retention_triggers=self.contact_triggers, rollouts_seen=self.rollouts_seen)
            report["updates"].append(record)
            report.update(retention_steps_used=self.contact_steps_used,
                          retention_triggers=self.contact_triggers)
            write_json(Path(report["report_file"]), report)
            self.logger.record("train/contact_retention_loss", record["last_contact_loss"])
            print(f"Contact retention PPO update={record['ppo_update']} "
                  f"loss={record['first_contact_loss']:.5f}->{record['last_contact_loss']:.5f} "
                  f"choices={record['after_choices']}", flush=True)
        self.last_retained_update = self.model.battle_batch_update

    def _on_rollout_start(self):
        self._retain_after_update()

    def _on_training_end(self):
        self._retain_after_update()
        if self.contact_data is not None:
            report = self.contact_data["report"]
            report.update(retention_budget=self.contact_budget, retention_interval=self.contact_interval,
                          retention_steps_used=self.contact_steps_used,
                          retention_triggers=self.contact_triggers)
            write_json(Path(report["report_file"]), report)


def sample_contact_batch(rng, contacts, better_skip, better_attack, balanced=False):
    if balanced:
        if not len(better_skip) or not len(better_attack):
            raise ValueError("Balanced contact warm-up requires both action-value groups")
        return np.concatenate([rng.choice(better_skip, 32), rng.choice(better_attack, 32)])
    return rng.choice(contacts, 64)


def contact_value_groups(contacts, skip_values, attack_values, strict=False):
    better_skip = contacts[skip_values[contacts] > attack_values[contacts] + 1e-6]
    better_attack = contacts[attack_values[contacts] > skip_values[contacts] + 1e-6] if strict else contacts[
        attack_values[contacts] >= skip_values[contacts] - 1e-6]
    tied = contacts[np.abs(skip_values[contacts] - attack_values[contacts]) <= 1e-6]
    return better_skip, better_attack, tied


def contact_soft_value_loss(logits, skip_mask, attack_mask, skip_values, attack_values, *, candidate_mode=False):
    """Fit soft restricted values to family mass or best individual logits.

    Log-sum-exp keeps corrective gradients useful at small probabilities.
    MOVE has no restricted value and receives no gradient from this loss.
    """
    if not (skip_mask.any(1) & attack_mask.any(1)).all():
        raise ValueError("Contact value loss requires both legal exchange choices")
    # candidate_mode compares the best individual actions, matching categorical
    # argmax when attack probability is split among several legal placements.
    masked = [logits.masked_fill(~members, -torch.inf) for members in (skip_mask, attack_mask)]
    family_logits = torch.stack([scores.max(1).values if candidate_mode else scores.logsumexp(1)
                                 for scores in masked], dim=1)
    target = torch.softmax(torch.stack((skip_values, attack_values), dim=1).detach() / .1, dim=1)
    return -(target * torch.log_softmax(family_logits, dim=1)).sum(1).mean()


def contact_training_loss(model, data, rng):
    contact_batch = sample_contact_batch(rng, data["contacts"], data["better_skip"],
                                        data["better_attack"], data["balanced"])
    selected = np.concatenate([contact_batch, rng.choice(data["retention"], 64)])
    distribution = model.policy.get_distribution(data["obs"][selected], action_masks=data["masks"][selected]).distribution
    probs = distribution.probs
    eligible = data["exchange_mask"][selected[:64]]
    conditional = probs[:64] * eligible
    conditional = conditional / conditional.sum(1, keepdim=True).clamp(min=1e-12)
    values = data["values"][selected[:64]]
    regret = values.masked_fill(~eligible, -1).max(1).values - (conditional * values).sum(1)
    retained = data["reference"][selected[64:]]
    kl = (retained * (retained.clamp(min=1e-12).log() - probs[64:].clamp(min=1e-12).log())).sum(1).mean()
    contact_loss = regret.mean() if data["loss_version"] == "expected_regret" else contact_soft_value_loss(
        distribution.logits[:64], data["skip_mask"][selected[:64]], data["attack_mask"][selected[:64]],
        data["skip_values"][selected[:64]], data["attack_values"][selected[:64]],
        candidate_mode=data["loss_version"] == "candidate_value")
    return contact_loss + .05 * kl, contact_loss, kl, regret.mean()


def contact_choices(model, data):
    """Measure actual argmax decisions on the frozen strict training groups."""
    choices = {}
    with torch.no_grad():
        for name, group in (("skip", data["better_skip"]), ("attack", data["better_attack"])):
            correct = 0
            for start in range(0, len(group), 128):
                selected = group[start:start + 128]
                logits = model.policy.get_distribution(data["obs"][selected],
                    action_masks=data["masks"][selected]).distribution.logits
                correct += int(data[name + "_mask"][selected].gather(1, logits.argmax(1)[:, None]).sum())
            choices[name] = dict(states=len(group), correct=correct)
    return choices


def retain_contact_policy(model, data, control, rng, updates):
    if updates < 1:
        raise ValueError("Contact retention requires at least one update")
    before = contact_choices(model, data)
    model.policy.set_training_mode(True)
    losses, kls = [], []
    for _ in range(updates):
        control.poll("retain contact values after PPO update")
        loss, contact_loss, kl, _ = contact_training_loss(model, data, rng)
        model.policy.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.policy.parameters(), .5)
        model.policy.optimizer.step()
        losses.append(float(contact_loss.detach()))
        kls.append(float(kl.detach()))
    model.policy.set_training_mode(False)
    return dict(ppo_update=model.battle_batch_update, steps=updates, before_choices=before,
                after_choices=contact_choices(model, data), first_contact_loss=losses[0],
                last_contact_loss=losses[-1], mean_contact_loss=float(np.mean(losses)),
                mean_retention_kl=float(np.mean(kls)))


def pretrain_contact(model, source, directory, control, seed, updates=600, counts=(4,), balanced_contact=False, strict_contact=False,
                     loss_version="expected_regret", return_data=False, pretrain_side="both",
                     checkpoint_name="contact_pretrained.zip"):
    if strict_contact and not balanced_contact:
        raise ValueError("Strict contact warm-up requires balanced stationary sampling")
    if loss_version not in ("expected_regret", "soft_value", "candidate_value"):
        raise ValueError("Unknown contact loss version")
    if pretrain_side not in ("both", "attacker", "defender"):
        raise ValueError("Contact pretraining side must be both, attacker, or defender")
    states = torch.get_rng_state(), np.random.get_state(), random.getstate()
    try:
        teacher = BattleBatchMaskablePPO.load(source, device="cpu")
    finally:
        torch.set_rng_state(states[0])
        np.random.set_state(states[1])
        random.setstate(states[2])
    residual = getattr(model.policy.mlp_extractor, "contact_gain", None)
    observations, masks, action_values, contact_flags = [], [], [], []
    selected_sides = ("attacker", "defender") if pretrain_side == "both" else (pretrain_side,)
    for side in selected_sides:
        bank = scenarios(72000, 800 if len(counts) > 1 else 400, "equal", 1940, counts)
        bank += scenarios(73500, 50, "dummy", 1941) if side == "defender" else []
        file = directory / f"pretraining_{side}.json"
        write_json(file, bank)
        with engine(file, side, control, diagnostics=True) as base:
            for episode, scene in enumerate(bank):
                state, info = base.reset()
                assert not info["skipped_terminal_connections"]
                for step in range(2000):
                    control.poll("contact pretraining collection")
                    obs, mask = encode_observation(state), action_masks(state)
                    hp = base._exchange_hp(state, allow_approach=residual is None and not balanced_contact) if not scene["dummy"] else None
                    values = np.zeros(MAX_ACTIONS, dtype=np.float32)
                    if hp is not None:
                        attack, skip = swordsman_action_values()[:, hp[0], hp[1]]
                        for index, action in enumerate(state["valid_actions"]):
                            values[index] = attack if action["type"] == "ATTACK" else skip if action["type"] == "SKIP" else 0.
                    observations.append(obs)
                    masks.append(mask)
                    action_values.append(values)
                    contact_flags.append(hp is not None)
                    index = int(teacher.predict(obs, action_masks=mask, deterministic=True)[0])
                    state, _, done, truncated, info = base.step(state["valid_actions"][index])
                    assert not truncated and not info["protocol_error"] and info["last_action_feedback"]["status"] == "executed"
                    if done:
                        break
                else:
                    raise RuntimeError("Warm-up collection timed out")
                if (episode + 1) % 100 == 0:
                    print(f"Contact pretraining {side}: {episode + 1}/{len(bank)} battles", flush=True)
    obs = torch.as_tensor(np.stack(observations), device=model.device)
    masks = np.stack(masks)
    values = torch.as_tensor(np.stack(action_values), device=model.device)
    contacts = np.flatnonzero(contact_flags)
    retention = np.flatnonzero(~np.asarray(contact_flags))
    if not len(contacts) or not len(retention):
        raise ValueError("Contact pretraining requires contact and retention states")
    types = obs[:, ACTION_OFFSET:].reshape(-1, MAX_ACTIONS, ACTION_FEATURES)
    skip_mask = (types[:, :, 0] > 0) & (types[:, :, 1] > 0)
    attack_mask = (types[:, :, 0] > 0) & (types[:, :, 3] > 0)
    exchange_mask = skip_mask | attack_mask
    negative = values.new_full((len(values),), -1.)
    skip_values = torch.where(skip_mask, values, negative[:, None]).max(1).values
    attack_values = torch.where(attack_mask, values, negative[:, None]).max(1).values
    better_skip, better_attack, tied = contact_value_groups(
        contacts, skip_values.cpu().numpy(), attack_values.cpu().numpy(), strict_contact)
    if strict_contact:
        # Equal numerical values supply no regret gradient. Retain the
        # foundation on these states instead of diluting the ATTACK group.
        retention = np.concatenate([retention, tied])
    balanced = balanced_contact or residual is not None and len(better_skip) > 0 and len(better_attack) > 0
    # Check the requested curriculum before updating any weights.
    if balanced and (not len(better_skip) or not len(better_attack)):
        raise ValueError("Balanced contact warm-up requires both action-value groups")
    probabilities = []
    with torch.no_grad():
        for start in range(0, len(obs), 128):
            probabilities.append(teacher.policy.get_distribution(obs[start:start + 128], action_masks=masks[start:start + 128]).distribution.probs)
    reference = torch.cat(probabilities)
    data = dict(obs=obs, masks=masks, values=values, contacts=contacts, retention=retention,
                better_skip=better_skip, better_attack=better_attack, balanced=balanced,
                exchange_mask=exchange_mask, skip_mask=skip_mask, attack_mask=attack_mask,
                skip_values=skip_values, attack_values=attack_values, reference=reference, loss_version=loss_version)
    rng = np.random.default_rng(seed)
    model.policy.set_training_mode(True)
    if min(group["lr"] for group in model.policy.optimizer.param_groups) <= 0:
        raise ValueError("Mechanical pretraining requires a positive optimizer learning rate")
    before = [parameter.detach().clone() for parameter in model.policy.parameters()]
    opposite_side = {"attacker": "defender", "defender": "attacker"}.get(pretrain_side)
    untouched_before = ({name: parameter.detach().clone() for name, parameter in model.policy.named_parameters()
                         if opposite_side in name}
                        if opposite_side is not None else {})
    if pretrain_side != "both" and not untouched_before:
        raise ValueError("Side-specific contact pretraining requires independent attacker/defender parameters")
    alignment = getattr(model.policy.mlp_extractor, "contact_alignment", None)
    contact_parameters = [residual, alignment] if alignment is not None else [residual]
    optimizer = torch.optim.Adam(contact_parameters, lr=.05 if alignment is not None else 1.) if residual is not None else model.policy.optimizer
    losses = []
    for update in range(updates):
        control.poll("contact mechanical-value pretraining")
        loss, contact_loss, kl, regret = contact_training_loss(model, data, rng)
        model.policy.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.policy.parameters(), .5)
        optimizer.step()
        losses.append(float(loss.detach()))
        if (update + 1) % 100 == 0:
            print(f"Contact pretraining updates={update + 1}/{updates} regret={float(regret.detach()):.5f} retention_kl={float(kl.detach()):.5f} contact_loss={float(contact_loss.detach()):.5f}", flush=True)
    model.policy.set_training_mode(False)
    assert any(not torch.equal(previous, current) for previous, current in zip(before, model.policy.parameters())), "Pretraining did not update weights"
    if untouched_before:
        current_parameters = dict(model.policy.named_parameters())
        assert all(torch.equal(value, current_parameters[name]) for name, value in untouched_before.items()), \
            f"Contact pretraining changed the {opposite_side} parameters"
    if residual is not None:
        assert all(torch.equal(previous, current) for previous, current in zip(before, model.policy.parameters())
                   if all(current is not parameter for parameter in contact_parameters)), "Contact calibration changed inherited weights"
    checkpoint = directory / checkpoint_name
    model.save(checkpoint)
    report = dict(method="Expected restricted mechanical reward plus non-contact policy retention; no Rule AI action labels",
                  source_model_sha256=sha256(source), checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
                  real_training_states=len(obs), contact_states=len(contacts), retention_states=len(retention), updates=updates,
                  seed=seed, scene_seeds=[72000, 72799 if len(counts) > 1 else 72399, 73500, 73549], counts=list(counts), last_loss=float(np.mean(losses[-100:])),
                  initial_loss=float(np.mean(losses[:100])), optimizer_lr=model.policy.optimizer.param_groups[0]["lr"], weights_updated=True,
                  contact_sampling="balanced action-value groups" if balanced else "natural state frequency",
                  stationary_contact_only=balanced_contact or residual is not None,
                  skip_advantage_states=len(better_skip), attack_or_tie_states=len(better_attack),
                  strict_contact=strict_contact, tied_contact_states=len(tied),
                  tied_states_retained=strict_contact,
                  limitation="Approximate exchange assumptions; qualification depends on subsequent real-engine evaluation",
                  pretraining_side=pretrain_side, opposite_side_parameters_unchanged=bool(untouched_before))
    if residual is not None:
        report.update(method="Balanced expected mechanical contact reward; fit only one new scalar and preserve all inherited weights",
                      skip_advantage_states=len(better_skip), attack_or_tie_states=len(better_attack),
                      contact_gain=float(residual.detach()), optimizer_lr=1., inherited_weights_unchanged=True)
    if strict_contact:
        report.pop("attack_or_tie_states", None)
        report.update(method="Balanced strict mechanical action values plus foundation KL on tied and non-contact states; no Rule AI labels",
                      attack_advantage_states=len(better_attack),
                      contact_sampling="32 strict SKIP-value and 32 strict ATTACK-value states")
    report.update(loss_version=loss_version)
    if loss_version in ("soft_value", "candidate_value"):
        report.update(method="Balanced soft mechanical action-value targets plus foundation retention; no Rule AI labels",
                      value_temperature=.1, restricted_families=["SKIP", "ATTACK"],
                      logit_comparison="best individual candidate" if loss_version == "candidate_value" else "family logsumexp",
                      placement_count_bias=False if loss_version == "soft_value" else None)
    if loss_version == "candidate_value":
        report.update(method="Soft mechanical value targets on best individual SKIP/ATTACK candidates plus foundation retention; no Rule AI labels")
    if alignment is not None:
        report.update(method="Fit only two isolated strict-contact ranking weights from mechanical values; preserve inherited weights; no Rule AI labels",
                      contact_alignment=float(alignment.detach()), optimizer_lr=.05,
                      tied_and_noncontact_scores_unchanged=True)
    write_json(directory / "contact_pretraining.json", report)
    if return_data:
        pool = directory / "contact_training_pool.npz"
        np.savez_compressed(pool, observations=obs.cpu().numpy(), masks=masks, values=values.cpu().numpy(),
                            contact_indices=contacts, retention_indices=retention, better_skip=better_skip,
                            better_attack=better_attack, reference=reference.cpu().numpy())
        data["report"] = dict(method="Frozen training-only contact values replayed between PPO rollouts; no Rule AI labels",
                              source_model_sha256=sha256(source), pool_file=str(pool), pool_sha256=sha256(pool),
                              scenario_sha256={p.name: sha256(p) for p in directory.glob("pretraining_*.json")},
                              scene_seeds=report["scene_seeds"], counts=list(counts), loss_version=loss_version,
                              strict_contact=strict_contact, training_choices=contact_choices(model, data),
                              report_file=str(directory / "contact_retention.json"), updates=[])
        write_json(Path(data["report"]["report_file"]), data["report"])
        return report, data
    return report
