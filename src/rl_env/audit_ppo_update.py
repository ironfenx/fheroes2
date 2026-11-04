"""Replay one saved on-policy batch through standard PPO on a disposable copy."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
from stable_baselines3.common.logger import configure

from train_curriculum import BattleBatchMaskablePPO, sha256, write_json
from vt2_observation import ACTION_OFFSET


def probabilities(model, obs, masks):
    result = []
    with torch.no_grad():
        for start in range(0, len(obs), 64):
            tensor = torch.as_tensor(obs[start:start + 64])
            result.append(model.policy.get_distribution(tensor, action_masks=masks[start:start + 64]).distribution.probs.numpy())
    return np.concatenate(result)


def loss_gradient_support(model, obs, masks, actions, advantages, returns):
    """Check loss connections before updating; no optimizer or random sampling."""
    named = list(model.policy.named_parameters())
    values, log_prob, entropy = model.policy.evaluate_actions(
        torch.as_tensor(obs), torch.as_tensor(actions), action_masks=masks)
    adv = torch.as_tensor(advantages)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    ratio = (log_prob - log_prob.detach()).exp()
    actor_loss = -(adv * ratio).mean() - model.ent_coef * entropy.mean()
    value_loss = model.vf_coef * (values.flatten() - torch.as_tensor(returns)).square().mean()
    actor_grads = torch.autograd.grad(actor_loss, [p for _, p in named], retain_graph=True, allow_unused=True)
    value_grads = torch.autograd.grad(value_loss, [p for _, p in named], allow_unused=True)
    result = {}
    for label, grads in (('policy_entropy', actor_grads), ('weighted_value', value_grads)):
        result[label] = {group: float(torch.sqrt(sum(
            (g.square().sum() for (name, _), g in zip(named, grads)
             if g is not None and name.startswith(prefix)), torch.tensor(0.))))
            for group, prefix in (('actor', ('mlp_extractor.scorer', 'mlp_extractor.context_net')),
                                  ('critic', ('mlp_extractor.critic', 'value_net')))}
    result['shared_nonzero_gradient_parameters'] = sum(
        int(a is not None and b is not None and bool(a.count_nonzero()) and bool(b.count_nonzero()))
        for a, b in zip(actor_grads, value_grads))
    assert result['weighted_value']['actor'] == 0 and result['policy_entropy']['critic'] == 0, result
    assert result['shared_nonzero_gradient_parameters'] == 0, result
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--batches', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--reset-actor-adam', action='store_true',
                        help='Diagnostic only: clear actor/context Adam history, preserve all weights')
    parser.add_argument('--no-global-clip', action='store_true',
                        help='Diagnostic only: measure gradients without global norm scaling')
    parser.add_argument('--max-grad-norm', type=float, default=.5)
    parser.add_argument('--vf-coef', type=float, default=.5)
    parser.add_argument('--sample-feedback', action='store_true',
                        help='Measure sampled-action probability changes during unchanged PPO steps')
    args = parser.parse_args()
    if not np.isfinite(args.max_grad_norm) or args.max_grad_norm <= 0:
        parser.error('max-grad-norm must be finite and positive')
    if not np.isfinite(args.vf_coef) or args.vf_coef < 0:
        parser.error('vf-coef must be finite and nonnegative')
    args.run_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    checkpoint_hash = sha256(args.checkpoint)
    manifest = json.loads((args.batches / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['status'] == 'complete' and manifest['sha256'] == checkpoint_hash
    results = []
    for seed in manifest['seeds']:
        directory = args.batches / f'seed{seed}'
        batch_hash = sha256(directory / 'batch.npz')
        model = BattleBatchMaskablePPO.load(args.checkpoint, device='cpu', seed=seed,
                                          learning_rate=1e-4, ent_coef=.005, max_grad_norm=args.max_grad_norm,
                                          vf_coef=args.vf_coef)
        model.set_logger(configure(None, []))
        # The project's train() dumps/clears metrics after each update.
        # Keep them in this in-memory diagnostic logger for the JSON report.
        model.logger.dump = lambda *a, **kw: None
        actor_parameters = [p for name, p in model.policy.named_parameters()
                            if name.startswith(('mlp_extractor.scorer', 'mlp_extractor.context_net'))]
        assert actor_parameters, 'Diagnostic scoped to the base candidate network'
        if args.reset_actor_adam:
            for parameter in actor_parameters:
                model.policy.optimizer.state.pop(parameter, None)
        with np.load(directory / 'batch.npz') as archive:
            data = {k: archive[k].copy() for k in archive.files}
        steps, envs = data['observations'].shape[:2]
        obs = data['observations'].reshape(-1, data['observations'].shape[-1])
        masks = data['masks'].reshape(-1, data['masks'].shape[-1])
        before = probabilities(model, obs, masks)
        actions = data['actions'].reshape(-1).astype(int)
        loss_support = loss_gradient_support(model, obs, masks, actions,
            data['advantages'].reshape(-1), data['returns'].reshape(-1))
        buffer = MaskableRolloutBuffer(steps, model.observation_space, model.action_space,
                                      device='cpu', n_envs=envs, gamma=model.gamma, gae_lambda=model.gae_lambda)
        for name in ('observations', 'actions', 'rewards', 'values', 'returns', 'advantages'):
            setattr(buffer, name, data[name])
        buffer.episode_starts = data['starts']
        buffer.action_masks = data['masks']
        buffer.log_probs = np.log(before[np.arange(len(obs)), actions]).reshape(steps, envs)
        assert np.isfinite(buffer.log_probs).all()
        buffer.full, buffer.pos = True, steps
        model.rollout_buffer = buffer
        model._current_progress_remaining = 1.
        optimizer_steps = []
        clipping_steps = []
        minibatch_feedback = []
        current_minibatch = {}
        original_step = model.policy.optimizer.step
        original_clip = torch.nn.utils.clip_grad_norm_
        original_get = buffer.get

        def measured_get(*a, **kw):
            for sample in original_get(*a, **kw):
                current_minibatch['data'] = sample
                yield sample

        def measured_clip(parameters, max_norm, *a, **kw):
            parameters = list(parameters)
            total = torch.sqrt(sum((p.grad.square().sum() for p in parameters if p.grad is not None), torch.tensor(0.)))
            actor = torch.sqrt(sum((p.grad.square().sum() for p in actor_parameters if p.grad is not None), torch.tensor(0.)))
            critic_squared = sum((p.grad.square().sum() for name, p in model.policy.named_parameters()
                                  if p.grad is not None and name.startswith(('mlp_extractor.critic', 'value_net'))), torch.tensor(0.))
            clipping_steps.append(dict(raw_global_norm=float(total), raw_actor_context_norm=float(actor),
                raw_critic_norm=float(critic_squared.sqrt()), critic_squared_share=float(critic_squared / total.square().clamp_min(1e-30)),
                global_scale=1. if args.no_global_clip else min(1., float(max_norm / (total + 1e-6)))))
            if args.no_global_clip:
                return total
            return original_clip(parameters, max_norm, *a, **kw)

        def measured_step(*a, **kw):
            grads = {name: float(torch.sqrt(sum((p.grad.square().sum() for key, p in model.policy.named_parameters()
                          if p.grad is not None and key.startswith(prefix)), torch.tensor(0.))))
                     for name, prefix in (('actor', 'mlp_extractor.scorer'), ('context', 'mlp_extractor.context_net'),
                                           ('critic', 'mlp_extractor.critic'), ('value_head', 'value_net'))}
            previous = [p.detach().clone() for p in actor_parameters]
            if args.sample_feedback:
                sample = current_minibatch['data']
                chosen = sample.actions.long().flatten()
                with torch.no_grad():
                    logp_before = model.policy.evaluate_actions(sample.observations, chosen,
                        action_masks=sample.action_masks)[1]
            value = original_step(*a, **kw)
            grads['actor_context_parameter_delta'] = float(torch.sqrt(sum(
                ((p.detach() - old).square().sum() for p, old in zip(actor_parameters, previous)), torch.tensor(0.))))
            optimizer_steps.append(grads)
            if args.sample_feedback:
                with torch.no_grad():
                    logp_after = model.policy.evaluate_actions(sample.observations, chosen,
                        action_masks=sample.action_masks)[1]
                raw_adv = sample.advantages
                adv = ((raw_adv - raw_adv.mean()) / (raw_adv.std() + 1e-8)
                       if model.normalize_advantage else raw_adv)
                features = sample.observations[:, ACTION_OFFSET:].reshape(-1, 256, 16)
                contact = (features[:, :, 3] > 0).any(1)
                delta = logp_after - logp_before
                ratio = (logp_before - sample.old_log_prob).exp()
                clip = model.clip_range(model._current_progress_remaining)
                blocked = ((adv > 0) & (ratio > 1 + clip)) | ((adv < 0) & (ratio < 1 - clip))
                feedback = {}
                for label, selected in (('contact', contact), ('approach', ~contact)):
                    if selected.any():
                        feedback[label] = dict(samples=int(selected.sum()),
                            raw_positive=float((raw_adv[selected] > 0).float().mean()),
                            normalized_positive=float((adv[selected] > 0).float().mean()),
                            normalization_sign_flip=float(((raw_adv[selected] > 0) != (adv[selected] > 0)).float().mean()),
                            surrogate_blocked=float(blocked[selected].float().mean()),
                            mean_logp_delta=float(delta[selected].mean()),
                            mean_adv_times_logp_delta=float((adv[selected] * delta[selected]).mean()),
                            probability_direction_agreement=float((adv[selected] * delta[selected] > 0).float().mean()))
                minibatch_feedback.append(feedback)
            return value

        model.policy.optimizer.step = measured_step
        torch.nn.utils.clip_grad_norm_ = measured_clip
        if args.sample_feedback:
            buffer.get = measured_get
        try:
            model.train()
        finally:
            model.policy.optimizer.step = original_step
            torch.nn.utils.clip_grad_norm_ = original_clip
            buffer.get = original_get
        after = probabilities(model, obs, masks)
        assert optimizer_steps and np.isfinite(after).all() and not after[~masks.astype(bool)].any()
        features = obs[:, ACTION_OFFSET:].reshape(-1, 256, 16)
        contact = (features[:, :, 3] > 0).any(1)
        groups = {}
        for name, selected in (('approach', ~contact), ('contact', contact)):
            p, q = before[selected], after[selected]
            kl = (p * (np.log(p.clip(1e-30)) - np.log(q.clip(1e-30)))).sum(1)
            groups[name] = dict(samples=int(selected.sum()), mean_kl=float(kl.mean()),
                mean_l1=float(np.abs(p - q).sum(1).mean()),
                argmax_changed=int((p.argmax(1) != q.argmax(1)).sum()))
            for label, col in (('SKIP', 1), ('MOVE', 2), ('ATTACK', 3)):
                family = features[selected, :, col] > 0
                groups[name][label] = dict(before=float((p * family).sum(1).mean()),
                                           after=float((q * family).sum(1).mean()))
        logs = {k: float(v) for k, v in model.logger.name_to_value.items()}
        result = dict(seed=seed, samples=len(obs), optimizer_steps=len(optimizer_steps),
                      n_epochs=model.n_epochs, batch_size=model.batch_size, groups=groups,
                      clipped_gradient_norms=optimizer_steps, clipping_steps=clipping_steps,
                      reset_actor_adam=args.reset_actor_adam, no_global_clip=args.no_global_clip,
                      max_grad_norm=model.max_grad_norm,
                      vf_coef=model.vf_coef, initial_loss_gradient_support=loss_support,
                      train_metrics=logs, batch_sha256=batch_hash)
        if args.sample_feedback:
            result['minibatch_feedback'] = minibatch_feedback
            assert len(minibatch_feedback) == len(optimizer_steps)
            selected_before = before[np.arange(len(obs)), actions]
            selected_after = after[np.arange(len(obs)), actions]
            write_json(args.run_dir / f'seed{seed}_sample_feedback.json', dict(
                order='time-major, then environment; one row per original transition',
                rows=[dict(index=i, action_index=int(actions[i]), contact=bool(contact[i]),
                           advantage=float(data['advantages'].reshape(-1)[i]),
                           selected_probability_before=float(selected_before[i]),
                           selected_probability_after=float(selected_after[i]),
                           selected_logp_delta=float(np.log(max(selected_after[i], 1e-30)) - np.log(max(selected_before[i], 1e-30))))
                      for i in range(len(obs))]))
        assert sha256(directory / 'batch.npz') == batch_hash
        write_json(args.run_dir / f'seed{seed}.json', result)
        results.append(result)
        print(json.dumps({k: result[k] for k in ('seed', 'samples', 'optimizer_steps', 'groups', 'train_metrics')}, indent=2), flush=True)
    assert sha256(args.checkpoint) == checkpoint_hash
    write_json(args.run_dir / 'manifest.json', dict(status='complete', checkpoint_sha256=checkpoint_hash,
        model_files_updated=False, diagnostic_in_memory_optimizer_updates=True, seeds=manifest['seeds'],
        reset_actor_adam=args.reset_actor_adam, no_global_clip=args.no_global_clip,
        max_grad_norm=args.max_grad_norm,
        vf_coef=args.vf_coef,
        sample_feedback=args.sample_feedback,
        limitation='One archived on-policy batch per seed, optimizer inherited; no engine evaluation or evidence of win-rate improvement. Recomputed old log probabilities from unchanged source policy.'))


if __name__ == '__main__':
    main()
