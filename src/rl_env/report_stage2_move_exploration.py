"""Independently verify saved PPO batches and paired exploration outcomes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from candidate_policy import migrate_move_exploration_policy
from train_curriculum import BattleBatchMaskablePPO, sha256, write_json
from run_stage2_move_exploration import SOURCE


def paired(candidate, reference):
    key = lambda r: (r['agent_side'], r['group'], r['seed'])
    ref = {key(r): r for r in reference}
    assert len(ref) == len(reference) and set(ref) == {key(r) for r in candidate}
    clusters = {}
    for row in candidate:
        original = ref[key(row)]
        assert (row['layout_sha256'], row['initial_obs_sha256']) == (original['layout_sha256'], original['initial_obs_sha256'])
        clusters.setdefault(row['seed'], []).append(int(row['win']) - int(original['win']))
    changes = np.array([sum(v) for v in clusters.values()])
    counts = np.array([len(v) for v in clusters.values()])
    rng = np.random.default_rng(777)
    indices = rng.integers(0, len(changes), size=(5000, len(changes)))
    estimates = changes[indices].sum(1) / counts[indices].sum(1)
    return dict(battles=len(candidate), wins=sum(r['win'] for r in candidate),
        reference_wins=sum(r['win'] for r in reference), delta=float(changes.sum() / counts.sum()),
        cluster_bootstrap_95=np.quantile(estimates, [.025, .975]).tolist())


def verify_batch(model, path, rows):
    with np.load(path) as data:
        rewards = data['rewards'].reshape(-1)
        starts = data['episode_starts'].reshape(-1)
        values = data['values'].reshape(-1)
        obs = data['observations'][:, 0]
        masks = data['action_masks'][:, 0].astype(bool)
        actions = data['actions'].reshape(-1).astype(int)
        offsets = np.flatnonzero(starts)
        ends = np.r_[offsets[1:], len(rewards)]
        np.testing.assert_array_equal(ends - offsets, [r['length'] for r in rows])
        assert masks[np.arange(len(actions)), actions].all()
        for start, end, row in zip(offsets, ends, rows):
            assert row['termination_reason'] == 'army_defeated'
            np.testing.assert_allclose(rewards[start:end].sum(), row['reward'], atol=2e-5)
        advantage = np.zeros_like(rewards)
        carry = 0.
        for i in reversed(range(len(rewards))):
            alive = i + 1 < len(rewards) and not starts[i + 1]
            following = values[i + 1] if alive else 0.
            carry = rewards[i] + model.gamma * following - values[i] + model.gamma * model.gae_lambda * alive * carry
            advantage[i] = carry
        np.testing.assert_allclose(advantage, data['advantages'].reshape(-1), atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(advantage + values, data['returns'].reshape(-1), atol=2e-5, rtol=2e-5)
        for i in range(0, len(obs), 64):
            with torch.no_grad():
                value, logp, _ = model.policy.evaluate_actions(torch.as_tensor(obs[i:i+64]),
                    torch.as_tensor(actions[i:i+64]), action_masks=masks[i:i+64])
            np.testing.assert_allclose(value.numpy().reshape(-1), values[i:i+64], atol=3e-5, rtol=2e-5)
            np.testing.assert_allclose(logp.numpy(), data['log_probs'].reshape(-1)[i:i+64], atol=3e-5, rtol=2e-5)
    return dict(battles=len(rows), actions=len(rewards), verified=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['status'] == 'complete' and manifest['inputs_unchanged']
    assert all(sha256(Path(p)) == h for p, h in manifest['input_sha256'].items())
    torch.set_num_threads(1)
    report = dict(status='verified', training=[], comparisons={}, execution={}, adopted=False,
                  validation_scope='held out from current training; partly used by other historical branches; development only')
    all_evals = list(manifest['source_evaluation'].values())
    for record in manifest['runs']:
        label = f"{record['arm']}_{record['seed']}"
        directory = root / label
        assert sha256(Path(record['checkpoint'])) == record['checkpoint_sha256']
        rows = [json.loads(line) for line in (directory / 'training_episodes.jsonl').read_text(encoding='utf-8').splitlines()]
        assert len(rows) == 256
        for index in range(2):
            prior = SOURCE if index == 0 else directory / 'update0.zip'
            model = BattleBatchMaskablePPO.load(prior, device='cpu')
            if record['arm'] == 'spread' and index == 0:
                migrate_move_exploration_policy(model)
            result = verify_batch(model, directory / f'batch{index}.npz', rows[index*128:(index+1)*128])
            report['training'].append(dict(arm=label, update=index, **result))
        compared = {}
        for decoding in ('deterministic', 'stochastic'):
            for bank in ('advanced', 'target', 'basic'):
                selected = [r for key, value in record['evaluation'].items()
                            if key.startswith(bank + '_') and key.endswith('_' + decoding) for r in value['episodes']]
                reference = [r for key, value in manifest['source_evaluation'].items()
                             if key.startswith(bank + '_') and key.endswith('_' + decoding) for r in value['episodes']]
                compared[f'{bank}/{decoding}/vs_source'] = paired(selected, reference)
                if record['arm'] == 'spread':
                    control = next(r for r in manifest['runs'] if r['arm'] == 'control' and r['seed'] == record['seed'])
                    control_rows = [r for key, value in control['evaluation'].items()
                                    if key.startswith(bank + '_') and key.endswith('_' + decoding) for r in value['episodes']]
                    compared[f'{bank}/{decoding}/vs_control'] = paired(selected, control_rows)
        if record['arm'] == 'spread':
            basic_results = {key: value['summary'] for key, value in record['evaluation'].items() if key.startswith('basic_')}
            dummy = [value for summary in basic_results.values() for group, value in summary.items() if group.startswith('dummy/')]
            equal_retained = all(value['wins'] >= manifest['source_evaluation'][key]['summary'][group]['wins']
                for key, summary in basic_results.items() for group, value in summary.items() if group.startswith('equal/'))
            compared['pilot_gate'] = dict(
                target_improved_both_decodings=all(compared[f'target/{d}/vs_{r}']['delta'] > 0
                    for d in ('deterministic', 'stochastic') for r in ('source', 'control')),
                advanced_not_lower=all(compared[f'advanced/{d}/vs_source']['delta'] >= 0
                    for d in ('deterministic', 'stochastic')),
                dummy_retained=all(v['win_rate'] >= .98 and v['mean_steps'] <= 25 for v in dummy),
                equal_retained=equal_retained)
        report['comparisons'][label] = compared
        all_evals.extend(record['evaluation'].values())
    episodes = [r for evaluation in all_evals for r in evaluation['episodes']]
    assert len(episodes) == manifest['evaluation_budget']
    assert sum(r['battles'] for r in report['training']) == manifest['training_budget']
    report['execution'] = dict(evaluation_battles=len(episodes),
        normal_terminals=sum(r['termination_reason'] == 'army_defeated' for r in episodes),
        **{key: sum(e[key] for e in all_evals) for key in ('protocol_errors', 'fallbacks', 'invalid_actions', 'truncated', 'timeouts')})
    report['pilot_passed'] = all(all(value['pilot_gate'].values())
        for label, value in report['comparisons'].items() if label.startswith('spread_'))
    report['next_action'] = 'independent_confirmation_required' if report['pilot_passed'] else 'stop_branch_no_extra_budget'
    write_json(root / 'verification.json', report)
    lines = ['# MOVE 落点探索对照结果', '',
        f"完成 {manifest['training_budget']} 场训练、{len(episodes)} 场固定开发评估；完整采样mask、动作、旧logp/value、按局GAE/returns及输入哈希验证通过。", '',
        '|候选|混编守方确定性胜局/128|混编守方采样胜局/128|advanced确定性胜局/320|advanced采样胜局/320|',
        '|---|---:|---:|---:|---:|']
    source = manifest['source_evaluation']
    wins = lambda result, bank, decoding: sum(r['win'] for key, v in result.items()
        if key.startswith(bank + '_') and key.endswith('_' + decoding) for r in v['episodes'])
    entries = [('source', source)] + [(f"{r['arm']}_{r['seed']}", r['evaluation']) for r in manifest['runs']]
    for label, result in entries:
        lines.append(f"|{label}|{wins(result, 'target', 'deterministic')}|{wins(result, 'target', 'stochastic')}|{wins(result, 'advanced', 'deterministic')}|{wins(result, 'advanced', 'stochastic')}|")
    lines += ['', '|候选|木桩农民确定性平均行动|木桩农民采样平均行动|', '|---|---:|---:|']
    for label, result in entries:
        lines.append(f"|{label}|{result['basic_defender_deterministic']['summary']['dummy/peasant']['mean_steps']:.2f}|{result['basic_defender_stochastic']['summary']['dummy/peasant']['mean_steps']:.2f}|")
    lines += ['', '完整配对差值及按布局重采样95%区间见 verification.json；基础木桩与等量兵种保持见 manifest.json。',
              '验证库与本次训练分离，但部分曾用于其他历史分支；见种子范围核查.md，不能作封存泛化验收。',
              '本实验不自动发布模型或晋级；训练概率覆盖改善与实战胜率改善必须分开判断。',
              '先导门槛通过，须独立确认。' if report['pilot_passed'] else '未满足先导门槛：停止此分支，不追加相同预算，不发布。']
    (root / '结果.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
