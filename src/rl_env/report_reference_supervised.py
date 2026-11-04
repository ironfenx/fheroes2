"""Verify saved labels/models and compare actual combat against the old baseline."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from train_reference_supervised import ROOT, teacher_action
from train_supervised import tensors, accuracy, logits, fresh
from train_curriculum import BattleBatchMaskablePPO, sha256, write_json
from report_supervised import paired
from vt2_observation import encode_observation, action_masks

SEEDS=('311','312')

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    torch.set_num_threads(1)
    manifest=read(ROOT/'manifest.json')
    assert manifest['status']=='complete' and manifest['inputs_unchanged']
    assert all(sha256(Path(p))==h for p,h in manifest['inputs_sha256'].items())
    select_action=teacher_action
    if manifest.get('teacher')=='contact':
        from contact_reference_teacher import contact_teacher_action
        select_action=contact_teacher_action
    sets={}; metadata={}; effective_labels={}; conflicting=0
    network=fresh(310).policy.mlp_extractor
    for name in ('train','validation','test'):
        data=dict(np.load(ROOT/f'{name}.npz')); meta=read(ROOT/f'{name}_episodes.json')
        metadata[name]=meta; sets[name]={r['seed'] for r in meta}; types=Counter(); total=0
        for i in range(len(data['label'])):
            n=int(data['count'][i]); label=int(data['label'][i])
            assert 0<=label<n and not data['rows'][i,n:].any()
            key=hashlib.sha256(data['context'][i].tobytes()+data['rows'][i,:n].tobytes()).hexdigest()
            if key in effective_labels and effective_labels[key]!=label: conflicting+=1
            effective_labels[key]=label
        with gzip.open(ROOT/f'{name}_states.jsonl.gz','rt',encoding='utf-8') as stream:
            for i,line in enumerate(stream):
                row=json.loads(line); state=row['state']; m=meta[row['episode']]
                assert row['seed']==m['seed'] and row['side']==m['side']
                dummy=m['group'].startswith('dummy/')
                assert row['label']==select_action(state,dummy)==int(data['label'][i])
                assert row['teacher']==('heuristic' if dummy else manifest.get('teacher','wait_attack'))
                assert row['episode']==int(data['episode'][i])
                types[state['valid_actions'][row['label']]['type']]+=1; total+=1
                if i%257==0:
                    with torch.no_grad(): c,r=network.features(torch.from_numpy(encode_observation(state)[None]))
                    n=int(data['count'][i])
                    assert np.array_equal(c[0].numpy(),data['context'][i]) and np.array_equal(r[0,:n].numpy(),data['rows'][i,:n])
        assert total==len(data['label']) and dict(types)==manifest['datasets'][name]['actions']
    assert not (sets['train']&sets['validation'] or sets['train']&sets['test'] or sets['validation']&sets['test'])
    seen_layout={r['layout_sha256'] for n in ('train','validation') for r in metadata[n]}
    seen_initial={r['initial_obs_sha256'] for n in ('train','validation') for r in metadata[n]}
    subsets={k:{r['episode'] for r in metadata['test'] if r[field] not in seen}
        for k,field,seen in (('unseen_layout','layout_sha256',seen_layout),('unseen_initial','initial_obs_sha256',seen_initial))}
    evidence={}; summaries={}; evaluated=0; normal=True
    teacher=[]
    for side in ('attacker','defender'):
        for dummy in (False,True):
            path=ROOT/f'teacher_{side}_{dummy}.json'
            if path.exists(): teacher+=read(path)['episodes']
    teacher_keys={(r['seed'],r['agent_side']):r for r in teacher}
    assert len(teacher)==320 and len(teacher_keys)==320
    assert not ({r['seed'] for r in teacher}&set.union(*sets.values()))
    for label in (*SEEDS,'official_v002'):
        evidence[label]={}; summaries[label]={}
        for policy in ('deterministic','sampled'):
            evidence[label][policy]=[]; summaries[label][policy]={}
            for side in ('attacker','defender'):
                path=ROOT/f'eval_{label}/{policy}_{side}.json'; result=read(path)
                rows=[json.loads(s) for s in path.with_name(f'{policy}_{side}_episodes.jsonl').read_text(encoding='utf-8').splitlines()]
                assert rows==result['episodes'] and len(rows)==(128 if side=='attacker' else 192)
                assert all(result[k]==0 for k in ('protocol_errors','invalid_actions','fallbacks','truncated'))
                for row in rows:
                    base=teacher_keys[(row['seed'],side)]
                    assert row['initial_obs_sha256']==base['initial_obs_sha256'] and row['layout_sha256']==base['layout_sha256']
                evidence[label][policy]+=rows; summaries[label][policy][side]=result['summary']
                normal=normal and all(r['termination_reason']=='army_defeated' for r in rows)
                evaluated+=len(rows)
    assert evaluated==1920
    models={}; test=dict(np.load(ROOT/'test.npz'))
    for seed in SEEDS:
        path=ROOT/f'seed{seed}/supervised_final.zip'
        model=BattleBatchMaskablePPO.load(path,device='cpu')
        initial=BattleBatchMaskablePPO.load(ROOT/f'seed{seed}/random_initial.zip',device='cpu')
        original=fresh(int(seed))
        assert all(torch.equal(p,dict(original.policy.named_parameters())[n]) for n,p in initial.policy.named_parameters())
        assert model._n_updates==model.num_timesteps==0 and not model.policy.optimizer.state
        assert sha256(path)==manifest['models'][seed]['checkpoint_sha256']
        changed=[n for n,p in model.policy.named_parameters() if not torch.equal(p,dict(initial.policy.named_parameters())[n])]
        assert changed and all('critic' not in n and not n.startswith('value_net') for n in changed)
        actual=accuracy(model.policy,tensors(test)); assert actual==manifest['models'][seed]['test']
        critical=[]
        with gzip.open(ROOT/'test_states.jsonl.gz','rt',encoding='utf-8') as stream:
            for index,line in enumerate(stream):
                row=json.loads(line)
                if row['state']['valid_actions'][row['label']]['type']=='SKIP' and any(a['type']=='ATTACK' for a in row['state']['valid_actions']):
                    critical.append(index)
        contact_skip=dict(states=len(critical),metrics=accuracy(model.policy,tensors({k:v[critical] for k,v in test.items()})) if critical else None)
        subset_results={}
        for name,episodes in subsets.items():
            mask=np.isin(test['episode'],list(episodes))
            subset_results[name]=dict(episodes=len(episodes),states=int(mask.sum()),
                metrics=accuracy(model.policy,tensors({k:v[mask] for k,v in test.items()})) if mask.any() else None)
        with gzip.open(ROOT/'test_states.jsonl.gz','rt',encoding='utf-8') as stream:
            for index,line in enumerate(stream):
                if index%257: continue
                state=json.loads(line)['state']
                with torch.no_grad():
                    p=model.policy.get_distribution(torch.from_numpy(encode_observation(state)[None]),
                        action_masks=action_masks(state)[None]).distribution.probs[0]
                    q=logits(model.policy,tensors(test),torch.tensor([index])).softmax(1)[0]
                assert torch.allclose(p[:len(q)],q,atol=1e-6)
        comparisons={}; stage={}; retention={}
        for policy in ('deterministic','sampled'):
            comparisons[policy]={}
            for group in ('equal/peasant','equal/swordsman','dummy/peasant','dummy/swordsman'):
                select=lambda name:[r for r in evidence[name][policy] if r['group']==group]
                comparisons[policy][group]=paired(select(seed),select('official_v002'))
            rates=[summaries[seed][policy][side][f'equal/{unit}']['win_rate']
                for side in ('attacker','defender') for unit in ('peasant','swordsman')]
            stage[policy]=bool(np.mean(rates)>=.70 and min(rates)>=.60)
            retention[policy]=all(summaries[seed][policy]['defender'][f'dummy/{u}']['win_rate']>=.98
                and summaries[seed][policy]['defender'][f'dummy/{u}']['mean_steps']<=25
                and summaries[seed][policy]['defender'][f'dummy/{u}']['stalls']==0 for u in ('peasant','swordsman'))
        models[seed]=dict(test=actual,subsets=subset_results,vs_official=comparisons,
            equal_stage_gate=stage,dummy_retention=retention,contact_skip=contact_skip)
    report=dict(status='complete',models=models,summary=summaries,teacher_battles=320,evaluated_battles=evaluated,
        all_normal=normal,cross_dataset_conflicting_inputs=conflicting,published=False,stage_promoted=False,
        critic_trained=False,ppo_updates=0)
    write_json(ROOT/'report.json',report)
    lines=['# 更强参考教师的监督重建结果','',
        f"正常对手教师为{manifest.get('teacher','wait_attack')}，木桩使用主动推进参考教师；标签来自真实引擎，不是原生Rule命令。学员全随机训练，推理仅用观测与完整合法mask，无手写动作分支、无PPO。正式模型保持。",'',
        f'训练/验证/测试共1920局，教师参考320局，学员与旧正式模型实战{evaluated}局。跨数据集完全相同有效输入标签冲突：{conflicting}。种子隔离已验证，自然重复布局和初态不从主指标剔除。','',
        '| 模型 | 选择 | 等量农民左/右 | 等量剑士左/右 | 木桩农民胜率/步 | 木桩剑士胜率/步 |',
        '|---|---|---|---|---|---|']
    for label,policies in summaries.items():
        for policy,s in policies.items():
            a,d=s['attacker'],s['defender']; p=d['dummy/peasant']; w=d['dummy/swordsman']
            lines.append(f"| {label} | {policy} | {a['equal/peasant']['win_rate']:.2%}/{d['equal/peasant']['win_rate']:.2%} | {a['equal/swordsman']['win_rate']:.2%}/{d['equal/swordsman']['win_rate']:.2%} | {p['win_rate']:.2%}/{p['mean_steps']:.2f} | {w['win_rate']:.2%}/{w['mean_steps']:.2f} |")
    lines+=['','配对差值按布局聚类bootstrap95%区间：']
    for seed,r in models.items():
        lines+=['',f"seed{seed}独立测试动作准确率{r['test']['exact']:.2%}，各动作详见report.json。"]
        lines.append(f"接触SKIP标签{r['contact_skip']['states']}条，准确率：{r['contact_skip']['metrics']}。")
        for policy,groups in r['vs_official'].items():
            for group,value in groups.items():
                lines.append(f"- {policy} {group}：相对v002 {value['delta']*100:+.2f}个百分点，区间[{value['lower95']*100:+.2f}, {value['upper95']*100:+.2f}]。")
        lines.append(f"- 等量70%宏平均/每侧每兵种60%检查：{r['equal_stage_gate']}；木桩98%且≤25步：{r['dummy_retention']}。")
    lines+=['',f'全部学员/旧模型评估正常全灭终局：{normal}。协议、非法、兜底、截断异常为0（否则复核失败）。教师策略和学员强度需分开判断；advantage强侧交替，不是RL始终占优。',
        '', 'critic仍随机，无PPO更新；不直接接旧奖励训练。此轮不自动替换普通入口，不以单一小课程当广泛Rule胜利。完整标签、原始状态、随机起点和最终模型、中文TensorBoard及逐局失败均保留。复核：python report_reference_supervised.py。']
    (ROOT/'结果.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='complete',normal=normal,models=models),ensure_ascii=False))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--seeds',nargs=2,default=SEEDS)
    args=parser.parse_args()
    ROOT=args.root.resolve(); SEEDS=tuple(args.seeds)
    main()
