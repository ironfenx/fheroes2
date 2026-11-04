"""Verify rare-label fitting and independent fresh-bank combat."""
import gzip
import json
from collections import Counter
from pathlib import Path
import numpy as np
import torch

from train_contact_weighted import ROOT,SOURCE
from train_supervised import tensors,accuracy,logits
from train_curriculum import BattleBatchMaskablePPO,sha256,write_json
from report_supervised import paired
from vt2_observation import encode_observation,action_masks


def read(path): return json.loads(path.read_text(encoding='utf-8'))


def main():
    torch.set_num_threads(1); manifest=read(ROOT/'manifest.json')
    assert manifest['status']=='complete' and manifest['inputs_unchanged']
    assert all(sha256(Path(p))==h for p,h in manifest['inputs_sha256'].items())
    evidence={}; summary={}; total=0
    for label in ('321','322','official_v002'):
        evidence[label]={}; summary[label]={}
        for policy in ('deterministic','sampled'):
            evidence[label][policy]=[]; summary[label][policy]={}
            for side in ('attacker','defender'):
                path=ROOT/f'eval_{label}/{policy}_{side}.json'; record=read(path)
                rows=[json.loads(s) for s in path.with_name(f'{policy}_{side}_episodes.jsonl').read_text(encoding='utf-8').splitlines()]
                assert rows==record['episodes'] and len(rows)==(128 if side=='attacker' else 192)
                assert all(record[k]==0 for k in ('protocol_errors','invalid_actions','fallbacks','truncated'))
                evidence[label][policy]+=rows; summary[label][policy][side]=record['summary']; total+=len(rows)
    assert total==1920
    models={}
    for seed in ('321','322'):
        model=BattleBatchMaskablePPO.load(ROOT/f'seed{seed}/supervised_final.zip',device='cpu')
        initial=BattleBatchMaskablePPO.load(ROOT/f'seed{seed}/random_initial.zip',device='cpu')
        matched=BattleBatchMaskablePPO.load(SOURCE/f'seed{seed}/random_initial.zip',device='cpu')
        assert all(torch.equal(p,dict(matched.policy.named_parameters())[n]) for n,p in initial.policy.named_parameters())
        assert model.num_timesteps==model._n_updates==0 and not model.policy.optimizer.state
        changed=[n for n,p in model.policy.named_parameters() if not torch.equal(p,dict(initial.policy.named_parameters())[n])]
        assert changed and all('critic' not in n and not n.startswith('value_net') for n in changed)
        diagnostic={}
        for name in ('train','validation','test'):
            data=dict(np.load(SOURCE/f'{name}.npz'))
            mask=(data['label']==0)&(data['rows'][:,:,1:7].argmax(2)==2).any(1)
            diagnostic[name]=dict(all=accuracy(model.policy,tensors(data)),critical_count=int(mask.sum()),
                critical=accuracy(model.policy,tensors({k:v[mask] for k,v in data.items()})))
        with gzip.open(SOURCE/'test_states.jsonl.gz','rt',encoding='utf-8') as stream:
            data=tensors(dict(np.load(SOURCE/'test.npz')))
            for i,line in enumerate(stream):
                if i%257: continue
                state=json.loads(line)['state']
                with torch.no_grad():
                    p=model.policy.get_distribution(torch.from_numpy(encode_observation(state)[None]),action_masks=action_masks(state)[None]).distribution.probs[0]
                    q=logits(model.policy,data,torch.tensor([i])).softmax(1)[0]
                assert torch.allclose(p[:len(q)],q,atol=1e-6)
        comparisons={}
        for policy in ('deterministic','sampled'):
            comparisons[policy]={}
            for group in ('equal/peasant','equal/swordsman','dummy/peasant','dummy/swordsman'):
                choose=lambda label:[r for r in evidence[label][policy] if r['group']==group]
                comparisons[policy][group]=paired(choose(seed),choose('official_v002'))
        models[seed]=dict(diagnostic=diagnostic,vs_official=comparisons)
    reasons=dict(Counter(r['termination_reason'] for policies in evidence.values() for rows in policies.values() for r in rows))
    normal=all(r['termination_reason']=='army_defeated' for policies in evidence.values() for rows in policies.values() for r in rows)
    report=dict(status='complete',models=models,summary=summary,evaluated=total,all_normal=normal,
        published=False,stage_promoted=False,critic_trained=False,ppo_updates=0,termination_reasons=reasons)
    write_json(ROOT/'report.json',report)
    lines=['# 关键接触等待标签加权验证','',
        '保持随机起点、原观测、网络、40epoch及数据不变，只将可攻击时的教师SKIP标签损失权重提高至12。推理无DP或强制mask。原test已参与方案判断，仅作诊断；真实胜率使用98000000新库、守方+100000。', '',
        '| 模型 | 解码 | 等量农民左/右 | 等量剑士左/右 | 木桩农民胜率/步 | 木桩剑士胜率/步 |','|---|---|---|---|---|---|']
    for label,policies in summary.items():
        for policy,s in policies.items():
            a,d=s['attacker'],s['defender']; p=d['dummy/peasant']; w=d['dummy/swordsman']
            lines.append(f"| {label} | {policy} | {a['equal/peasant']['win_rate']:.2%}/{d['equal/peasant']['win_rate']:.2%} | {a['equal/swordsman']['win_rate']:.2%}/{d['equal/swordsman']['win_rate']:.2%} | {p['win_rate']:.2%}/{p['mean_steps']:.2f} | {w['win_rate']:.2%}/{w['mean_steps']:.2f} |")
    for seed,r in models.items():
        lines+=['',f'seed{seed}：']
        for name,d in r['diagnostic'].items(): lines.append(f"- {name}关键等待{d['critical_count']}条，准确率{d['critical']['exact']:.2%}，总体{d['all']['exact']:.2%}。")
        for policy,groups in r['vs_official'].items():
            v=groups['equal/swordsman']
            lines.append(f"- {policy}剑士相对v002：{v['delta']*100:+.2f}pp，布局配对95%[{v['lower95']*100:+.2f},{v['upper95']*100:+.2f}]pp。")
    lines+=['',f'1920局评估全部正常全灭终局：{normal}；终局原因计数：{reasons}。协议/非法/兜底/截断为0；输入hash及模型保存重载等价检查通过。', '',
        '标签拟合不是胜率，原受限教师也并非最优。不挑种子/中间模型、不覆盖正式模型。该轮只有标签权重验证，不含PPO，critic仍随机；旧阶段完整优势/木桩/双侧门槛保持。']
    (ROOT/'结果.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__': main()
