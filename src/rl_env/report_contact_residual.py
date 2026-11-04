"""Independent checks for the frozen-foundation contact experiment."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from train_contact_residual import ROOT,SOURCE,metrics
from contact_residual_policy import cached_logits
from contact_reference_teacher import contact_teacher_action
from train_supervised import tensors,logits
from train_curriculum import BattleBatchMaskablePPO,sha256,write_json
from report_supervised import paired
from vt2_observation import encode_observation,action_masks


def read(path): return json.loads(path.read_text(encoding='utf-8'))


def main():
    torch.set_num_threads(1)
    manifest=read(ROOT/'manifest.json')
    assert manifest['status']=='complete' and manifest['inputs_unchanged']
    assert all(sha256(Path(p))==h for p,h in manifest['inputs_sha256'].items())
    test=dict(np.load(ROOT/'test.npz')); td=tensors(test)
    metadata=read(ROOT/'test_episodes.json')
    old=[r for n in ('train','validation') for r in read(SOURCE/f'{n}_episodes.json')]
    seen_seeds={r['seed'] for r in old}; seen_layouts={r['layout_sha256'] for r in old}; seen_initial={r['initial_obs_sha256'] for r in old}
    assert not seen_seeds&{r['seed'] for r in metadata}
    new_layout={r['episode'] for r in metadata if r['layout_sha256'] not in seen_layouts}
    new_initial={r['episode'] for r in metadata if r['initial_obs_sha256'] not in seen_initial}
    samples=[]; total_states=0
    with gzip.open(ROOT/'test_states.jsonl.gz','rt',encoding='utf-8') as stream:
        for i,line in enumerate(stream):
            row=json.loads(line); state=row['state']; meta=metadata[row['episode']]
            assert row['label']==int(test['label'][i])==contact_teacher_action(state,meta['group'].startswith('dummy/'))
            assert row['teacher']==('heuristic' if meta['group'].startswith('dummy/') else 'contact')
            assert row['seed']==meta['seed'] and row['episode']==int(test['episode'][i])
            if i%67==0: samples.append((i,state))
            total_states+=1
    assert total_states==len(test['label'])
    evidence={}; summaries={}; reasons=Counter(); evaluated=0
    for label in ('341','342','source321','source322','official_v002'):
        evidence[label]={}; summaries[label]={}
        for policy in ('deterministic','sampled'):
            evidence[label][policy]=[]; summaries[label][policy]={}
            for side in ('attacker','defender'):
                p=ROOT/f'eval_{label}/{policy}_{side}.json'; result=read(p)
                raw=[json.loads(s) for s in p.with_name(f'{policy}_{side}_episodes.jsonl').read_text(encoding='utf-8').splitlines()]
                assert raw==result['episodes'] and len(raw)==(128 if side=='attacker' else 192)
                assert all(result[k]==0 for k in ('protocol_errors','invalid_actions','fallbacks','truncated'))
                assert not ({r['seed'] for r in raw}&(seen_seeds|{r['seed'] for r in metadata}))
                evidence[label][policy]+=raw; summaries[label][policy][side]=result['summary']
                reasons.update(r['termination_reason'] for r in raw); evaluated+=len(raw)
    assert evaluated==3200
    models={}
    for head,source_seed in (('341','321'),('342','322')):
        source=BattleBatchMaskablePPO.load(SOURCE/f'seed{source_seed}/supervised_final.zip',device='cpu')
        model=BattleBatchMaskablePPO.load(ROOT/f'seed{head}/supervised_final.zip',device='cpu')
        initial=BattleBatchMaskablePPO.load(ROOT/f'seed{head}/zero_initial.zip',device='cpu')
        assert sha256(ROOT/f'seed{head}/supervised_final.zip')==manifest['models'][head]['checkpoint_sha256']
        inherited=dict(source.policy.named_parameters())
        assert all(torch.equal(p,inherited[n]) for n,p in model.policy.named_parameters() if n in inherited)
        assert model.num_timesteps==model._n_updates==0 and not model.policy.optimizer.state
        assert {n for n,p in model.policy.named_parameters() if p.requires_grad}=={n for n,p in model.policy.named_parameters() if n.startswith('mlp_extractor.contact_scorer.')}
        actual=metrics(model.policy,td); assert actual==manifest['models'][head]['test']
        max_noncontact=max_move=0.
        with torch.no_grad():
            for idx in torch.arange(len(td['label'])).split(256):
                before=logits(source.policy,td,idx); after=cached_logits(model.policy,td,idx)
                zero=cached_logits(initial.policy,td,idx)
                assert torch.allclose(before,zero,atol=1e-5)
                rows=td['rows'][idx]
                contact=((rows[:,:,3]>0)&(rows[:,:,8]==0)).any(1)
                if (~contact).any(): max_noncontact=max(max_noncontact,float((before[~contact]-after[~contact]).abs().max()))
                move=rows[:,:,2]>0
                if move.any(): max_move=max(max_move,float((before[move]-after[move]).abs().max()))
            for i,state in samples:
                obs=torch.from_numpy(encode_observation(state)[None]); mask=action_masks(state)[None]
                p=model.policy.get_distribution(obs,action_masks=mask).distribution.probs[0]
                q=cached_logits(model.policy,td,torch.tensor([i])).softmax(1)[0]
                assert torch.allclose(p[:len(q)],q,atol=1e-6)
                context,rows=model.policy.mlp_extractor.features(obs)
                assert np.array_equal(context[0].numpy(),test['context'][i])
                assert np.array_equal(rows[0,:test['count'][i]].numpy(),test['rows'][i,:test['count'][i]])
                if not ((rows[:,:,3]>0)&(rows[:,:,8]==0)).any():
                    old=source.policy.get_distribution(obs,action_masks=mask).distribution.probs[0]
                    assert torch.equal(p,old)
        assert max_noncontact<1e-5 and max_move<1e-5
        subset_metrics={}
        for name,episodes in (('unseen_layout',new_layout),('unseen_initial',new_initial)):
            mask=np.isin(test['episode'],list(episodes))
            subset_metrics[name]=dict(episodes=len(episodes),metrics=metrics(model.policy,tensors({k:v[mask] for k,v in test.items()})))
        comparisons={}; retains={}
        for policy in ('deterministic','sampled'):
            comparisons[policy]={}
            for reference in (f'source{source_seed}','official_v002'):
                comparisons[policy][reference]={}
                for group in ('equal/peasant','equal/swordsman','dummy/peasant','dummy/swordsman'):
                    choose=lambda label:[r for r in evidence[label][policy] if r['group']==group]
                    comparisons[policy][reference][group]=paired(choose(head),choose(reference))
            d=summaries[head][policy]['defender']
            retains[policy]=all(d[f'dummy/{u}']['win_rate']>=.98 and d[f'dummy/{u}']['mean_steps']<=25 and not d[f'dummy/{u}']['stalls'] for u in ('peasant','swordsman'))
        reliable=all(comparisons[p][f'source{source_seed}']['equal/swordsman']['lower95']>0 and retains[p] for p in ('deterministic','sampled'))
        models[head]=dict(test=actual,subsets=subset_metrics,comparisons=comparisons,dummy_retention=retains,
            max_noncontact_logit_difference=max_noncontact,max_move_logit_difference=max_move,reliable_improvement=reliable)
    report=dict(status='complete',models=models,summary=summaries,termination_reasons=dict(reasons),evaluated_battles=evaluated,
        source_retained=True,all_normal=set(reasons)=={'army_defeated'},reliable_improvement=all(r['reliable_improvement'] for r in models.values()),published=False,stage_promoted=False)
    write_json(ROOT/'report.json',report)
    lines=['# 冻结基础后的接触残差监督结果','',
        '仅训练接触残差，来源和critic冻结；原观测、全合法mask、普通categorical保持。新标签99000000共320局，新实战101000000及守方+100000共3200局。运行时没有DP数值或教师标签。','',
        '| 模型 | 解码 | 等量农民左/右 | 等量剑士左/右 | 木桩农民胜率/步 | 木桩剑士胜率/步 |',
        '|---|---|---|---|---|---|']
    for label,policies in summaries.items():
        for policy,s in policies.items():
            a,d=s['attacker'],s['defender']; pea=d['dummy/peasant']; sword=d['dummy/swordsman']
            lines.append(f"| {label} | {policy} | {a['equal/peasant']['win_rate']:.2%}/{d['equal/peasant']['win_rate']:.2%} | {a['equal/swordsman']['win_rate']:.2%}/{d['equal/swordsman']['win_rate']:.2%} | {pea['win_rate']:.2%}/{pea['mean_steps']:.2f} | {sword['win_rate']:.2%}/{sword['mean_steps']:.2f} |")
    for head,r in models.items():
        lines+=['',f"seed{head}新标签：总体{r['test']['exact']:.2%}；关键等待{r['test']['contact_skip']}；接触攻击{r['test']['contact_attack']}。"]
        for policy,references in r['comparisons'].items():
            for reference,groups in references.items():
                v=groups['equal/swordsman']
                lines.append(f"- {policy} 剑士相对{reference}：{v['delta']*100:+.2f}pp，布局配对95%[{v['lower95']*100:+.2f},{v['upper95']*100:+.2f}]pp。")
        lines.append(f"- 木桩保持：{r['dummy_retention']}；可靠提升：{r['reliable_improvement']}。")
    lines+=['',f"终局原因：{dict(reasons)}。协议/非法/兜底/截断均0，冻结、零迁移、非接触保持、缓存部署及hash检查通过。",'',
        f"两种子/双解码可靠提升门槛：{report['reliable_improvement']}。未自动替换正式模型，完整阶段1B及最终目标不降。critic未训练，无PPO；所有失败、原始标签和模型留档。复核：python report_contact_residual.py。"]
    (ROOT/'结果.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__': main()
