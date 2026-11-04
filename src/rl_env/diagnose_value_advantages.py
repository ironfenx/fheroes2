"""Offline GAE audit on recorded source trajectories, not reconstructed PPO logs."""
from collections import Counter,defaultdict
import gzip
import json
from types import SimpleNamespace

import numpy as np
import torch

from train_value_ppo import ROOT,SOURCE,HEADS,read,values
from train_curriculum import BattleBatchMaskablePPO,write_json
from vt2_observation import encode_observation,action_masks
from melee_env import MeleeTrainingEnv
from contact_duel import swordsman_action_values


def gae(v,outcome,gamma=.99,lam=.95):
    result=np.zeros(len(v)); last=0.
    for i in range(len(v)-1,-1,-1):
        delta=(outcome if i==len(v)-1 else gamma*v[i+1])-v[i]
        last=delta+gamma*lam*last; result[i]=last
    return result


def main():
    torch.set_num_threads(1); table=swordsman_action_values(); report={}
    assert np.allclose(gae(np.zeros(3),1),[.9405**2,.9405,1.])
    for head in HEADS:
        source=BattleBatchMaskablePPO.load(SOURCE/f'seed{head}/round2.zip',device='cpu')
        warm=BattleBatchMaskablePPO.load(ROOT/f'seed{head}/value_warm.zip',device='cpu')
        final=BattleBatchMaskablePPO.load(ROOT/f'seed{head}/ppo_round2.zip',device='cpu')
        data=dict(np.load(ROOT/f'{head}_train.npz')); metadata=read(ROOT/f'{head}_train_episodes.json')
        with torch.no_grad(): v=torch.cat([values(warm.policy,torch.from_numpy(c)) for c in np.array_split(data['context'],16)]).numpy()
        a=np.zeros(len(v))
        for meta in metadata:
            idx=np.where(data['episode']==meta['episode'])[0]; a[idx]=gae(v[idx],meta['outcome'])
        normalized=(a-a.mean())/(a.std()+1e-8); cases=[]; changes=[]; groups=defaultdict(list)
        with gzip.open(ROOT/f'{head}_train_states.jsonl.gz','rt',encoding='utf-8') as stream:
            for i,line in enumerate(stream):
                row=json.loads(line); state=row['state']; meta=metadata[row['episode']]
                obs=torch.from_numpy(encode_observation(state)[None]); mask=action_masks(state)[None]
                with torch.no_grad():
                    p=source.policy.get_distribution(obs,action_masks=mask).distribution.probs[0].numpy()
                    q=final.policy.get_distribution(obs,action_masks=mask).distribution.probs[0].numpy()
                groups[meta['group']].append(dict(advantage=float(a[i]),abs_advantage=abs(float(a[i]))))
                if meta['group'].endswith('/peasant') and p.argmax()!=q.argmax():
                    changes.append(dict(seed=row['seed'],step=row['step'],group=meta['group'],side=meta['side'],
                        source=state['valid_actions'][int(p.argmax())],final=state['valid_actions'][int(q.argmax())],
                        source_probability=float(p.max()),new_probability=float(q.max())))
                if meta['group']!='equal/swordsman': continue
                hp=MeleeTrainingEnv._exchange_hp(SimpleNamespace(agent_side=meta['side']),state)
                if hp is None: continue
                attack,skip=table[:,hp[0],hp[1]]
                if abs(skip-attack)<=.01: continue
                desired='SKIP' if skip>attack else 'ATTACK'
                actual=state['valid_actions'][row['action']]['type']; correct=actual==desired
                indexes=[0] if desired=='SKIP' else [j for j,x in enumerate(state['valid_actions']) if x['type']=='ATTACK']
                cases.append(dict(seed=row['seed'],episode=row['episode'],step=row['step'],side=meta['side'],
                    outcome=meta['outcome'],own_hp=hp[0],enemy_hp=hp[1],desired=desired,actual=actual,
                    correct=correct,restricted_gap=float(abs(skip-attack)),advantage=float(a[i]),
                    global_normalized_advantage=float(normalized[i]),
                    aligned=bool((a[i]>0)==correct),normalized_aligned=bool((normalized[i]>0)==correct),
                    source_probability=float(p[indexes].sum()),final_probability=float(q[indexes].sum())))
        summary={}
        for desired in ('SKIP','ATTACK'):
            selected=[r for r in cases if r['desired']==desired]
            summary[desired]={}
            for label,subset in (('all',selected),('correct',[r for r in selected if r['correct']]),('incorrect',[r for r in selected if not r['correct']])):
                summary[desired][label]=dict(states=len(subset),aligned=sum(r['aligned'] for r in subset),
                    normalized_aligned=sum(r['normalized_aligned'] for r in subset),
                    mean_advantage=float(np.mean([r['advantage'] for r in subset])) if subset else None,
                    probability_delta=float(np.mean([r['final_probability']-r['source_probability'] for r in subset])) if subset else None)
        losses={}
        for policy in ('deterministic','sampled'):
            for side in ('attacker','defender'):
                own=read(ROOT/f'eval_{head}/{policy}_{side}.json')['episodes']
                old={r['seed']:r for r in read(ROOT/f'eval_source{head}/{policy}_{side}.json')['episodes']}
                losses[f'{policy}_{side}']=[dict(seed=r['seed'],scenario=r['scenario'],steps=r['steps'],source_steps=old[r['seed']]['steps']) for r in own
                    if r['group'].endswith('/peasant') and not r['win'] and old[r['seed']]['win']]
        report[str(head)]=dict(summary=summary,critical=cases,peasant_argmax_changes=changes,peasant_lost_from_source=losses,
            groups={g:dict(states=len(rows),advantage_mass=sum(r['abs_advantage'] for r in rows)) for g,rows in groups.items()})
    write_json(ROOT/'advantage_diagnosis.json',report)
    lines=['# 真实来源轨迹上的优势信号检查','','从已记录的value-train轨迹和预热critic按gamma.99/lambda.95重算GAE；不是历史PPO rollout原始优势，不声称完全重放训练。全局标准化只作敏感性对照，实际SB3按小批标准化。受限DP只作离线标尺，不能保证引擎最优。','']
    for head,r in report.items():
        lines += [f"## {head}",'',f"战术样本与信号：{r['summary']}",'',f"原始农民轨迹上argmax改变{len(r['peasant_argmax_changes'])}条；对照中来源获胜但新模型失败：{r['peasant_lost_from_source']}",'']
    (ROOT/'优势诊断.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({h:dict(summary=r['summary'],peasant_changes=len(r['peasant_argmax_changes']),losses=r['peasant_lost_from_source']) for h,r in report.items()},ensure_ascii=False))


if __name__=='__main__': main()
