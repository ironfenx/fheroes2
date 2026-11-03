"""Two fixed DAgger rounds: annotate learner states without changing inference."""
import argparse
from collections import Counter
from datetime import datetime
import gzip
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from contact_reference_teacher import contact_teacher_action
from train_reference_supervised import bank_for
from train_supervised import RL, tensors, logits
from train_contact_residual import metrics
from train_curriculum import BattleBatchMaskablePPO, EXE, engine, evaluate, sha256, write_json
from report_supervised import paired
from vt2_observation import encode_observation, action_masks

ROOT=RL/'runs/supervised_20261019_dagger_v1'
SOURCE=RL/'runs/supervised_20261019_contact_v1'
SEEDS=((351,321),(352,322))


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def merge(parts):
    width=max(p['rows'].shape[1] for p in parts)
    padded=[np.pad(p['rows'],((0,0),(0,width-p['rows'].shape[1]),(0,0))) for p in parts]
    return {k:np.concatenate(padded if k=='rows' else [p[k] for p in parts]) for k in parts[0]}


def collect(model,head,round_index):
    name=f'round{round_index}_learner{head}'
    seed=110000000+(round_index-1)*2000000+(head-351)*1000000
    samples=[]; metadata=[]; disagreements=Counter()
    with gzip.open(ROOT/f'{name}_states.jsonl.gz','wt',encoding='utf-8') as stream:
        for side in ('attacker','defender'):
            bank=bank_for(seed,16,side)
            path=ROOT/f'{name}_{side}_scenarios.json'; write_json(path,bank)
            torch.manual_seed(head+round_index)
            with engine(path,side,diagnostics=True) as base:
                for scene in bank:
                    state,info=base.reset(); assert not info['skipped_terminal_connections']
                    episode=len(metadata); takeover=False; learner_steps=0
                    obs=encode_observation(state)
                    initial_hash=hashlib.sha256(obs.tobytes()).hexdigest()
                    initial=state.get('battle_initial_state',state)
                    layout=[{k:c[k] for k in ('index','blocked','is_moat','defense_condition','gate_passable')} for c in initial['board_cells']]
                    layout_hash=hashlib.sha256(json.dumps(layout,sort_keys=True).encode()).hexdigest()
                    for step in range(2000):
                        label=contact_teacher_action(state,scene['dummy'])
                        if step<64:
                            obs=encode_observation(state)
                            index=int(model.predict(obs,action_masks=action_masks(state),deterministic=scene['seed']%2==0)[0])
                            with torch.no_grad():
                                context,rows=model.policy.mlp_extractor.features(torch.from_numpy(obs[None]))
                            n=len(state['valid_actions'])
                            samples.append(dict(context=context[0].numpy().copy(),rows=rows[0,:n].numpy().copy(),
                                label=label,count=n,episode=episode,side=side=='attacker'))
                            stream.write(json.dumps(dict(episode=episode,seed=scene['seed'],step=step,
                                state=state,label=label,executed=index,teacher='heuristic' if scene['dummy'] else 'contact'))+'\n')
                            if index!=label:
                                a=state['valid_actions'][index]['type']; b=state['valid_actions'][label]['type']
                                disagreements[f'{scene["group"]}:{a}->{b}']+=1
                            learner_steps+=1
                        else:
                            index=label; takeover=True
                        assert action_masks(state)[index]
                        state,reward,done,truncated,info=base.step(state['valid_actions'][index])
                        assert not truncated and not info['protocol_error'] and not info.get('invalid_action',False),info
                        assert info['last_action_feedback']['status']=='executed',info
                        if done: break
                    else: raise RuntimeError('Collector exceeded finite battle limit')
                    metadata.append(dict(episode=episode,seed=scene['seed'],side=side,group=scene['group'],
                        winner=state['winner_side'],termination_reason=state['termination_reason'],
                        teacher_takeover=takeover,learner_steps=learner_steps,total_steps=step+1,
                        initial_obs_sha256=initial_hash,layout_sha256=layout_hash))
                    if len(metadata)%32==0: print(name,len(metadata),flush=True)
    width=max(r['count'] for r in samples)
    rows=np.zeros((len(samples),width,68),np.float32)
    for i,r in enumerate(samples): rows[i,:r['count']]=r['rows']
    data={k:np.array([r[k] for r in samples]) for k in ('context','label','count','episode','side')}
    data['rows']=rows
    np.savez_compressed(ROOT/f'{name}.npz',**data)
    write_json(ROOT/f'{name}_episodes.json',metadata)
    audit=dict(battles=len(metadata),states=len(samples),teacher_takeovers=sum(r['teacher_takeover'] for r in metadata),
        disagreements=dict(disagreements),termination_reasons=dict(Counter(r['termination_reason'] for r in metadata)))
    write_json(ROOT/f'{name}_audit.json',audit)
    return data,audit


def fit(model,head,round_index,data,validation):
    torch.manual_seed(head+round_index)
    actor=list(model.policy.mlp_extractor.context_net.parameters())+list(model.policy.mlp_extractor.scorer.parameters())
    optimizer=torch.optim.Adam(actor,lr=3e-4)
    directory=ROOT/f'seed{head}'; directory.mkdir(exist_ok=True)
    history=[]
    with SummaryWriter(str(directory/'tensorboard')) as writer:
        for epoch in range(20):
            losses=[]
            for idx in torch.randperm(len(data['label'])).split(128):
                loss=torch.nn.functional.cross_entropy(logits(model.policy,data,idx),data['label'][idx])
                optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(actor,1); optimizer.step()
                losses.append(float(loss.detach()))
            row=dict(epoch=epoch+1,loss=float(np.mean(losses)),validation=metrics(model.policy,validation))
            history.append(row)
            tick=(round_index-1)*20+epoch+1
            writer.add_scalar('监督学习/学员轨迹纠错损失',row['loss'],tick)
            writer.add_scalar('监督学习/验证准确率',row['validation']['exact'],tick)
            if (epoch+1)%5==0: print(head,round_index,row,flush=True)
    path=directory/f'round{round_index}.zip'; model.save(path)
    record=dict(history=history,checkpoint_sha256=sha256(path),states=len(data['label']))
    write_json(directory/f'round{round_index}_learning.json',record)
    return record


def run():
    ROOT.mkdir(exist_ok=False)
    paths=[EXE,RL/'ppo_fheroes2_baseline_v001.zip',RL/'ppo_fheroes2_baseline_v002.zip']
    paths += [SOURCE/f'{n}.npz' for n in ('train','validation')]
    paths += [SOURCE/f'seed{s}/supervised_final.zip' for _,s in SEEDS]
    paths += [RL/p for p in ('train_supervised_dagger.py','train_supervised.py','train_curriculum.py',
        'contact_reference_teacher.py','contact_duel.py','train_reference_supervised.py','train_contact_residual.py',
        'supervised_policy.py','candidate_policy.py','vt2_observation.py','fheroes2_env.py','melee_env.py',
        'runs/supervised_20261019_dagger_protocol.md')]
    hashes={str(p):sha256(p) for p in paths}
    manifest=dict(status='running',started=datetime.now().isoformat(),inputs_sha256=hashes,rounds={},evaluations={},
        published=False,stage_promoted=False,ppo_updates=0,critic_trained=False)
    write_json(ROOT/'manifest.json',manifest)
    try:
        models={str(h):BattleBatchMaskablePPO.load(SOURCE/f'seed{s}/supervised_final.zip',device='cpu') for h,s in SEEDS}
        parts=[dict(np.load(SOURCE/'train.npz'))]
        validation=tensors(dict(np.load(SOURCE/'validation.npz')))
        for round_index in (1,2):
            record=dict(collections={},training={})
            for head,_ in SEEDS:
                data,audit=collect(models[str(head)],head,round_index)
                parts.append(data); record['collections'][str(head)]=audit
            data=tensors(merge(parts))
            for head,_ in SEEDS:
                record['training'][str(head)]=fit(models[str(head)],head,round_index,data,validation)
            manifest['rounds'][str(round_index)]=record; write_json(ROOT/'manifest.json',manifest)
        for _,s in SEEDS: models[f'source{s}']=BattleBatchMaskablePPO.load(SOURCE/f'seed{s}/supervised_final.zip',device='cpu')
        models['official_v002']=BattleBatchMaskablePPO.load(RL/'ppo_fheroes2_baseline_v002.zip',device='cpu')
        for name,model in models.items():
            directory=ROOT/f'eval_{name}'; directory.mkdir()
            for decoding in ('deterministic','sampled'):
                for side in ('attacker','defender'):
                    evaluate(model,bank_for(120000000,32,side),directory,f'{decoding}_{side}',
                        policy=decoding,agent_side=side,diagnostics=True)
            manifest['evaluations'][name]=640; write_json(ROOT/'manifest.json',manifest)
        manifest['status']='complete'
    except BaseException as error:
        manifest.update(status='failed',error=repr(error)); raise
    finally:
        manifest.update(finished=datetime.now().isoformat(),inputs_unchanged=hashes=={str(p):sha256(p) for p in paths})
        write_json(ROOT/'manifest.json',manifest)
        assert manifest['inputs_unchanged']


def verify():
    manifest=read(ROOT/'manifest.json')
    assert manifest['status']=='complete' and manifest['inputs_unchanged']
    assert all(sha256(Path(p))==h for p,h in manifest['inputs_sha256'].items())
    training_seeds={r['seed'] for n in ('train','validation') for r in read(SOURCE/f'{n}_episodes.json')}
    seen_layout={r['layout_sha256'] for r in read(SOURCE/'train_episodes.json')}
    seen_initial={r['initial_obs_sha256'] for r in read(SOURCE/'train_episodes.json')}
    state_counts={}; models={}
    for head,source_seed in SEEDS:
        model=BattleBatchMaskablePPO.load(ROOT/f'seed{head}/round2.zip',device='cpu')
        source=BattleBatchMaskablePPO.load(SOURCE/f'seed{source_seed}/supervised_final.zip',device='cpu')
        assert model.num_timesteps==model._n_updates==0 and not model.policy.optimizer.state
        inherited=dict(source.policy.named_parameters())
        changed=[n for n,p in model.policy.named_parameters() if not torch.equal(p,inherited[n])]
        assert changed and all('context_net' in n or '.scorer.' in n for n in changed)
        for round_index in (1,2):
            name=f'round{round_index}_learner{head}'
            data=dict(np.load(ROOT/f'{name}.npz')); td=tensors(data)
            metadata=read(ROOT/f'{name}_episodes.json'); assert len(metadata)==160
            seeds={r['seed'] for r in metadata}; assert not training_seeds&seeds
            training_seeds|=seeds
            seen_layout.update(r['layout_sha256'] for r in metadata)
            seen_initial.update(r['initial_obs_sha256'] for r in metadata)
            i=-1
            with gzip.open(ROOT/f'{name}_states.jsonl.gz','rt',encoding='utf-8') as stream:
                for i,line in enumerate(stream):
                    row=json.loads(line); state=row['state']; meta=metadata[row['episode']]
                    assert row['seed']==meta['seed'] and row['label']==int(data['label'][i])
                    assert row['label']==contact_teacher_action(state,meta['group'].startswith('dummy/'))
                    assert action_masks(state)[row['executed']] and row['step']<64
                    if i%211==0:
                        obs=torch.from_numpy(encode_observation(state)[None])
                        with torch.no_grad():
                            ctx,rows=model.policy.mlp_extractor.features(obs)
                            p=model.policy.get_distribution(obs,action_masks=action_masks(state)[None]).distribution.probs[0]
                            q=logits(model.policy,td,torch.tensor([i])).softmax(1)[0]
                        assert np.array_equal(ctx[0].numpy(),data['context'][i])
                        assert np.array_equal(rows[0,:data['count'][i]].numpy(),data['rows'][i,:data['count'][i]])
                        assert torch.allclose(p[:len(q)],q,atol=1e-6)
            assert i+1==len(data['label']); state_counts[name]=i+1
            assert sha256(ROOT/f'seed{head}/round{round_index}.zip')==manifest['rounds'][str(round_index)]['training'][str(head)]['checkpoint_sha256']
        models[str(head)]=dict(critic_unchanged=True,ppo_updates=0)
    evidence={}; summaries={}; reasons=Counter(); unseen={}
    for label in ('351','352','source321','source322','official_v002'):
        evidence[label]={}; summaries[label]={}
        for decoding in ('deterministic','sampled'):
            evidence[label][decoding]=[]; summaries[label][decoding]={}
            for side in ('attacker','defender'):
                path=ROOT/f'eval_{label}/{decoding}_{side}.json'; result=read(path)
                raw=[json.loads(s) for s in path.with_name(f'{decoding}_{side}_episodes.jsonl').read_text(encoding='utf-8').splitlines()]
                assert raw==result['episodes'] and len(raw)==(128 if side=='attacker' else 192)
                assert all(result[k]==0 for k in ('protocol_errors','invalid_actions','fallbacks','truncated'))
                assert not training_seeds&{r['seed'] for r in raw}
                evidence[label][decoding]+=raw; summaries[label][decoding][side]=result['summary']
                reasons.update(r['termination_reason'] for r in raw)
        raw=evidence[label]['deterministic']
        unseen[label]=dict(episodes=len(raw),unseen_layout=sum(r['layout_sha256'] not in seen_layout for r in raw),
            unseen_initial=sum(r['initial_obs_sha256'] not in seen_initial for r in raw))
    for head,source in SEEDS:
        r=models[str(head)]; r['comparisons']={}; r['foundation']={}
        for decoding in ('deterministic','sampled'):
            choose=lambda label,group:[x for x in evidence[label][decoding] if x['group']==group]
            r['comparisons'][decoding]={label:paired(choose(str(head),'equal/swordsman'),choose(label,'equal/swordsman'))
                for label in (f'source{source}','official_v002')}
            summary=summaries[str(head)][decoding]
            dummy=summary['defender']
            r['foundation'][decoding]=all(dummy[f'dummy/{u}']['win_rate']>=.98 and dummy[f'dummy/{u}']['mean_steps']<=25 and not dummy[f'dummy/{u}']['stalls'] for u in ('peasant','swordsman')) and all(summary[s]['equal/peasant']['win_rate']>=.98 for s in ('attacker','defender'))
        r['reliable_improvement']=all(r['foundation'][p] and r['comparisons'][p][f'source{source}']['lower95']>0 for p in ('deterministic','sampled'))
    report=dict(status='complete',models=models,summaries=summaries,state_counts=state_counts,unseen=unseen,
        termination_reasons=dict(reasons),reliable_improvement=all(r['reliable_improvement'] for r in models.values()),
        published=False,stage_promoted=False)
    write_json(ROOT/'report.json',report)
    lines=['# 两轮学员轨迹纠错实战结果','','教师只标注学员状态；前64步学员自由执行，此后接管仅用于结束采集局，不计学员胜利。640局采集，3200局独立对照；模型/EXE未发布覆盖。','',
        '| 模型 | 解码 | 农民左/右胜率 | 剑士左/右胜率 | 木桩农民胜率/步 | 木桩剑士胜率/步 |','|---|---|---|---|---|---|']
    for label,policies in summaries.items():
        for decoding,s in policies.items():
            a,d=s['attacker'],s['defender']; pea,sword=d['dummy/peasant'],d['dummy/swordsman']
            lines.append(f"| {label} | {decoding} | {a['equal/peasant']['win_rate']:.2%}/{d['equal/peasant']['win_rate']:.2%} | {a['equal/swordsman']['win_rate']:.2%}/{d['equal/swordsman']['win_rate']:.2%} | {pea['win_rate']:.2%}/{pea['mean_steps']:.2f} | {sword['win_rate']:.2%}/{sword['mean_steps']:.2f} |")
    for head,r in models.items():
        lines+=['',f"seed{head}基础保持：{r['foundation']}；可靠提升：{r['reliable_improvement']}。"]
        for decoding,comparisons in r['comparisons'].items():
            for label,c in comparisons.items():
                lines.append(f"- {decoding} 相对{label}剑士：{c['delta']*100:+.2f}pp，布局配对95%[{c['lower95']*100:+.2f},{c['upper95']*100:+.2f}]pp。")
    lines+=['',f'终局：{dict(reasons)}。协议/非法/兜底/截断0；输入hash、标签、缓存部署、critic保持、PPO0复核通过。',
        f'自然未见布局/初态：{unseen}。原阶段验收不降低。复核：python train_supervised_dagger.py --verify。']
    (ROOT/'结果.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--verify',action='store_true'); args=parser.parse_args()
    torch.set_num_threads(1); logging.getLogger('fheroes2_env').setLevel(logging.ERROR)
    if args.verify: verify()
    else: run(); verify()
