"""Read-only audit of fixed value warmup and PPO pilot artifacts."""
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from train_value_ppo import ROOT,SOURCE,HEADS,read,returns,value_metrics,verify_actor
from train_curriculum import BattleBatchMaskablePPO,sha256,write_json,summarize
from vt2_observation import action_masks,encode_observation
from report_supervised import paired


def main():
    torch.set_num_threads(1)
    manifest=read(ROOT/'manifest.json')
    assert manifest['status'] in ('complete','value_gate_failed') and manifest['inputs_unchanged']
    assert all(sha256(Path(p))==h for p,h in manifest['inputs_sha256'].items())
    seeds=set(); layouts=set(); initials=set(); outcomes=Counter(); states=0; values_report={}
    for head in HEADS:
        record=manifest['value'][str(head)]
        old=BattleBatchMaskablePPO.load(SOURCE/f'seed{head}/round2.zip',device='cpu')
        warm=BattleBatchMaskablePPO.load(ROOT/f'seed{head}/value_warm.zip',device='cpu')
        assert sha256(ROOT/f'seed{head}/value_warm.zip')==record['checkpoint_sha256']
        assert verify_actor(head)==record['unchanged_probability_probes']
        for split in ('train','validation','test'):
            metadata=read(ROOT/f'{head}_{split}_episodes.json')
            new={r['seed'] for r in metadata}; assert not seeds&new; seeds|=new
            layouts.update(r['layout_sha256'] for r in metadata); initials.update(r['initial_obs_sha256'] for r in metadata)
            outcomes.update(r['termination_reason'] for r in metadata)
            data=dict(np.load(ROOT/f'{head}_{split}.npz'))
            i=-1
            with gzip.open(ROOT/f'{head}_{split}_states.jsonl.gz','rt',encoding='utf-8') as stream:
                for i,line in enumerate(stream):
                    row=json.loads(line); meta=metadata[row['episode']]
                    assert row['seed']==meta['seed'] and row['episode']==data['episode'][i]
                    assert action_masks(row['state'])[row['action']] and not row['state']['battle_over']
            assert i+1==len(data['target']); states+=i+1
            if split=='test':
                td={k:torch.from_numpy(v) for k,v in data.items()}
                assert value_metrics(old.policy,td,record['train_constants'])==record['before']
                assert value_metrics(warm.policy,td,record['train_constants'])==record['after']
        before=record['before']['all']['mse']; after=record['after']['all']['mse']
        values_report[str(head)]=dict(before=before,after=after,reduction=1-after/before,
            test_constant=record['after']['all']['constant_mse'],passed=record['passed'],actor_unchanged=True)
    assert len(seeds)==960
    if manifest['status']=='value_gate_failed':
        assert not manifest['ppo'] and not manifest['evaluations']
        result=dict(status='verified_value_gate_failed',value=values_report,collected_battles=960,states=states)
        write_json(ROOT/'verification.json',result); print(json.dumps(result)); return
    assert all(r['passed'] for r in values_report.values())
    training=0; ppo_states=0; checkpoint_hashes={}; distributions={}
    for head in HEADS:
        old=BattleBatchMaskablePPO.load(SOURCE/f'seed{head}/round2.zip',device='cpu')
        final_path=ROOT/f'seed{head}/ppo_round2.zip'
        final=BattleBatchMaskablePPO.load(final_path,device='cpu')
        inherited=dict(old.policy.named_parameters())
        changed=[n for n,p in final.policy.named_parameters() if not torch.equal(p,inherited[n])]
        assert any('scorer' in n or 'context_net' in n for n in changed)
        assert any('critic' in n or 'value_net' in n for n in changed)
        assert all(torch.isfinite(p).all() for p in final.policy.parameters())
        assert final.policy.optimizer.state and final.target_kl==.01 and final.n_epochs==4 and final.gamma==.99
        assert all(torch.isfinite(v).all() for s in final.policy.optimizer.state.values() for v in s.values() if torch.is_tensor(v))
        probes=[]
        with gzip.open(ROOT/f'{head}_test_states.jsonl.gz','rt',encoding='utf-8') as stream:
            for i,line in enumerate(stream):
                if i%7: continue
                state=json.loads(line)['state']; obs=torch.from_numpy(encode_observation(state)[None]); mask=action_masks(state)[None]
                with torch.no_grad():
                    a=old.policy.get_distribution(obs,action_masks=mask).distribution.probs[0]
                    b=final.policy.get_distribution(obs,action_masks=mask).distribution.probs[0]
                    entropy=lambda p:float(-(p*p.clamp_min(1e-30).log()).sum())
                    probes.append(dict(source_entropy=entropy(a),final_entropy=entropy(b),source_max_probability=float(a.max()),
                        final_max_probability=float(b.max()),changed_argmax=int(a.argmax()!=b.argmax()),
                        kl=float((a*(a.clamp_min(1e-30).log()-b.clamp_min(1e-30).log())).sum()),
                        attack_available=any(x['type']=='ATTACK' for x in state['valid_actions'])))
        distributions[str(head)]={}
        for name,selected in (('all',probes),('attack_available',[r for r in probes if r['attack_available']])):
            assert selected
            distributions[str(head)][name]=dict(probes=len(selected),**{k:float(np.mean([r[k] for r in selected]))
                for k in ('source_entropy','final_entropy','source_max_probability','final_max_probability','changed_argmax','kl')})
        raw=[json.loads(line) for line in (ROOT/f'seed{head}/ppo_episodes.jsonl').read_text(encoding='utf-8').splitlines()]
        assert len(raw)==320 and raw[-1]['step']==final.num_timesteps
        assert final._n_updates==16 and final.battle_batch_update==4
        updates=read(ROOT/f'seed{head}/ppo_updates.json'); assert updates==manifest['ppo'][str(head)] and len(updates)==4
        assert sum(r['battles'] for r in updates)==320
        assert all(r['metrics'] and r['metrics']['train/learning_rate']==3e-5 for r in updates)
        assert all(np.isfinite(v) for r in updates for v in r['metrics'].values())
        for round_index in (1,2):
            for side in ('attacker','defender'):
                bank=read(ROOT/f'seed{head}/ppo{round_index}_{side}_scenarios.json')
                new={r['seed'] for r in bank}; assert not seeds&new; seeds|=new
                assert len(bank)==(64 if side=='attacker' else 96)
        outcomes.update(r['termination_reason'] for r in raw)
        training+=len(raw); ppo_states+=final.num_timesteps; checkpoint_hashes[str(head)]=sha256(final_path)
    assert training==640 and len(seeds)==1600
    evidence={}; normal=Counter(); evaluated=0; unseen={}
    for label in ('351','352','source351','source352','official_v002'):
        evidence[label]={}
        for policy in ('deterministic','sampled'):
            evidence[label][policy]=[]
            for side in ('attacker','defender'):
                path=ROOT/f'eval_{label}/{policy}_{side}.json'; result=read(path)
                raw=[json.loads(s) for s in path.with_name(f'{policy}_{side}_episodes.jsonl').read_text(encoding='utf-8').splitlines()]
                assert raw==result['episodes'] and len(raw)==(128 if side=='attacker' else 192)
                assert summarize(raw)==result['summary']
                assert not seeds&{r['seed'] for r in raw}
                assert all(result[k]==0 for k in ('protocol_errors','fallbacks','invalid_actions','truncated'))
                evidence[label][policy]+=raw; evaluated+=len(raw); normal.update(r['termination_reason'] for r in raw)
        raw=evidence[label]['deterministic']
        unseen[label]=dict(episodes=len(raw),unseen_layout=sum(r['layout_sha256'] not in layouts for r in raw),
            unseen_initial=sum(r['initial_obs_sha256'] not in initials for r in raw))
    assert evaluated==3200
    report=read(ROOT/'report.json')
    for head in HEADS:
        for policy in ('deterministic','sampled'):
            choose=lambda label:[r for r in evidence[label][policy] if r['group']=='equal/swordsman']
            for label in (f'source{head}','official_v002'):
                assert paired(choose(str(head)),choose(label))==report['comparisons'][str(head)][policy][label]
    result=dict(status='verified',value=values_report,collected_battles=960,value_states=states,ppo_battles=training,
        ppo_states=ppo_states,evaluated_battles=evaluated,training_termination_reasons=dict(outcomes),
        evaluation_termination_reasons=dict(normal),unseen=unseen,checkpoint_sha256=checkpoint_hashes,
        distributions=distributions,inputs_unchanged=True,published=False)
    write_json(ROOT/'verification.json',result); print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__': main()
