"""Verify teacher labels, deployment features, fresh weights, and closed-loop results."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from train_supervised import RL, EXE, TEACHER_EXE, teacher_index, fresh, tensors, accuracy
from train_curriculum import BattleBatchMaskablePPO, sha256, write_json
from vt2_observation import encode_observation


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sources():
    return [RL/p for p in ('train_supervised.py','train_curriculum.py','candidate_policy.py',
            'vt2_observation.py','runs/supervised_20261019_protocol.md')] + [
            RL.parent/'fheroes2/battle'/p for p in ('battle_arena.cpp','battle_rl_bridge.cpp','battle_rl_bridge.h')]


def verify(root):
    torch.set_num_threads(1)
    manifest=read(root/'manifest.json')
    assert manifest['status']=='complete' and manifest['official_inputs_unchanged']
    assert manifest['preflight_replayed_actions']==102 and manifest['preflight_native_states']==114
    assert all(sha256(Path(p))==h for p,h in manifest['official_inputs_sha256'].items())
    assert sha256(TEACHER_EXE)==manifest['teacher_exe_sha256']
    assert all(sha256(Path(p))==h for p,h in read(root/'sources_sha256.json').items())
    network=fresh(300).policy.mlp_extractor
    banks, dataset_counts, layout_sets, initial_sets = {}, {}, {}, {}
    for name, expected_battles in (('train',768),('validation',192),('test',192)):
        bank=read(root/f'{name}_scenarios.json'); metadata=read(root/f'{name}_episodes.json')
        assert len(bank)==len(metadata)==expected_battles
        banks[name]={s['seed'] for s in bank}
        data=dict(np.load(root/f'{name}.npz'))
        n=0; type_counts=Counter(); layouts=set(); initials=set()
        with gzip.open(root/f'{name}_states.jsonl.gz','rt',encoding='utf-8') as stream:
            for line in stream:
                row=json.loads(line); state=row['state']; episode=row['episode']
                label=teacher_index(state)
                assert label==row['label']==int(data['label'][n])
                assert episode==int(data['episode'][n]) and row['seed']==bank[episode]['seed']
                assert int(data['count'][n])==len(state['valid_actions'])
                assert bool(data['side'][n])==(state['perspective_side']=='attacker')
                type_counts[state['valid_actions'][label]['type']]+=1
                if row['step']==0:
                    initial=state['battle_initial_state']
                    board=[{k:c[k] for k in ('index','blocked','is_moat','defense_condition','gate_passable')} for c in initial['board_cells']]
                    layouts.add(hashlib.sha256(json.dumps(board,sort_keys=True).encode()).hexdigest())
                    initials.add(hashlib.sha256(encode_observation(state).tobytes()).hexdigest())
                if n%257==0:
                    with torch.no_grad():
                        context, rows=network.features(torch.from_numpy(encode_observation(state)[None]))
                    count=int(data['count'][n])
                    assert np.array_equal(context[0].numpy(),data['context'][n])
                    assert np.array_equal(rows[0,:count].numpy(),data['rows'][n,:count])
                n+=1
        assert n==len(data['label'])==sum(m['steps'] for m in metadata)
        dataset_counts[name]=dict(battles=expected_battles,states=n,types=dict(type_counts),
                                 dataset_sha256=sha256(root/f'{name}.npz'))
        layout_sets[name],initial_sets[name]=layouts,initials
    for a,b in (('train','validation'),('train','test'),('validation','test')):
        assert not banks[a]&banks[b]
    overlap={a+'_'+b:dict(layouts=len(layout_sets[a]&layout_sets[b]),initial_observations=len(initial_sets[a]&initial_sets[b]))
             for a,b in (('train','validation'),('train','test'),('validation','test'))}
    teacher=read(root/'teacher_evaluation_episodes.json')
    assert len(teacher)==192
    evaluation_seeds={s['seed'] for s in read(root/'teacher_evaluation_scenarios.json')}
    assert not evaluation_seeds.intersection(set.union(*banks.values()))
    teacher_by_seed={r['seed']:r for r in teacher}
    results={}; total_evals=0
    for seed in (301,302):
        directory=root/f'seed{seed}'
        model=BattleBatchMaskablePPO.load(directory/'supervised_final.zip',device='cpu')
        initial=BattleBatchMaskablePPO.load(directory/'random_initial.zip',device='cpu')
        expected=fresh(seed)
        assert all(torch.equal(p,dict(expected.policy.named_parameters())[n]) for n,p in initial.policy.named_parameters())
        assert model.num_timesteps==model._n_updates==0
        assert not model.policy.optimizer.state
        changed=[n for n,p in model.policy.named_parameters() if not torch.equal(p,dict(initial.policy.named_parameters())[n])]
        assert changed and all('critic' not in n and not n.startswith('value_net') for n in changed)
        assert sha256(directory/'supervised_final.zip')==manifest['models'][str(seed)]['checkpoint_sha256']
        test=accuracy(model.policy,tensors(dict(np.load(root/'test.npz'))))
        assert test==manifest['models'][str(seed)]['test']
        learning=read(directory/'learning.json')
        assert len(learning['history'])==40 and not learning['inherited_weights']
        tests_pass=test['exact']>=.85 and all(v['exact']>=.8 for v in test['per_type'].values())
        paired_results={}; dummy_ok=True; normal=True; rows_all=[]
        for policy in ('deterministic','sampled'):
            paired_results[policy]={}
            for side in ('attacker','defender'):
                evidence=read(directory/f'{policy}_{side}.json')
                raw=[json.loads(s) for s in (directory/f'{policy}_{side}_episodes.jsonl').read_text(encoding='utf-8').splitlines()]
                assert raw==evidence['episodes']
                assert len(raw)==(128 if side=='attacker' else 192)
                assert all(evidence[k]==0 for k in ('protocol_errors','fallbacks','invalid_actions','truncated'))
                total_evals+=len(raw); rows_all+=raw
                normal=normal and all(r['termination_reason']=='army_defeated' for r in raw)
                for group,summary in evidence['summary'].items():
                    if policy=='deterministic' and group.startswith('dummy/'):
                        dummy_ok=dummy_ok and summary['win_rate']>=.98 and summary['mean_steps']<=25
                    if not group.startswith('equal/'):
                        continue
                    selected=[r for r in raw if r['group']==group]
                    differences=[]
                    for row in selected:
                        base=teacher_by_seed[row['seed']]
                        assert row['initial_obs_sha256']==base['initial_obs_sha256'][side]
                        differences.append(int(row['win'])-int(base['winner']==side))
                    values=np.array(differences)
                    draws=np.random.default_rng(301).integers(len(values),size=(5000,len(values)))
                    interval=np.quantile(values[draws].mean(1),(.025,.975))
                    teacher_rate=np.mean([teacher_by_seed[r['seed']]['winner']==side for r in selected])
                    paired_results[policy][f'{group}/{side}']=dict(student=summary['win_rate'],teacher=float(teacher_rate),
                        delta=float(values.mean()),lower95=float(interval[0]),upper95=float(interval[1]))
        equal_ok=all(v['delta']>=-.10 for v in paired_results['deterministic'].values())
        results[str(seed)]=dict(test=test,initial_validation=learning['initial_validation'],
            final_validation=learning['history'][-1]['validation'],comparisons=paired_results,
            dummy_ok=dummy_ok,normal=normal,continue_basics=tests_pass and dummy_ok and equal_ok and normal,
            changed_parameters=changed)
    assert total_evals==1280
    result=dict(status='complete',datasets=dataset_counts,split_overlap=overlap,models=results,
        evaluated_battles=total_evals,continue_basics=all(r['continue_basics'] for r in results.values()),
        published=False,stage_promoted=False)
    write_json(root/'verification.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--snapshot',action='store_true')
    args=parser.parse_args()
    if args.snapshot:
        target=args.run_dir/'sources_sha256.json'
        assert not target.exists()
        write_json(target,{str(p):sha256(p) for p in sources()})
    else:
        verify(args.run_dir)
