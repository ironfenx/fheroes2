"""Finite from-scratch imitation of combat-validated reference teachers."""
from collections import Counter
from datetime import datetime
import gzip
import hashlib
import json

import numpy as np
import torch

import train_supervised_relu as repaired_training
from train_supervised import RL, EXE, fresh, scenes, tensors, logits, accuracy
from train_curriculum import BattleBatchMaskablePPO, engine, evaluate, heuristic_action, sha256, write_json
from vt2_observation import encode_observation, action_masks

ROOT=RL/'runs/supervised_20261019_reference_v1'


def teacher_action(state, dummy):
    actions=state['valid_actions']
    assert actions[0]==dict(type='SKIP')
    return heuristic_action(state) if dummy or any(a['type']=='ATTACK' for a in actions) else 0


def bank_for(seed, count, side):
    return [s for s in scenes(seed+(100000 if side=='defender' else 0),count)
            if side=='defender' or not s['dummy']]


def collect(seed, count, name, network):
    contexts, rows, labels, counts, episodes, sides=[],[],[],[],[],[]
    metadata=[]; types=Counter(); input_labels={}; conflicts=0
    with gzip.open(ROOT/f'{name}_states.jsonl.gz','wt',encoding='utf-8') as raw:
        for side in ('attacker','defender'):
            bank=bank_for(seed,count,side)
            scene_file=ROOT/f'{name}_{side}_scenarios.json'; write_json(scene_file,bank)
            with engine(scene_file,side,diagnostics=True) as base:
                for scene in bank:
                    state, info=base.reset()
                    assert not info['skipped_terminal_connections']
                    assert [u['monster_id'] for u in state['units']]==[t['monster'] for t in scene['attacker']+scene['defender']]
                    episode=len(metadata); action_types=Counter()
                    first_hash=hashlib.sha256(encode_observation(state).tobytes()).hexdigest()
                    initial=state.get('battle_initial_state',state)
                    layout=[{k:c[k] for k in ('index','blocked','is_moat','defense_condition','gate_passable')} for c in initial['board_cells']]
                    layout_hash=hashlib.sha256(json.dumps(layout,sort_keys=True).encode()).hexdigest()
                    for step in range(2000):
                        label=teacher_action(state,scene['dummy'])
                        obs=encode_observation(state); n=len(state['valid_actions'])
                        assert np.isfinite(obs).all() and action_masks(state)[label]
                        with torch.no_grad():
                            context, candidates=network.features(torch.from_numpy(obs[None]))
                        context=context[0].numpy().copy(); candidates=candidates[0,:n].numpy().copy()
                        key=hashlib.sha256(context.tobytes()+candidates.tobytes()).hexdigest()
                        if key in input_labels and input_labels[key]!=label: conflicts+=1
                        input_labels[key]=label
                        contexts.append(context); rows.append(candidates); labels.append(label); counts.append(n)
                        episodes.append(episode); sides.append(side=='attacker')
                        raw.write(json.dumps(dict(episode=episode,seed=scene['seed'],side=side,step=step,
                            teacher='heuristic' if scene['dummy'] else 'wait_attack',state=state,label=label))+'\n')
                        action=state['valid_actions'][label]; types[action['type']]+=1; action_types[action['type']]+=1
                        state, reward, done, truncated, info=base.step(action)
                        assert not truncated and not info['protocol_error'] and not info.get('invalid_action',False),info
                        assert info['last_action_feedback']['status']=='executed',info
                        if done: break
                    else: raise RuntimeError(f'Teacher timeout: {scene}')
                    assert state['termination_reason']=='army_defeated',state
                    metadata.append(dict(episode=episode,seed=scene['seed'],side=side,group=scene['group'],
                        winner=state['winner_side'],steps=step+1,actions=dict(action_types),
                        initial_obs_sha256=first_hash,layout_sha256=layout_hash))
                    if len(metadata)%64==0: print(f'{name}: {len(metadata)} battles',flush=True)
    padded=np.zeros((len(labels),max(counts),68),dtype=np.float32)
    for i,row in enumerate(rows): padded[i,:len(row)]=row
    data=dict(context=np.array(contexts),rows=padded,label=np.array(labels,dtype=np.int64),
              count=np.array(counts),episode=np.array(episodes),side=np.array(sides))
    np.savez_compressed(ROOT/f'{name}.npz',**data)
    write_json(ROOT/f'{name}_episodes.json',metadata)
    audit=dict(battles=len(metadata),states=len(labels),actions=dict(types),conflicting_inputs=conflicts)
    write_json(ROOT/f'{name}_audit.json',audit)
    assert conflicts==0,audit
    return data,audit


def main():
    torch.set_num_threads(1); ROOT.mkdir(exist_ok=False)
    frozen=[EXE,RL/'ppo_fheroes2_baseline_v001.zip',RL/'ppo_fheroes2_baseline_v002.zip']
    sources=[RL/p for p in ('train_reference_supervised.py','train_supervised_relu.py','train_supervised.py',
        'supervised_policy.py','candidate_policy.py','train_curriculum.py','vt2_observation.py',
        'runs/supervised_20261019_reference_protocol.md')]
    hashes={str(p):sha256(p) for p in frozen+sources}
    manifest=dict(status='running',started=datetime.now().isoformat(),inputs_sha256=hashes,
        datasets={},models={},evaluations={},inherited=False,ppo_updates=0,published=False,stage_promoted=False)
    write_json(ROOT/'manifest.json',manifest)
    try:
        network=fresh(310).policy.mlp_extractor
        train,manifest['datasets']['train']=collect(89000000,128,'train',network)
        validation,manifest['datasets']['validation']=collect(90000000,32,'validation',network)
        write_json(ROOT/'manifest.json',manifest)
        repaired_training.ROOT=ROOT  # Reuse the exact fixed 40-epoch trainer, changing only its output directory.
        models={}
        for seed in (311,312):
            model,record=repaired_training.train(seed,tensors(train),tensors(validation))
            models[str(seed)]=model; manifest['models'][str(seed)]=record
            write_json(ROOT/'manifest.json',manifest)
        test,manifest['datasets']['test']=collect(91000000,32,'test',network)
        for seed,model in models.items():
            manifest['models'][seed]['test']=accuracy(model.policy,tensors(test))
            saved=BattleBatchMaskablePPO.load(ROOT/f'seed{seed}/supervised_final.zip',device='cpu')
            with gzip.open(ROOT/'test_states.jsonl.gz','rt',encoding='utf-8') as stream:
                state=json.loads(next(stream))['state']
            with torch.no_grad():
                deployed=saved.policy.get_distribution(torch.from_numpy(encode_observation(state)[None]),
                    action_masks=action_masks(state)[None]).distribution.probs[0]
                cached=logits(saved.policy,tensors(test),torch.tensor([0])).softmax(1)[0]
                assert torch.allclose(deployed[:len(cached)],cached,atol=1e-6)
            manifest['models'][seed]['deployment_feature_equivalence']=True
        write_json(ROOT/'manifest.json',manifest)
        # Always assess actual combat, even if offline fitting falls short.
        for side in ('attacker','defender'):
            bank=bank_for(92000000,32,side)
            for dummy in (False,True):
                selected=[s for s in bank if s['dummy']==dummy]
                if selected:
                    evaluate(None,selected,ROOT,f'teacher_{side}_{dummy}',
                        policy='heuristic' if dummy else 'wait_attack',agent_side=side,diagnostics=True)
        models['official_v002']=BattleBatchMaskablePPO.load(frozen[2],device='cpu')
        for label,model in models.items():
            directory=ROOT/f'eval_{label}'; directory.mkdir()
            for policy in ('deterministic','sampled'):
                for side in ('attacker','defender'):
                    evaluate(model,bank_for(92000000,32,side),directory,f'{policy}_{side}',
                        policy=policy,agent_side=side,diagnostics=True)
            manifest['evaluations'][label]=640
            write_json(ROOT/'manifest.json',manifest)
        manifest['status']='complete'
    except BaseException as error:
        manifest.update(status='failed',error=repr(error)); raise
    finally:
        manifest.update(finished=datetime.now().isoformat(),inputs_unchanged=hashes=={str(p):sha256(p) for p in frozen+sources})
        write_json(ROOT/'manifest.json',manifest)
        assert manifest['inputs_unchanged']


if __name__=='__main__':
    main()
