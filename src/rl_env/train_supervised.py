"""From-scratch Rule-AI behavior cloning with native-command replay verification.

Teacher commands are capture-only metadata, never policy inputs. The first
curriculum covers narrow walking peasants/swordsmen without heroes or spells.
"""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import gzip
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from candidate_policy import CandidateActorCriticPolicy
from train_curriculum import BattleBatchMaskablePPO, EXE, engine, evaluate, sha256, write_json
from vt2_observation import OBS_DIM, MAX_ACTIONS, encode_observation, action_masks

RL = Path(__file__).resolve().parent
TEACHER_EXE = EXE.with_name('fheroes2_teacher.exe')


def scenes(seed_start, per_group):
    result = []
    for group_index, (stage, monster) in enumerate((s,m) for s in ('equal','advantage','dummy') for m in (1,6)):
        for i in range(per_group):
            count = (8,12,20,28,40)[i % 5]
            a, d = count, count
            if stage == 'advantage':
                if i % 2:
                    a = round(count*1.25)
                else:
                    d = round(count*1.25)
            result.append(dict(seed=seed_start+group_index*10000+i, dummy=stage=='dummy',
                attacker=[dict(monster=monster,count=a)], defender=[dict(monster=monster,count=d)],
                group=f"{stage}/{'peasant' if monster==1 else 'swordsman'}"))
    return result


def teacher_index(state):
    commands = state['teacher_commands']
    if len(commands) != 1:
        raise ValueError(f'Basic teacher must emit exactly one command: {commands}')
    command = commands[0]
    kind, args = command['type'], command['parameters']
    uid = state['current_unit_uid']
    if kind == 8 and args == [uid]:
        action = dict(type='SKIP')
    elif kind == 0 and len(args)==2 and args[0]==uid:
        action = dict(type='MOVE',target_cell=args[1])
    elif kind == 1 and len(args)==5 and args[0]==uid:
        # Narrow melee units have one target cell and attack vector per destination.
        assert all(u['monster_id'] in (1,6) and not u['is_wide'] for u in state['units'])
        action = dict(type='ATTACK',target_uid=args[1],move_cell=args[2])
    else:
        raise ValueError(f'Unsupported teacher command, do not silently relabel: {command}')
    matches = [i for i,a in enumerate(state['valid_actions']) if a==action]
    if len(matches) != 1:
        raise ValueError(f'Teacher command is not represented exactly once: {action}; {matches}')
    return matches[0]


def fingerprint(state):
    # Includes raw physical state, so normalization/clipping cannot hide a replay mismatch.
    keys = ('units','board_cells','valid_actions','action_features','current_unit_uid',
            'turn_number','turn_order','battle_over','winner_side','battle_result','termination_reason')
    payload = {k:state.get(k) for k in keys}
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()+encode_observation(state).tobytes()).hexdigest()


def collect(bank, directory, name, network, capture=True):
    scene_file = directory/f'{name}_scenarios.json'
    write_json(scene_file,bank)
    contexts, candidates, labels, counts, episodes, sides = [], [], [], [], [], []
    metadata, traces = [], []
    with gzip.open(directory/f'{name}_states.jsonl.gz','wt',encoding='utf-8') as raw, engine(
            scene_file,'observer',diagnostics=True,executable=TEACHER_EXE,teacher=True) as base:
        for episode, scene in enumerate(bank):
            base._close_client()
            assert base._accept_client()
            state = base._receive_state()
            trace, action_types, side_types, first_hash = [], Counter(), {'attacker':Counter(),'defender':Counter()}, {}
            for step in range(2000):
                assert state is not None and not state['battle_over']
                index = teacher_index(state)
                action = state['valid_actions'][index]
                obs = encode_observation(state)
                assert action_masks(state)[index] and np.isfinite(obs).all()
                trace.append(dict(hash=fingerprint(state),action=action))
                action_types[action['type']] += 1
                side_types[state['perspective_side']][action['type']] += 1
                first_hash.setdefault(state['perspective_side'],hashlib.sha256(obs.tobytes()).hexdigest())
                raw.write(json.dumps(dict(episode=episode,seed=scene['seed'],step=step,state=state,label=index))+'\n')
                if capture:
                    with torch.no_grad():
                        context, rows = network.features(torch.from_numpy(obs[None]))
                    n = len(state['valid_actions'])
                    contexts.append(context[0].numpy().copy())
                    candidates.append(rows[0,:n].numpy().copy())
                    labels.append(index); counts.append(n); episodes.append(episode)
                    sides.append(state['perspective_side']=='attacker')
                state = base._receive_state()
                assert state is not None, 'Teacher disconnected before terminal'
                assert state['last_action_feedback'].get('status')=='executed', state['last_action_feedback']
                if state['battle_over']:
                    break
            else:
                raise RuntimeError(f'Teacher timed out: {scene}')
            assert state['termination_reason']=='army_defeated', state['termination_reason']
            trace.append(dict(hash=fingerprint(state),winner=state['winner_side']))
            traces.append(trace)
            metadata.append(dict(episode=episode,seed=scene['seed'],group=scene['group'],
                winner=state['winner_side'],actions=dict(action_types),steps=step+1,
                actions_by_side={s:dict(c) for s,c in side_types.items()},initial_obs_sha256=first_hash))
            if (episode+1)%64==0:
                print(f'collect {name}: {episode+1}/{len(bank)}',flush=True)
    write_json(directory/f'{name}_episodes.json',metadata)
    if capture:
        max_count = max(counts)
        padded = np.zeros((len(labels),max_count,68),dtype=np.float32)
        for i, rows in enumerate(candidates):
            padded[i,:len(rows)] = rows
        data = dict(context=np.array(contexts),rows=padded,label=np.array(labels,dtype=np.int64),
                    count=np.array(counts),episode=np.array(episodes),side=np.array(sides))
        np.savez_compressed(directory/f'{name}.npz',**data)
    else:
        data = None
    return data, metadata, traces


def replay(bank, traces, directory):
    scene_file=directory/'replay_scenarios.json'
    write_json(scene_file,bank)
    checked=0
    with engine(scene_file,'both',diagnostics=True,executable=TEACHER_EXE) as base:
        for scene,trace in zip(bank,traces,strict=True):
            base._close_client(); assert base._accept_client()
            state=base._receive_state()
            for expected in trace:
                assert state is not None and fingerprint(state)==expected['hash'], (scene,checked,'replay state mismatch')
                if 'action' in expected:
                    state=base._send_and_recv(expected['action'])
                    assert state['last_action_feedback'].get('status')=='executed'
                    checked+=1
                else:
                    assert state['battle_over'] and state['winner_side']==expected['winner']
    return checked


def verify_native(bank,traces,directory):
    # Confirm that capture/planning instrumentation has not changed the native game.
    path=directory/'native_scenarios.json'; write_json(path,bank)
    checked=0
    with engine(path,'observer',diagnostics=True) as base:
        for scene,trace in zip(bank,traces,strict=True):
            base._close_client(); assert base._accept_client()
            for expected in trace:
                state=base._receive_state()
                assert state is not None and fingerprint(state)==expected['hash'],(scene,checked,'native mismatch')
                checked+=1
    return checked


class SpacesOnly(gym.Env):
    observation_space=gym.spaces.Box(-1,1,shape=(OBS_DIM,),dtype=np.float32)
    action_space=gym.spaces.Discrete(MAX_ACTIONS)


def fresh(seed):
    return BattleBatchMaskablePPO(CandidateActorCriticPolicy,SpacesOnly(),seed=seed,
        learning_rate=3e-4,n_steps=1024,batch_size=128,n_epochs=6,
        battles_per_update=64,device='cpu',verbose=0)


def tensors(data):
    return {k:torch.from_numpy(v) for k,v in data.items()}


def logits(policy,data,index):
    network=policy.mlp_extractor
    rows=data['rows'][index]
    latent=network.context_net(data['context'][index])[:,None,:].expand(-1,rows.shape[1],-1)
    scores=network.scorer(torch.cat([latent,rows],dim=2)).squeeze(-1)
    mask=torch.arange(rows.shape[1])[None,:]<data['count'][index,None]
    return scores.masked_fill(~mask,-1e8)


def accuracy(policy,data):
    predictions=[]
    with torch.no_grad():
        for batch in torch.arange(len(data['label'])).split(256):
            predictions.append(logits(policy,data,batch).argmax(1))
    prediction=torch.cat(predictions)
    correct=prediction==data['label']
    ids=torch.arange(len(prediction))
    target_type=data['rows'][ids,data['label'],1:7].argmax(1)
    pred_type=data['rows'][ids,prediction,1:7].argmax(1)
    return dict(exact=float(correct.float().mean()),type=float((pred_type==target_type).float().mean()),
        per_type={name:dict(count=int((target_type==i).sum()),
            exact=float(correct[target_type==i].float().mean())) for i,name in enumerate(('SKIP','MOVE','ATTACK'))
            if (target_type==i).any()})


def train(train_data, validation_data, directory, seed, epochs):
    model=fresh(seed)
    model.save(directory/'random_initial.zip')
    train_data, validation_data=tensors(train_data),tensors(validation_data)
    initial=accuracy(model.policy,validation_data)
    critic={n:p.detach().clone() for n,p in model.policy.named_parameters() if 'critic' in n or n.startswith('value_net')}
    # Fresh Adam for supervised actor only. PPO starts later with a fresh optimizer too.
    actor=list(model.policy.mlp_extractor.context_net.parameters())+list(model.policy.mlp_extractor.scorer.parameters())
    optimizer=torch.optim.Adam(actor,lr=3e-4)
    writer=SummaryWriter(str(directory/'tensorboard'))
    history=[]
    try:
        for epoch in range(epochs):
            losses=[]
            for batch in torch.randperm(len(train_data['label'])).split(128):
                loss=torch.nn.functional.cross_entropy(logits(model.policy,train_data,batch),train_data['label'][batch])
                optimizer.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(actor,1)
                optimizer.step(); losses.append(float(loss.detach()))
            metrics=dict(epoch=epoch+1,loss=float(np.mean(losses)),validation=accuracy(model.policy,validation_data))
            history.append(metrics)
            writer.add_scalar('监督学习/交叉熵',metrics['loss'],epoch+1)
            writer.add_scalar('监督学习/验证动作准确率',metrics['validation']['exact'],epoch+1)
            writer.add_scalar('监督学习/验证动作类型准确率',metrics['validation']['type'],epoch+1)
            if (epoch+1)%5==0:
                print(f'seed{seed}: {json.dumps(metrics)}',flush=True)
        assert all(torch.equal(p,critic[n]) for n,p in model.policy.named_parameters() if n in critic)
        model.save(directory/'supervised_final.zip')
        write_json(directory/'learning.json',dict(seed=seed,epochs=epochs,initial_validation=initial,history=history,
            inherited_weights=False,critic_trained=False,ppo_updates=0))
        return model
    finally:
        writer.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--preflight-only',action='store_true')
    args=parser.parse_args()
    root=args.run_dir.resolve(); root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    frozen=[EXE,RL/'ppo_fheroes2_baseline_v001.zip',RL/'ppo_fheroes2_baseline_v002.zip']
    hashes={str(p):sha256(p) for p in frozen}
    manifest=dict(status='running',started=datetime.now().isoformat(),route='supervised_from_random',
        official_inputs_sha256=hashes,teacher_exe_sha256=sha256(TEACHER_EXE),training_seeds=[301,302],
        policy='CandidateActorCriticPolicy',epochs=40,training_per_group=128,validation_per_group=32,
        test_per_group=32,evaluation_per_group=32,critic_trained=False,published=False,stage_promoted=False)
    write_json(root/'manifest.json',manifest)
    try:
        feature_network=fresh(300).policy.mlp_extractor
        audit_bank=scenes(81000000,2)
        _,audit_rows,traces=collect(audit_bank,root,'preflight',feature_network,capture=False)
        manifest['preflight_replayed_actions']=replay(audit_bank,traces,root)
        manifest['preflight_native_states']=verify_native(audit_bank,traces,root)
        manifest['preflight_battles']=len(audit_rows)
        write_json(root/'manifest.json',manifest)
        if args.preflight_only:
            manifest['status']='preflight_complete'
            return
        train_bank=scenes(82000000,128); validation_bank=scenes(83000000,32); test_bank=scenes(84000000,32)
        assert not ({s['seed'] for s in train_bank}&{s['seed'] for s in validation_bank+test_bank})
        train_data,teacher_train,_=collect(train_bank,root,'train',feature_network)
        val_data,teacher_val,_=collect(validation_bank,root,'validation',feature_network)
        test_data,teacher_test,_=collect(test_bank,root,'test',feature_network)
        manifest['dataset_states']={name:len(d['label']) for name,d in (('train',train_data),('validation',val_data),('test',test_data))}
        manifest['models']={}
        _, teacher_evaluation, _ = collect(scenes(85000000,32),root,'teacher_evaluation',feature_network,capture=False)
        write_json(root/'manifest.json',manifest)
        for seed in (301,302):
            directory=root/f'seed{seed}'; directory.mkdir()
            model=train(train_data,val_data,directory,seed,40)
            result=dict(test=accuracy(model.policy,tensors(test_data)),evaluation={})
            # Test set is first read after fixed final epoch, never for checkpoint selection.
            for policy in ('deterministic','sampled'):
                result['evaluation'][policy]={}
                for side in ('attacker','defender'):
                    bank=[s for s in scenes(85000000,32) if side=='defender' or not s['dummy']]
                    result['evaluation'][policy][side]=evaluate(model,bank,directory,f'{policy}_{side}',
                        policy=policy,agent_side=side,diagnostics=True,max_steps=2000)['summary']
            result['checkpoint_sha256']=sha256(directory/'supervised_final.zip')
            # Deployment and cached-feature training must produce exactly the same scores.
            saved=BattleBatchMaskablePPO.load(directory/'supervised_final.zip',device='cpu')
            with gzip.open(root/'test_states.jsonl.gz','rt',encoding='utf-8') as stream:
                row=json.loads(next(stream)); state=row['state']
            with torch.no_grad():
                deployed=saved.policy.get_distribution(torch.from_numpy(encode_observation(state)[None]),
                    action_masks=action_masks(state)[None]).distribution.probs[0]
                cached=logits(saved.policy,tensors(test_data),torch.tensor([0])).softmax(1)[0]
                assert torch.allclose(deployed[:len(cached)],cached,atol=1e-6)
            result['deployment_feature_equivalence']=True
            manifest['models'][str(seed)]=result
            write_json(root/'manifest.json',manifest)
        manifest['status']='complete'
    except BaseException as error:
        manifest.update(status='failed',error=repr(error))
        raise
    finally:
        manifest.update(finished=datetime.now().isoformat(),official_inputs_unchanged=hashes=={str(p):sha256(p) for p in frozen})
        write_json(root/'manifest.json',manifest)
        assert manifest['official_inputs_unchanged']


if __name__=='__main__':
    main()
