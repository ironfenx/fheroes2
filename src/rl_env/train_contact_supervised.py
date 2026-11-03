"""From-scratch supervised contact timing, using verified reference labels."""
from datetime import datetime
import gzip
import json
import os

import torch

import train_reference_supervised as reference
import train_supervised_relu as repaired_training
import train_curriculum as curriculum
from contact_reference_teacher import contact_teacher_action
from train_supervised import RL, EXE, fresh, tensors, accuracy

ROOT=RL/'runs/supervised_20261019_contact_v1'


def collect(seed,count,name,network):
    data,audit=reference.collect(seed,count,name,network)
    # The reused collector's coarse teacher strings predate contact timing.
    # Correct provenance before any dataset consumer reads the completed file.
    path=ROOT/f'{name}_states.jsonl.gz'; corrected=ROOT/f'{name}_states_corrected.jsonl.gz'
    with gzip.open(path,'rt',encoding='utf-8') as src,gzip.open(corrected,'wt',encoding='utf-8') as dst:
        for line in src:
            row=json.loads(line)
            row['teacher']='heuristic' if row['teacher']=='heuristic' else 'contact'
            dst.write(json.dumps(row)+'\n')
    os.replace(corrected,path)
    return data,audit


def main():
    torch.set_num_threads(1); ROOT.mkdir(exist_ok=False)
    frozen=[EXE,RL/'ppo_fheroes2_baseline_v001.zip',RL/'ppo_fheroes2_baseline_v002.zip']
    sources=[RL/p for p in ('train_contact_supervised.py','contact_reference_teacher.py',
        'train_reference_supervised.py','train_supervised_relu.py','train_supervised.py','supervised_policy.py',
        'candidate_policy.py','melee_env.py','contact_duel.py','train_curriculum.py','vt2_observation.py',
        'runs/supervised_20261019_contact_protocol.md')]
    hashes={str(p):curriculum.sha256(p) for p in frozen+sources}
    manifest=dict(status='running',started=datetime.now().isoformat(),inputs_sha256=hashes,teacher='contact',
        datasets={},models={},evaluations={},inherited=False,ppo_updates=0,published=False,stage_promoted=False)
    curriculum.write_json(ROOT/'manifest.json',manifest)
    original=curriculum.heuristic_action
    reference.ROOT=ROOT; reference.teacher_action=contact_teacher_action
    repaired_training.ROOT=ROOT
    try:
        network=fresh(320).policy.mlp_extractor
        train,manifest['datasets']['train']=collect(94000000,128,'train',network)
        validation,manifest['datasets']['validation']=collect(95000000,32,'validation',network)
        curriculum.write_json(ROOT/'manifest.json',manifest)
        models={}
        for seed in (321,322):
            model,record=repaired_training.train(seed,tensors(train),tensors(validation))
            models[str(seed)]=model; manifest['models'][str(seed)]=record
            curriculum.write_json(ROOT/'manifest.json',manifest)
        test,manifest['datasets']['test']=collect(96000000,32,'test',network)
        for seed,model in models.items(): manifest['models'][seed]['test']=accuracy(model.policy,tensors(test))
        curriculum.write_json(ROOT/'manifest.json',manifest)
        curriculum.heuristic_action=contact_teacher_action
        for side in ('attacker','defender'):
            bank=reference.bank_for(97000000,32,side)
            for dummy in (False,True):
                selected=[s for s in bank if s['dummy']==dummy]
                if selected:
                    if dummy: curriculum.heuristic_action=original
                    else: curriculum.heuristic_action=contact_teacher_action
                    curriculum.evaluate(None,selected,ROOT,f'teacher_{side}_{dummy}',
                        policy='heuristic',agent_side=side,diagnostics=True)
        curriculum.heuristic_action=original
        models['official_v002']=curriculum.BattleBatchMaskablePPO.load(frozen[2],device='cpu')
        for label,model in models.items():
            directory=ROOT/f'eval_{label}'; directory.mkdir()
            for policy in ('deterministic','sampled'):
                for side in ('attacker','defender'):
                    curriculum.evaluate(model,reference.bank_for(97000000,32,side),directory,f'{policy}_{side}',
                        policy=policy,agent_side=side,diagnostics=True)
            manifest['evaluations'][label]=640
            curriculum.write_json(ROOT/'manifest.json',manifest)
        manifest['status']='complete'
    except BaseException as error:
        manifest.update(status='failed',error=repr(error)); raise
    finally:
        curriculum.heuristic_action=original
        manifest.update(finished=datetime.now().isoformat(),inputs_unchanged=hashes=={str(p):curriculum.sha256(p) for p in frozen+sources})
        curriculum.write_json(ROOT/'manifest.json',manifest)
        assert manifest['inputs_unchanged']


if __name__=='__main__':
    main()
