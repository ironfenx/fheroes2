"""Bounded engine verification before collecting contact-timing labels."""
from datetime import datetime

import train_curriculum as curriculum
from train_supervised import RL, EXE, scenes
from contact_reference_teacher import contact_teacher_action

ROOT=RL/'runs/supervised_20261019_contact_teacher_v1'


def main():
    ROOT.mkdir(exist_ok=False)
    frozen=[EXE,RL/'contact_reference_teacher.py',RL/'benchmark_contact_teacher.py']
    hashes={str(p):curriculum.sha256(p) for p in frozen}
    manifest=dict(status='running',started=datetime.now().isoformat(),inputs_sha256=hashes,results={},
        protocol='New 93000000 bank, 64/group equal+alternating advantage swordsmen, both sides; wait vs restricted DP; 512 total battles. No learner training.')
    curriculum.write_json(ROOT/'manifest.json',manifest)
    original=curriculum.heuristic_action
    try:
        for teacher in ('wait_attack','contact'):
            if teacher=='contact':
                curriculum.heuristic_action=contact_teacher_action
            manifest['results'][teacher]={}
            for side in ('attacker','defender'):
                bank=[s for s in scenes(93000000+(100000 if side=='defender' else 0),64)
                    if not s['dummy'] and s['attacker'][0]['monster']==6]
                result=curriculum.evaluate(None,bank,ROOT,f'{teacher}_{side}',
                    policy='heuristic' if teacher=='contact' else 'wait_attack',agent_side=side,diagnostics=True)
                manifest['results'][teacher][side]=result['summary']
                curriculum.write_json(ROOT/'manifest.json',manifest)
        manifest['status']='complete'
    except BaseException as error:
        manifest.update(status='failed',error=repr(error)); raise
    finally:
        curriculum.heuristic_action=original
        manifest.update(finished=datetime.now().isoformat(),inputs_unchanged=hashes=={str(p):curriculum.sha256(p) for p in frozen})
        curriculum.write_json(ROOT/'manifest.json',manifest)


if __name__=='__main__':
    main()
