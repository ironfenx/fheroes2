"""Benchmark existing transparent action references before using their labels."""
from pathlib import Path
from datetime import datetime
from train_supervised import RL, scenes
from train_curriculum import EXE, evaluate, sha256, write_json

ROOT=RL/'runs/supervised_20261019_teacher_benchmark_v1'


def main():
    ROOT.mkdir(exist_ok=False)
    manifest=dict(status='running',started=datetime.now().isoformat(),executable_sha256=sha256(EXE),results={})
    write_json(ROOT/'manifest.json',manifest)
    try:
        for policy in ('heuristic','wait_attack'):
            manifest['results'][policy]={}
            for side in ('attacker','defender'):
                bank=[s for s in scenes(88000000,32) if (side=='defender' or not s['dummy']) and (policy!='wait_attack' or not s['dummy'])]
                result=evaluate(None,bank,ROOT,f'{policy}_{side}',policy=policy,agent_side=side,diagnostics=True)
                manifest['results'][policy][side]=result['summary']
                write_json(ROOT/'manifest.json',manifest)
        manifest['status']='complete'
    except BaseException as error:
        manifest.update(status='failed',error=repr(error)); raise
    finally:
        manifest['finished']=datetime.now().isoformat()
        manifest['inputs_unchanged']=sha256(EXE)==manifest['executable_sha256']
        write_json(ROOT/'manifest.json',manifest)


if __name__=='__main__':
    main()
