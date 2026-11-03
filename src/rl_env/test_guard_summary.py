"""Verify guard counts against saved raw episodes without changing old evidence."""
from copy import deepcopy
import json

from train_curriculum import RL_DIR, sha256, summarize
from train_stage1 import validation_gate


def main():
    run = RL_DIR / 'runs/stage1_20261011_approach_v6_family_decode_guard_v1'
    paths = [run / 'final_experiment_summary.json', run / 'manifest.json']
    paths += [run / 'melee_stage1_o_win_guard_seed92' / f'validation_round1_{side}.json' for side in ('attacker', 'defender')]
    original = {path: sha256(path) for path in paths}
    results = {side: json.loads(paths[2+i].read_text(encoding='utf-8')) for i, side in enumerate(('attacker', 'defender'))}
    for data in results.values():
        data['summary'] = summarize(data['episodes'])
    assert sum(v['guard_losses'] for data in results.values() for v in data['summary'].values()) == 17
    assert results['defender']['summary']['equal/swordsman']['guard_losses'] == 11
    assert results['defender']['summary']['advantage/swordsman']['guard_losses'] == 6
    references = {side: {kind: json.loads((run / f'baseline_{side}_{kind}.json').read_text(encoding='utf-8'))
                        for kind in ('heuristic', 'wait_attack')} for side in results}
    accepted, details = validation_gate(results, references)
    manifest = json.loads(paths[1].read_text(encoding='utf-8'))
    recorded = next(rr for trial in manifest['trials'] if trial['seed'] == 92 for rr in trial['rounds'] if rr['round'] == 1)
    assert not accepted and details == recorded['gate_details']
    episode = deepcopy(results['defender']['episodes'][0])
    episode.update(turns=10, win=False, termination_reason='dummy_turn_guard')
    assert sum(v['guard_losses'] for v in summarize([episode]).values()) == 1
    episode.update(turns=2001, termination_reason='army_defeated')
    assert sum(v['guard_losses'] for v in summarize([episode]).values()) == 0
    episode.update(termination_reason='rule_no_deaths_guard', win=True)
    assert sum(v['guard_losses'] for v in summarize([episode]).values()) == 0
    assert all(sha256(path) == digest for path, digest in original.items())
    print('PASS: saved early guard losses 11+6=17, both engine guard reasons, ordinary long battle excluded, unchanged false gate and all original evidence hashes')


if __name__ == '__main__':
    main()
