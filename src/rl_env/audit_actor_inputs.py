"""Read-only actor wiring/collision audit on saved real transitions; no labels."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from candidate_policy import TimingCandidateNetworks
from train_curriculum import BattleBatchMaskablePPO, sha256, write_json
from vt2_observation import (GLOBAL_OFFSET, MAX_UNITS, UNIT_FEATURES,
                            action_masks, encode_observation)


def digest(context, rows):
    return hashlib.sha256(context.tobytes() + rows.tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--traces', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    checkpoint_hash = sha256(args.checkpoint)
    model = BattleBatchMaskablePPO.load(args.checkpoint, device='cpu')
    net = model.policy.mlp_extractor
    timing = TimingCandidateNetworks()
    counts, seen, input_files = Counter(), {}, []
    placement_rows, probes = [], []
    flag_values = {k: Counter() for k in ('retaliation_allowed', 'has_moved', 'has_attacked')}
    for file in sorted(args.traces.glob('*_transitions.jsonl')):
        probed = False
        input_files.append(dict(path=str(file.resolve()), sha256=sha256(file)))
        with file.open(encoding='utf-8') as stream:
            for line in stream:
                record = json.loads(line)
                if 'state' not in record:
                    counts['terminal_records'] += 1
                    continue
                state = record['state']
                counts['states'] += 1
                obs = encode_observation(state)
                mask = action_masks(state)
                tensor = torch.as_tensor(obs[None])
                units = tensor[:, :GLOBAL_OFFSET].reshape(1, MAX_UNITS, UNIT_FEATURES)
                for slot, unit in enumerate(state['units']):
                    for name, index in (('retaliation_allowed', 27), ('has_moved', 28), ('has_attacked', 29)):
                        assert units[0, slot, index].item() == bool(unit[name])
                        flag_values[name][str(bool(unit[name]))] += 1
                with torch.no_grad():
                    context, rows = net.features(tensor)
                    logits = net.forward_actor(tensor)[0].numpy()
                    probs = model.policy.get_distribution(tensor, action_masks=mask).distribution.probs[0].numpy()
                assert np.isclose(probs.sum(), 1) and not probs[~mask].any()
                legal = len(state['valid_actions'])
                c, r = context[0].numpy(), rows[0, :legal].numpy()
                facts = (tuple(state['turn_order']), tuple((u['uid'], u['retaliation_allowed'],
                         u['has_moved'], u['has_attacked']) for u in state['units']))
                key = digest(c, r)
                if key in seen:
                    counts['repeated_actor_inputs'] += 1
                    counts['same_input_different_audited_facts'] += seen[key] != facts
                else:
                    seen[key] = facts
                indices = [i for i, a in enumerate(state['valid_actions']) if a['type'] == 'ATTACK']
                if indices:
                    counts['contact_states'] += 1
                    counts['contact_argmax_attack'] += state['valid_actions'][int(probs.argmax())]['type'] == 'ATTACK'
                if len(indices) > 1:
                    features = [state['action_features'][i] for i in indices]
                    estimates = {(a.get('expected_damage', 0), a.get('expected_retaliation', 0),
                                  a.get('expected_kills', 0)) for a in features}
                    distinct_rows = len({r[i].tobytes() for i in indices})
                    counts['multi_attack_states'] += 1
                    counts['multi_attack_same_immediate_estimates'] += len(estimates) == 1
                    counts['multi_attack_all_rows_distinct'] += distinct_rows == len(indices)
                    placement_rows.append(dict(file=file.name, seed=record['seed'], step=record['step'],
                        attacks=len(indices), distinct_rows=distinct_rows, estimate_groups=len(estimates),
                        attack_logit_range=float(np.ptp(logits[indices])),
                        attack_mass=float(probs[indices].sum())))
                if not probed:
                    # Synthetic tensor perturbations test wiring only. They are
                    # not engine-valid states or evidence that an action wins.
                    for index, name in ((27, 'retaliation_allowed'), (28, 'has_moved'), (29, 'has_attacked'), (94, 'turn_order_rank')):
                        changed = tensor.clone()
                        changed_units = changed[:, :GLOBAL_OFFSET].reshape(1, MAX_UNITS, UNIT_FEATURES)
                        enemy = (units[:, :, 2] < 0) & (units[:, :, 1] > 0)
                        changed_units[:, :, index][enemy] = 1 - changed_units[:, :, index][enemy]
                        with torch.no_grad():
                            pc, pr = net.features(changed)
                            tc, tr = timing.features(tensor)
                            qc, qr = timing.features(changed)
                        base_changes = int(torch.count_nonzero(pc != context) + torch.count_nonzero(pr != rows))
                        timing_changes = int(torch.count_nonzero(tc != qc) + torch.count_nonzero(tr != qr))
                        assert (base_changes > 0) == (index != 94)
                        assert timing_changes > 0
                        probes.append(dict(file=file.name, feature=name, base_input_changes=base_changes,
                                           timing_input_changes=timing_changes))
                    probed = True
    assert counts['states'] > 0 and counts['multi_attack_states'] > 0
    assert sha256(args.checkpoint) == checkpoint_hash
    for item in input_files:
        assert sha256(Path(item['path'])) == item['sha256']
    result = dict(status='complete', weights_updated=False, checkpoint_sha256=checkpoint_hash,
        files=input_files, counts=dict(counts), unit_flag_values={k: dict(v) for k, v in flag_values.items()},
        wiring_probes=probes, unique_actor_inputs=len(seen),
        mean_multi_attack_logit_range=float(np.mean([r['attack_logit_range'] for r in placement_rows])),
        limitations=['Saved development swordsman trajectories only; no new outcomes or causal labels.',
                     'Exact input collisions only; absence does not establish sufficient representation.',
                     'Tensor perturbations test feature routing, not engine-valid counterfactual outcomes.'])
    write_json(args.run_dir / 'summary.json', result)
    write_json(args.run_dir / 'attack_placement_rows.json', placement_rows)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
