"""Supervised-only reference: restricted exchange timing, verified in the engine.

The DP models a narrow two-swordsman duel, not the full battle rules. It is
never called by the learned policy or the ordinary runtime action mask.
"""
from types import SimpleNamespace

from contact_duel import swordsman_action_values
from melee_env import MeleeTrainingEnv
from train_reference_supervised import teacher_action


def contact_teacher_action(state, dummy=False):
    index=teacher_action(state,dummy)
    if dummy:
        return index
    hp=MeleeTrainingEnv._exchange_hp(SimpleNamespace(agent_side=state['perspective_side']),state)
    if hp is not None:
        attack,skip=swordsman_action_values()[:,hp[0],hp[1]]
        if skip>attack+1e-10:
            return 0
    return index


def self_check():
    # Both stacks at 6 HP: waiting permits one enemy hit and our retaliation;
    # attacking permits enemy retaliation followed by its active attack.
    state=dict(battle_over=False,is_siege=False,current_unit_uid=1,perspective_side='defender',
        valid_actions=[dict(type='SKIP'),dict(type='ATTACK',target_uid=2,move_cell=-1)],
        action_features=[dict(type='SKIP'),dict(type='ATTACK',expected_damage=4,expected_retaliation=4)],
        units=[dict(uid=i,side=s,hp_total=6,monster_id=6,speed=4,attack=7,defense=9,
            morale=0,luck=0,retaliation_allowed=True) for i,s in ((1,'defender'),(2,'attacker'))])
    assert teacher_action(state,False)==1
    assert contact_teacher_action(state)==0
    assert contact_teacher_action(state,True)==1
    state['units'][1]['retaliation_allowed']=False
    assert contact_teacher_action(state)==1


if __name__=='__main__':
    self_check()
    print('PASS: restricted contact teacher, dummy isolation and retaliation guard')
