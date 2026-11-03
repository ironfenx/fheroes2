"""Reject missing/ambiguous/unsupported labels; masks must exclude padded actions."""
import torch
from train_supervised import teacher_index, fresh, logits
from supervised_policy import SupervisedCandidateNetworks


def main():
    state=dict(current_unit_uid=1,units=[dict(monster_id=6,is_wide=False)],
        valid_actions=[dict(type='SKIP'),dict(type='MOVE',target_cell=8),dict(type='ATTACK',target_uid=2,move_cell=-1)])
    for command,index in ((dict(type=8,parameters=[1]),0),(dict(type=0,parameters=[1,8]),1),
                          (dict(type=1,parameters=[1,2,-1,9,4]),2)):
        state['teacher_commands']=[command]
        assert teacher_index(state)==index
    for commands in ([],[dict(type=0,parameters=[1,99])],[dict(type=2,parameters=[1,9])]):
        state['teacher_commands']=commands
        try:
            teacher_index(state)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid label was accepted')
    model=fresh(301)
    data=dict(context=torch.zeros(2,117),rows=torch.zeros(2,8,68),count=torch.tensor([1,3]))
    scores=logits(model.policy,data,torch.arange(2))
    assert scores[0].argmax()==0 and (scores[0,1:]==-1e8).all() and (scores[1,3:]==-1e8).all()
    repaired=SupervisedCandidateNetworks()
    assert isinstance(repaired.scorer[1],torch.nn.ReLU) and isinstance(repaired.scorer[3],torch.nn.ReLU)
    assert repaired.scorer[0].in_features==100 and repaired.scorer[2].out_features==32
    print('Supervised label rejection and candidate mask checks passed.')


if __name__=='__main__':
    main()
