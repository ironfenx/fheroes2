"""Rare mechanical states must survive balanced sampling without evaluation data."""
import numpy as np
import torch

from contact_pretrain import sample_contact_batch, contact_value_groups, contact_soft_value_loss


def main():
    contacts = np.arange(1000)
    better_skip, better_attack = contacts[:3], contacts[3:]
    balanced = sample_contact_batch(np.random.default_rng(43), contacts, better_skip, better_attack, True)
    assert len(balanced) == 64 and np.isin(balanced, contacts).all()
    assert np.isin(balanced, better_skip).sum() == 32
    assert np.isin(balanced, better_attack).sum() == 32
    natural = sample_contact_batch(np.random.default_rng(43), contacts, better_skip, better_attack)
    assert np.array_equal(natural, np.random.default_rng(43).choice(contacts, 64))
    try:
        sample_contact_batch(np.random.default_rng(43), contacts, [], better_attack, True)
    except ValueError:
        pass
    else:
        raise AssertionError("An empty rare-state group silently disabled balanced sampling")
    indices = np.array([1, 2, 3, 4])
    skip, attack = np.array([1., .8, .2, .5, .4]), np.array([0., .2, .8, .5, .4000001])
    strict_skip, strict_attack, tied = contact_value_groups(indices, skip, attack, True)
    assert np.array_equal(strict_skip, [1]) and np.array_equal(strict_attack, [2])
    assert np.array_equal(tied, [3, 4])
    assert np.array_equal(contact_value_groups(indices, skip, attack)[1], [2, 3, 4])
    assert sorted(np.concatenate([strict_skip, strict_attack, tied])) == list(indices)
    logits = torch.tensor([[-8., 0., 0., 2., -100.]], requires_grad=True)
    skip_mask = torch.tensor([[True, False, False, False, False]])
    attack_mask = torch.tensor([[False, True, True, False, False]])
    skip_value, attack_value = torch.tensor([.9]), torch.tensor([.3])
    soft_loss = contact_soft_value_loss(torch.distributions.Categorical(logits=logits).logits,
                                       skip_mask, attack_mask, skip_value, attack_value)
    soft_loss.backward()
    corrective = logits.grad[0, 0].item()
    assert corrective < -.9, "Rare SKIP lost its corrective gradient"
    assert logits.grad[0, 3:].abs().max() < 1e-6, "MOVE or absent actions received a contact gradient"
    rare_probability = torch.softmax(torch.tensor([-8., np.log(2.)]), 0)[0]
    regret_gradient = -.6 * rare_probability * (1 - rare_probability)
    assert abs(corrective) > 100 * abs(regret_gradient)
    # Splitting one attack's probability among two equal placements changes no target.
    logits_single = torch.tensor([[-8., np.log(2.), 2.]], dtype=torch.float32)
    assert torch.allclose(soft_loss, contact_soft_value_loss(logits_single,
        torch.tensor([[True, False, False]]), torch.tensor([[False, True, False]]), skip_value, attack_value))
    attack_logits = torch.tensor([[0., -8.]], requires_grad=True)
    contact_soft_value_loss(attack_logits, torch.tensor([[True, False]]), torch.tensor([[False, True]]),
                            attack_value, skip_value).backward()
    assert attack_logits.grad[0, 1] < -.9
    # Family mass prefers attack, but the actual best individual action is SKIP.
    split = torch.tensor([[0., -.2, -.2, -2., -100.]], requires_grad=True)
    assert split.argmax(1).item() == 0
    assert split[0, 1:3].logsumexp(0) > split[0, 0]
    candidate_loss = contact_soft_value_loss(torch.distributions.Categorical(logits=split).logits,
        skip_mask, attack_mask, attack_value, skip_value, candidate_mode=True)
    candidate_loss.backward()
    assert split.grad[0, 0] > .5 and split.grad[0, 1] < -.5
    assert split.grad[0, 2:].abs().max() < 1e-6
    with torch.no_grad():
        split -= split.grad
    assert split.argmax(1).item() == 1, "Candidate target failed to correct the real argmax decision"
    rare = torch.tensor([[-8., 0., 0., 2., -100.]], requires_grad=True)
    contact_soft_value_loss(torch.distributions.Categorical(logits=rare).logits, skip_mask, attack_mask,
                            skip_value, attack_value, candidate_mode=True).backward()
    assert rare.grad[0, 0] < -.9 and rare.grad[0, 3:].abs().max() < 1e-6
    print("PASS: balanced training-only sampling, legacy RNG unchanged, empty group rejected, strict groups exclude retained ties")
    print("PASS: rare-choice soft gradients, both exchange directions, placement-count invariance, MOVE/absent gradients zero")
    print("PASS: best-candidate objective corrects actual argmax with split attack placements and low SKIP probability")


if __name__ == "__main__":
    main()
