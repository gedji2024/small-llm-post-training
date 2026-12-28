"""The hand-written losses are checked against exact calculations and library functions."""
import itertools
import math

import torch
import torch.nn.functional as F

from posttrain.losses import answer_logprobs, leave_one_out_advantage, reinforce_loss, sft_loss


def test_answer_logprobs_by_hand():
    logits = torch.log(torch.tensor([[[0.5, 0.25, 0.25], [0.1, 0.8, 0.1], [0.3, 0.3, 0.4]]]))
    got = answer_logprobs(logits, torch.tensor([[0, 1, 2]]), torch.tensor([[1, 1, 0]]))  # last token is padding
    assert math.isclose(got.item(), math.log(0.5 * 0.8), rel_tol=1e-5)


def test_sft_loss_equals_pytorch_cross_entropy():
    torch.manual_seed(0)
    logits, answers = torch.randn(3, 5, 11), torch.randint(11, (3, 5))
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0], [1, 1, 1, 0, 0]])
    ours = sft_loss(answer_logprobs(logits, answers, mask), mask)
    library = F.cross_entropy(logits.reshape(-1, 11), answers.masked_fill(mask == 0, -100).reshape(-1))
    assert torch.isclose(ours, library)


def test_leave_one_out_advantage_by_hand():
    got = leave_one_out_advantage(torch.tensor([[1.0, 0.0, 0.0, 1.0], [0.1, 0.1, 0.1, 0.1]]))
    assert torch.allclose(got, torch.tensor([[2 / 3, -2 / 3, -2 / 3, 2 / 3], [0, 0, 0, 0]]), atol=1e-6)


def test_reinforce_gradient_is_exactly_unbiased():
    """Average our gradient over every possible draw of 3 answers: it must equal the true policy gradient."""
    theta = torch.tensor([0.3, -0.5, 0.9, 0.0], dtype=torch.double, requires_grad=True)
    reward = torch.tensor([0.0, 1.0, 0.1, 1.0], dtype=torch.double)
    p = theta.softmax(0)
    true_grad, = torch.autograd.grad(-(p * reward).sum(), theta)  # minus the expected reward

    expected_loss = torch.zeros((), dtype=torch.double)
    for draw in itertools.product(range(4), repeat=3):
        k = torch.tensor(draw)
        advantage = leave_one_out_advantage(reward[k].view(1, -1)).flatten()
        loss = reinforce_loss(theta.log_softmax(0)[k], advantage, n_samples=3)
        expected_loss = expected_loss + p[k].prod().detach() * loss
    got, = torch.autograd.grad(expected_loss, theta)
    assert torch.allclose(got, true_grad, atol=1e-12)
