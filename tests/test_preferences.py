"""The hand-written DPO is checked against pencil-and-paper values, then against TRL on whole training runs."""
import copy
import math

import pytest
import torch
from peft import LoraConfig, get_peft_model

from posttrain import preferences
from posttrain.incidents import make_split
from posttrain.losses import dpo_loss

# TRL tokenizes prompt + answer as one text, so this word-level vocabulary needs the space between them.
PAIRS = [{"prompt": p + " ", "chosen": c, "rejected": r} for p, c, r in [
    ("a b c d", "e f", "g"), ("h i", "j", "k l m"), ("b b n", "c", "d"), ("m a", "n n n", "a"), ("c", "d e", "e d")]]


def lora(tiny):
    torch.manual_seed(1)
    model = get_peft_model(copy.deepcopy(tiny[0]), LoraConfig(r=4, lora_alpha=8, task_type="CAUSAL_LM",
                                                              target_modules=["q_proj", "v_proj"]))
    for name, p in model.named_parameters():  # as after SFT: the adapter is not zero
        if "lora_B" in name:
            torch.nn.init.normal_(p, std=0.05)
    return model


def weights(model):
    return torch.cat([p.detach().flatten() for n, p in model.named_parameters() if "lora_" in n])


def test_dpo_loss_by_hand():
    t = torch.tensor
    assert math.isclose(dpo_loss(t([-3.0]), t([-5.0]), t([-3.0]), t([-5.0]), 0.1).item(), math.log(2), rel_tol=1e-6)
    got = dpo_loss(t([-1.0]), t([-6.0]), t([-3.0]), t([-5.0]), 0.5)  # margin = 2 - (-1) = 3
    assert math.isclose(got.item(), math.log(1 + math.exp(-1.5)), rel_tol=1e-6)


def test_dpo_gradient_pushes_chosen_up_and_rejected_down():
    c, r = torch.tensor([-2.0], requires_grad=True), torch.tensor([-2.0], requires_grad=True)
    dpo_loss(c, r, torch.tensor([-2.0]), torch.tensor([-2.0]), 0.2).backward()
    assert math.isclose(c.grad.item(), -0.1, rel_tol=1e-6) and math.isclose(r.grad.item(), 0.1, rel_tol=1e-6)


@pytest.mark.parametrize("beta", [0.1, 1.0])
def test_dpo_by_hand_equals_trl_over_a_whole_run(tiny, beta):
    """Same batches, 6 epochs: same loss at every step and same LoRA weights at the end."""
    ours, theirs = lora(tiny), lora(tiny)
    start = weights(ours).clone()
    kw = dict(lr=3e-3, beta=beta, epochs=6, seed=0, batch_size=4, chunk=2)
    a = preferences.train_dpo_by_hand(ours, tiny[1], PAIRS, **kw)
    b = preferences.train_dpo_trl(theirs, tiny[1], PAIRS, **kw)
    assert a["steps"] == b["steps"] == 7
    assert a["loss"] == pytest.approx(b["loss"], abs=2e-4)
    assert (weights(ours) - start).abs().max() > 1e-2  # it did move
    assert torch.allclose(weights(ours), weights(theirs), atol=2e-4)


def test_pairs_follow_the_reward(monkeypatch):
    data = make_split("val", 3)
    wrong = '{"fault": "x", "action": "y"}'
    answers = [data[0].answer, wrong, "oops", wrong] + [data[1].answer] * 4 + [wrong] * 4
    monkeypatch.setattr(preferences, "generate", lambda *a, **k: (answers, None))
    monkeypatch.setattr(preferences, "chat", lambda tok, text: text)
    by_reward = preferences.make_pairs(None, None, data, "reward", seed=0)
    assert [(p["chosen"], p["rejected"]) for p in by_reward] == [(data[0].answer, "oops")]
    by_label = preferences.make_pairs(None, None, data, "label", seed=0)
    assert [(p["chosen"], p["rejected"]) for p in by_label] == [(data[0].answer, "oops"), (data[2].answer, wrong)]


@pytest.mark.parametrize("iterations", [1, 2])
def test_grpo_makes_the_expected_number_of_updates(tiny, monkeypatch, iterations):
    model = lora(tiny)
    before = weights(model).clone()
    monkeypatch.setattr(preferences, "chat", lambda tok, text: "a b c")
    monkeypatch.setattr(preferences, "reward", lambda text, x: float(text.count("e")))
    out = preferences.train_grpo_trl(model, tiny[1], make_split("val", 8), lr=1e-2, seed=0, iterations=iterations,
                                     prompts=4, copies=4, chunk=8)
    assert out["steps"] == 2 * iterations
    assert not torch.equal(before, weights(model)) and list(model.peft_config) == ["default"]
