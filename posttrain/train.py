"""Two trainers that share the same LoRA model: supervised (SFT) and REINFORCE."""
from __future__ import annotations

import time

import numpy as np
import torch

from posttrain.incidents import Incident, render, reward
from posttrain.losses import leave_one_out_advantage, reinforce_loss, sft_loss
from posttrain.model import chat, encode, generate, score


def _optimizer(model, lr: float) -> torch.optim.Optimizer:
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)


def _step(model, opt) -> None:
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    opt.step()
    opt.zero_grad()


def train_sft(model, tok, data: list[Incident], epochs: int, lr: float, seed: int, batch_size: int = 8) -> dict:
    """Learn to copy the labelled answers."""
    start, rng, opt = time.perf_counter(), np.random.default_rng(seed), _optimizer(model, lr)
    prompts, answers = encode(tok, data)
    losses = []
    for _ in range(epochs):
        order = rng.permutation(len(data))
        for i in range(0, len(data), batch_size):
            rows = order[i:i + batch_size]
            logp, mask = score(model, tok, [prompts[j] for j in rows], [answers[j] for j in rows])
            loss = sft_loss(logp, mask)
            loss.backward()
            _step(model, opt)
            losses.append(round(loss.item(), 4))
    return {"seconds": round(time.perf_counter() - start, 1), "steps": len(losses), "loss": losses}


def train_reinforce(model, tok, data: list[Incident], lr: float, seed: int, copies: int = 4,
                    batch_size: int = 8) -> dict:
    """Sample `copies` answers per incident and reinforce the better ones. Labels are used only by the reward."""
    start, rng, opt = time.perf_counter(), np.random.default_rng(seed), _optimizer(model, lr)
    torch.manual_seed(seed)
    order, mean_reward, used = rng.permutation(len(data)), [], []
    for i in range(0, len(data), batch_size):
        incidents = [data[j] for j in order[i:i + batch_size]]
        texts = [chat(tok, render(x, "plain")) for x in incidents]
        answers, answer_ids = generate(model, tok, texts, sample=True, copies=copies)
        r = torch.tensor([reward(a, incidents[k // copies]) for k, a in enumerate(answers)])
        advantage = leave_one_out_advantage(r.view(-1, copies)).flatten()
        keep = advantage.abs().gt(1e-6).nonzero().flatten().tolist()  # the others have zero gradient
        mean_reward.append(round(r.mean().item(), 4))
        used.append(len(keep))
        if not keep:
            continue
        for j in range(0, len(keep), 8):  # small chunks to save memory; their gradients add up
            part = keep[j:j + 8]
            logp, _ = score(model, tok, [texts[k // copies] for k in part], [answer_ids[k] for k in part])
            reinforce_loss(logp, advantage[part], len(answers)).backward()
        _step(model, opt)
    return {"seconds": round(time.perf_counter() - start, 1), "steps": len(used), "mean_reward": mean_reward,
            "answers_with_gradient": used}
