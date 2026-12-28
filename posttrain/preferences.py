"""Preference pairs, DPO (by hand and with TRL) and GRPO (with TRL). All start from the SFT LoRA weights."""
from __future__ import annotations

import tempfile
import time

import numpy as np
import torch
from datasets import Dataset
from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer

from posttrain.incidents import Incident, render, reward
from posttrain.losses import dpo_loss
from posttrain.model import chat, generate, score
from posttrain.train import _optimizer, _step


def make_pairs(model, tok, data: list[Incident], source: str, seed: int, copies: int = 4) -> list[dict]:
    """Sample `copies` answers per incident from the current model and build at most one pair per incident.

    source="reward": best against worst sampled answer; nothing if all have the same reward. No label is used.
    source="label":  labelled answer against a wrong sampled answer; nothing if all samples are right.
    """
    torch.manual_seed(seed)
    prompts = [chat(tok, render(x, "plain")) for x in data]
    texts, _ = generate(model, tok, prompts, sample=True, copies=copies)
    pairs = []
    for i, x in enumerate(data):
        answers = texts[i * copies:(i + 1) * copies]
        r = [reward(a, x) for a in answers]
        worst = answers[int(np.argmin(r))]
        if source == "reward" and max(r) > min(r):
            pairs.append({"prompt": prompts[i], "chosen": answers[int(np.argmax(r))], "rejected": worst})
        elif source == "label" and min(r) < 1:
            pairs.append({"prompt": prompts[i], "chosen": x.answer, "rejected": worst})
    return pairs


def shuffled(rows: list[dict], epochs: int, seed: int, batch_size: int) -> list[dict]:
    """One fixed order for all epochs, so that both DPO trainers see exactly the same batches. Full batches only."""
    rng = np.random.default_rng(seed)
    order = [rows[i] for _ in range(epochs) for i in rng.permutation(len(rows))]
    return order[:len(order) // batch_size * batch_size]


def train_dpo_by_hand(model, tok, pairs: list[dict], lr: float, beta: float, epochs: int, seed: int,
                      batch_size: int = 8, chunk: int = 4) -> dict:
    """`chunk` pairs are read at a time and their gradients add up: 8 pairs at once do not fit in 8 GB."""
    start, opt, losses = time.perf_counter(), _optimizer(model, lr), []
    rows = shuffled(pairs, epochs, seed, batch_size)

    def logps(batch: list[dict]) -> torch.Tensor:
        ids = [tok(b[k])["input_ids"] + [tok.eos_token_id] for k in ("chosen", "rejected") for b in batch]
        return score(model, tok, [b["prompt"] for b in batch] * 2, ids)[0]

    chunks = [rows[i:i + chunk] for i in range(0, len(rows), chunk)]
    with torch.no_grad():  # the model has not moved yet, so it is its own reference
        reference = [logps(c).chunk(2) for c in chunks]
    parts, total = batch_size // chunk, 0.0
    for i, (rows_, (ref_chosen, ref_rejected)) in enumerate(zip(chunks, reference), start=1):
        chosen, rejected = logps(rows_).chunk(2)
        loss = dpo_loss(chosen, rejected, ref_chosen, ref_rejected, beta) / parts
        loss.backward()
        total += loss.item()
        if i % parts == 0:
            _step(model, opt)
            losses.append(total)
            total = 0.0
    return {"seconds": round(time.perf_counter() - start, 1), "steps": len(losses), "loss": losses}


def _common(lr: float, seed: int) -> dict:
    """Trainer settings that match the hand-written loops: AdamW, constant rate, no decay, 32-bit, no dropout."""
    return dict(output_dir=tempfile.mkdtemp(), learning_rate=lr, seed=seed, lr_scheduler_type="constant",
                weight_decay=0.0, max_grad_norm=1.0, bf16=False, activation_checkpointing=False, use_cpu=True,
                logging_steps=1, save_strategy="no", report_to="none", disable_tqdm=True, dataloader_pin_memory=False)


def _drop_reference(model) -> None:
    """TRL keeps the starting weights as a second adapter named `ref`; remove it after training."""
    if "ref" in model.peft_config:
        model.delete_adapter("ref")
    model.set_adapter("default")


def train_dpo_trl(model, tok, pairs: list[dict], lr: float, beta: float, epochs: int, seed: int,
                  batch_size: int = 8, chunk: int = 4) -> dict:
    start = time.perf_counter()
    tok.padding_side = "left"
    args = DPOConfig(**_common(lr, seed), beta=beta, num_train_epochs=1, per_device_train_batch_size=chunk,
                     gradient_accumulation_steps=batch_size // chunk, train_sampling_strategy="sequential",
                     pad_to_multiple_of=None)
    trainer = DPOTrainer(model=model, args=args, processing_class=tok,
                         train_dataset=Dataset.from_list(shuffled(pairs, epochs, seed, batch_size)))
    trainer.train()
    _drop_reference(model)
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    return {"seconds": round(time.perf_counter() - start, 1), "steps": len(losses), "loss": losses, "pairs": len(pairs)}


def train_grpo_trl(model, tok, data: list[Incident], lr: float, seed: int, iterations: int, prompts: int = 16,
                   copies: int = 4, chunk: int = 8) -> dict:
    """GRPO: `prompts` incidents per step, `copies` answers each, the same exact reward as REINFORCE.

    With iterations=1 the new and old policies are equal, so the clipping never acts and GRPO is REINFORCE with
    another scaling of the advantage. With iterations=2 each batch of answers is used twice and clipping matters.
    """
    start = time.perf_counter()
    tok.padding_side = "left"
    rows = [{"prompt": chat(tok, render(x, "plain")), "row": i} for i, x in enumerate(data)]
    accumulate = prompts * copies // chunk
    args = GRPOConfig(**_common(lr, seed), num_train_epochs=1, num_iterations=iterations,
                      num_generations=copies, per_device_train_batch_size=chunk,
                      gradient_accumulation_steps=accumulate, max_completion_length=40, loss_type="grpo", beta=0.0,
                      temperature=1.0, top_p=1.0, top_k=0, pad_to_multiple_of=None)

    def exact_reward(completions, row, **_):
        return [reward(c.strip(), data[i]) for c, i in zip(completions, row)]

    trainer = GRPOTrainer(model=model, args=args, processing_class=tok, reward_funcs=exact_reward,
                          train_dataset=Dataset.from_list(rows))
    trainer.train()
    _drop_reference(model)
    log = [h for h in trainer.state.log_history if "reward" in h]
    return {"seconds": round(time.perf_counter() - start, 1), "steps": trainer.state.global_step,
            "mean_reward": [round(h["reward"], 4) for h in log], "log": log[-1] if log else {}}
