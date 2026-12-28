"""Did training on incidents damage general abilities? Two small checks."""
from __future__ import annotations

import numpy as np
import torch
from datasets import load_dataset

from posttrain.model import chat, generate, score

ARC = ("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453")  # CC BY-SA 4.0
GENERAL = ["What is the capital of France?", "Write a short poem about the sea.", "Explain what a rainbow is.",
           "Give me three tips to sleep better.", "Translate 'good morning' into Spanish.", "What is 7 plus 5?",
           "Who wrote Romeo and Juliet?", "Suggest a name for a cat.", "How do I boil an egg?",
           "What is photosynthesis?", "Write one sentence about winter.", "Name three fruits.",
           "Why is the sky blue?", "What does a teacher do?", "Tell me a fun fact about whales.",
           "How many days are in a week?", "What is a good gift for a friend?", "Describe a forest in one sentence.",
           "What is the largest planet?", "Give a synonym of happy."]


def arc_questions(n: int) -> list[dict]:
    data = load_dataset(ARC[0], "ARC-Easy", split="test", revision=ARC[1])
    rows = np.random.default_rng(2026).choice(len(data), n, replace=False)
    return [data[int(i)] for i in rows]


@torch.no_grad()
def arc_correct(model, tok, questions: list[dict]) -> list[int]:
    """1 if the right choice is the one with the highest log-probability per token."""
    out = []
    for q in questions:
        choices = q["choices"]["text"]
        ids = [tok(" " + c)["input_ids"] for c in choices]
        logp, mask = score(model, tok, [f"Question: {q['question']}\nAnswer:"] * len(ids), ids)
        out.append(int(q["choices"]["label"][int((logp / mask.sum(1)).argmax())] == q["answerKey"]))
    return out


def format_leak(model, tok) -> tuple[int, list[str]]:
    """Number of general questions that now get an incident-style JSON answer, and the answers."""
    texts, _ = generate(model, tok, [chat(tok, q, system="You are a helpful assistant.") for q in GENERAL], max_new=30)
    return sum(t.lstrip().startswith("{") for t in texts), texts
