"""Run the whole study. `python -m posttrain.run` writes results/predictions.json, then the report.

Finished parts are kept in the file, so an interrupted run can be started again.
"""
from __future__ import annotations

import gc
import json
import platform
import time
from pathlib import Path

import torch

from posttrain.baselines import fixed_rules, logistic_regression
from posttrain.forgetting import arc_correct, arc_questions, format_leak
from posttrain.incidents import FAULTS, Incident, make_split, overlap, render
from posttrain.model import MODEL, REVISION, RULEBOOK, chat, generate, load
from posttrain.report import write_report
from posttrain.train import train_reinforce, train_sft

SEEDS = (0, 1, 2)
N = {"sft": 400, "extra": 480, "val": 200, "test": 300}
SFT = {"epochs": 3, "lr": 2e-3, "batch_size": 8}
EXTRA_SFT = {"epochs": 1, "lr": 1e-3, "batch_size": 8}
REINFORCE = {"lr": 1e-3, "batch_size": 16, "copies": 4}
N_ARC = 200
OUT = Path("results/predictions.json")


def as_answers(faults: list[str]) -> list[str]:
    return [json.dumps({"fault": f, "action": FAULTS[f][0]}) for f in faults]


def evaluate(model, tok, test: list[Incident], arc: list[dict], system: str | None = None, shots=()) -> dict:
    """All final measurements of one language model."""
    kw = {"shots": shots} | ({"system": system} if system else {})
    start = time.perf_counter()
    out = {t: generate(model, tok, [chat(tok, render(x, t), **kw) for x in test],
                       max_new=64, batch_size=8 if shots else 32)[0] for t in ("plain", "shifted")}
    out["seconds_per_answer"] = round((time.perf_counter() - start) / (2 * len(test)), 3)
    if not shots:
        out["arc_correct"] = arc_correct(model, tok, arc)
        out["format_leak"], out["general_answers"] = format_leak(model, tok)
    return out


def main() -> None:
    torch.set_num_threads(4)
    data = {name: make_split(name, n) for name, n in N.items()}
    train, test = data["sft"] + data["extra"], data["test"]
    leaks = {"train/val": overlap(train, data["val"]), "train/test": overlap(train, test),
             "val/test": overlap(data["val"], test)}
    assert not any(leaks.values()), leaks
    done = json.loads(OUT.read_text()) if OUT.exists() else {
        "setup": {"model": MODEL, "revision": REVISION, "splits": N, "leaks": leaks, "seeds": SEEDS, "sft": SFT,
                  "extra_sft": EXTRA_SFT, "reinforce": REINFORCE, "torch": torch.__version__,
                  "machine": f"{platform.machine()}, 4 threads"},
        "systems": {}, "training": {}}
    systems, training = done["systems"], done["training"]

    def save(name: str, result: dict) -> None:
        systems.setdefault(name, []).append(result)
        OUT.write_text(json.dumps(done, indent=1))
        print(name, "done", flush=True)

    arc = arc_questions(N_ARC)
    if "fixed rules" not in systems:
        save("fixed rules", {"plain": as_answers([fixed_rules(x) for x in test])})
        save("logistic regression, 400 labels", {"plain": as_answers(logistic_regression(data["sft"], test))})
        save("logistic regression, 880 labels", {"plain": as_answers(logistic_regression(train, test))})
    if "base, rulebook prompt" not in systems:
        model, tok = load(lora=False)
        save("base, rulebook prompt", evaluate(model, tok, test, arc, system=RULEBOOK))
    if "base, rulebook + 3 examples" not in systems:
        model, tok = load(lora=False)
        shots = [(render(x, "plain"), x.answer) for x in data["sft"][:3]]
        save("base, rulebook + 3 examples", evaluate(model, tok, test, arc, system=RULEBOOK, shots=shots))

    for seed in SEEDS:
        if len(systems.get("SFT + more SFT", [])) > seed:
            continue
        for name in ("SFT", "SFT + REINFORCE", "SFT + more SFT"):  # drop a half-finished seed
            systems[name] = systems.get(name, [])[:seed]
            training[name] = training.get(name, [])[:seed]
        model, tok = load(lora=True, seed=seed)
        training["SFT"].append(train_sft(model, tok, data["sft"], seed=seed, **SFT))
        start = {k: v.clone() for k, v in model.state_dict().items() if "lora_" in k}
        save("SFT", evaluate(model, tok, test, arc))
        # Both continuations start from the same SFT weights and see the same new incidents once.
        training["SFT + REINFORCE"].append(train_reinforce(model, tok, data["extra"], seed=seed, **REINFORCE))
        save("SFT + REINFORCE", evaluate(model, tok, test, arc))
        model.load_state_dict(start, strict=False)
        training["SFT + more SFT"].append(train_sft(model, tok, data["extra"], seed=seed, **EXTRA_SFT))
        save("SFT + more SFT", evaluate(model, tok, test, arc))
        del model
        gc.collect()
    write_report()


if __name__ == "__main__":
    main()
