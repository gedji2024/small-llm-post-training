"""Second study: DPO and GRPO against SFT and REINFORCE, on a new test set. `python -m posttrain.study2`

Every system is trained again, so that all of them are measured on the same new incidents (`test2`).
Finished seeds are kept in the results file, so an interrupted run can be started again.
"""
from __future__ import annotations

import argparse
import gc
import json
import platform
from pathlib import Path

import torch

from posttrain.baselines import fixed_rules, logistic_regression
from posttrain.forgetting import arc_questions
from posttrain.incidents import make_split, overlap, render, reward
from posttrain.model import MODEL, REVISION, RULEBOOK, chat, generate, load
from posttrain.preferences import make_pairs, train_dpo_by_hand, train_dpo_trl, train_grpo_trl
from posttrain.run import EXTRA_SFT, N_ARC, REINFORCE, SFT, N, as_answers, evaluate
from posttrain.tracking import track
from posttrain.train import train_reinforce, train_sft

SEEDS = (0, 1, 2)
N_TEST2 = 300
# Chosen on validation by posttrain/tune.py; see PROTOCOL2.md
DPO_LABEL = {"lr": 3e-4, "beta": 0.5, "epochs": 1}
DPO_REWARD = {"lr": 3e-4, "beta": 0.5, "epochs": 3}
GRPO = {"lr": 3e-4, "iterations": 2}


def adapter_path(name: str, seed: int) -> str:
    return f"artifacts/{name.replace(' + ', '-').replace(', ', '-').replace(' ', '-')}-{seed}"


def lora_weights(model) -> dict[str, torch.Tensor]:
    return {k: v.clone() for k, v in model.state_dict().items() if "lora_" in k}


def compare_dpo(model, tok, pairs: list[dict], start: dict, by_trl: dict, trl_losses: list[float], val, seed) -> dict:
    """Train again with the hand-written DPO on the real model and measure the distance to the TRL result."""
    texts = [chat(tok, render(x, "plain")) for x in val]
    trl_answers, _ = generate(model, tok, texts, max_new=64)
    model.load_state_dict(start, strict=False)
    out = train_dpo_by_hand(model, tok, pairs, seed=seed, **DPO_LABEL)
    ours = lora_weights(model)
    moved = torch.cat([(by_trl[k] - start[k]).flatten() for k in ours]).norm()
    apart = torch.cat([(by_trl[k] - ours[k]).flatten() for k in ours]).norm()
    answers, _ = generate(model, tok, texts, max_new=64)
    return {"steps": out["steps"], "largest_loss_gap": max(abs(a - b) for a, b in zip(out["loss"], trl_losses)),
            "weight_distance_over_distance_moved": (apart / moved).item(),
            "same_val_answers": sum(a == b for a, b in zip(answers, trl_answers)) / len(val)}


def run_seed(seed: int, data: dict, test: list, arc: list[dict]) -> tuple[dict, dict | None]:
    """Train and evaluate all systems for one seed."""
    model, tok = load(lora=True, seed=seed)
    sft_log = train_sft(model, tok, data["sft"], seed=seed, **SFT)
    start, extra = lora_weights(model), data["extra"]
    pairs = {source: make_pairs(model, tok, extra, source, seed=seed) for source in ("label", "reward")}
    arms = {  # all start from the same SFT weights and use the same 480 new incidents
        "SFT": lambda: sft_log,
        "SFT + REINFORCE": lambda: train_reinforce(model, tok, extra, seed=seed, **REINFORCE),
        "SFT + GRPO": lambda: train_grpo_trl(model, tok, extra, seed=seed, **GRPO),
        "SFT + DPO, reward pairs": lambda: train_dpo_trl(model, tok, pairs["reward"], seed=seed, **DPO_REWARD),
        "SFT + DPO, label pairs": lambda: train_dpo_trl(model, tok, pairs["label"], seed=seed, **DPO_LABEL),
        "SFT + more SFT": lambda: train_sft(model, tok, extra, seed=seed, **EXTRA_SFT)}
    result, dpo_check = {}, None
    for name, run_training in arms.items():
        model.load_state_dict(start, strict=False)
        log = run_training()
        result[name] = {"training": log} | evaluate(model, tok, test, arc)
        accuracy = sum(reward(a, x) == 1 for a, x in zip(result[name]["plain"], test)) / len(test)
        track("study2", f"{name}, seed {seed}", {"seed": seed}, log, {"test2_accuracy": accuracy})
        model.save_pretrained(adapter_path(name, seed))
        print(seed, name, "done", flush=True)
        gc.collect()
        if name == "SFT + DPO, label pairs" and seed == 0:
            dpo_check = compare_dpo(model, tok, pairs["label"], start, lora_weights(model), log["loss"],
                                    data["val"], seed)
    return result, dpo_check


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/study2/predictions.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    data = {name: make_split(name, n) for name, n in N.items()}
    train, val, test = data["sft"] + data["extra"], data["val"], make_split("test2", N_TEST2)
    leaks = {"train/test2": overlap(train, test), "val/test2": overlap(val, test),
             "old test/test2": overlap(data["test"], test)}
    assert not any(leaks.values()), leaks
    done = json.loads(path.read_text()) if path.exists() else {
        "setup": {"model": MODEL, "revision": REVISION, "test2": N_TEST2, "leaks": leaks, "sft": SFT,
                  "extra_sft": EXTRA_SFT, "reinforce": REINFORCE, "dpo_label": DPO_LABEL, "dpo_reward": DPO_REWARD,
                  "grpo": GRPO, "torch": torch.__version__, "machine": f"{platform.machine()}, 4 threads"},
        "baselines": {}, "seeds": {}}

    def save() -> None:
        path.write_text(json.dumps(done, indent=1))

    arc = arc_questions(N_ARC)
    if not done["baselines"]:
        model, tok = load(lora=False)
        done["baselines"] = {
            "fixed rules": {"plain": as_answers([fixed_rules(x) for x in test])},
            "logistic regression, 400 labels": {"plain": as_answers(logistic_regression(data["sft"], test))},
            "logistic regression, 880 labels": {"plain": as_answers(logistic_regression(train, test))},
            "base model, rulebook prompt": evaluate(model, tok, test, arc, system=RULEBOOK)}
        save()

    for seed in args.seeds:
        if str(seed) not in done["seeds"]:
            done["seeds"][str(seed)], dpo_check = run_seed(seed, data, test, arc)
            if dpo_check:
                done["dpo_by_hand_against_trl"] = dpo_check
            save()
            gc.collect()


if __name__ == "__main__":
    main()
