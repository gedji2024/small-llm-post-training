"""Choose the settings of DPO and GRPO on the validation set only (seed 99). `python -m posttrain.tune`"""
from __future__ import annotations

import gc
import json
from pathlib import Path

import torch

from posttrain.incidents import make_split, parse, render, reward
from posttrain.model import chat, generate, load
from posttrain.preferences import make_pairs, train_dpo_trl, train_grpo_trl
from posttrain.run import SFT, N
from posttrain.tracking import ranking, track
from posttrain.train import train_sft

SEED = 99
DPO_GRID = [{"lr": lr, "beta": beta} for lr in (3e-4, 1e-3) for beta in (0.1, 0.5)]
EPOCHS = {"label": 1, "reward": 3}  # the reward gives about 3 times fewer pairs: similar number of updates
GRPO_GRID = [{"lr": 1e-3, "iterations": 1}, {"lr": 1e-3, "iterations": 2}, {"lr": 3e-4, "iterations": 2},
             {"lr": 2e-3, "iterations": 1}]


def main() -> None:
    torch.set_num_threads(4)
    sft, extra, val = (make_split(name, N[name]) for name in ("sft", "extra", "val"))
    model, tok = load(lora=True, seed=SEED)
    out = Path("results/dev/tuning.jsonl")
    out.write_text("")

    def record(name: str, params: dict, training: dict) -> None:
        texts, _ = generate(model, tok, [chat(tok, render(x, "plain")) for x in val], max_new=64)
        scores = {"val_accuracy": sum(reward(a, x) == 1 for a, x in zip(texts, val)) / len(val),
                  "val_valid_json": sum(parse(a) is not None for a in texts) / len(val)}
        track("tuning", name, params, training, scores)
        row = {"name": name, **params, **scores, "seconds": training["seconds"], "pairs": training.get("pairs")}
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(row, flush=True)

    record("SFT", SFT, train_sft(model, tok, sft, seed=SEED, **SFT))
    start = {k: v.clone() for k, v in model.state_dict().items() if "lora_" in k}
    for source in ("label", "reward"):
        pairs = make_pairs(model, tok, extra, source, seed=SEED)
        for params in ({**p, "epochs": EPOCHS[source]} for p in DPO_GRID):
            record(f"DPO, {source} pairs", params, train_dpo_trl(model, tok, pairs, seed=SEED, **params))
            model.load_state_dict(start, strict=False)
            gc.collect()
    for params in GRPO_GRID:
        record("GRPO", params, train_grpo_trl(model, tok, extra, seed=SEED, **params))
        model.load_state_dict(start, strict=False)
        gc.collect()
    print(*ranking("tuning", "val_accuracy"), sep="\n")


if __name__ == "__main__":
    main()
