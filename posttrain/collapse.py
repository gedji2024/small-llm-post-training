"""Why does DPO break at learning rate 1e-3? Validation seed only. `python -m posttrain.collapse`

Compares log p(chosen) and log p(rejected) before and after training, and shows some validation answers.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from posttrain.incidents import make_split, parse, render
from posttrain.model import chat, generate, load, score
from posttrain.preferences import make_pairs, train_dpo_by_hand
from posttrain.run import SFT, N
from posttrain.train import train_sft
from posttrain.tune import SEED


def main() -> None:
    torch.set_num_threads(4)
    model, tok = load(lora=True, seed=SEED)
    train_sft(model, tok, make_split("sft", N["sft"]), seed=SEED, **SFT)
    model.save_pretrained("artifacts/dev-SFT")
    start = {k: v.clone() for k, v in model.state_dict().items() if "lora_" in k}
    pairs = make_pairs(model, tok, make_split("extra", N["extra"]), "label", seed=SEED)
    sample, val = pairs[:64], make_split("val", 40)

    def look() -> dict:
        with torch.no_grad():
            logp = {k: torch.cat([score(model, tok, [p["prompt"] for p in sample[i:i + 8]],
                                        [tok(p[k])["input_ids"] + [tok.eos_token_id] for p in sample[i:i + 8]])[0]
                                  for i in range(0, 64, 8)]).mean().item() for k in ("chosen", "rejected")}
        texts, _ = generate(model, tok, [chat(tok, render(x, "plain")) for x in val], max_new=64)
        return {f"mean_logp_{k}": round(v, 2) for k, v in logp.items()} | {
            "valid_json": sum(parse(t) is not None for t in texts) / len(val), "answers": texts[:3]}

    out = {"after SFT": look()}
    for lr in (3e-4, 1e-3):
        model.load_state_dict(start, strict=False)
        loss = train_dpo_by_hand(model, tok, pairs, lr=lr, beta=0.5, epochs=1, seed=SEED)["loss"]
        out[f"DPO, lr {lr:g}"] = look() | {"loss": [round(x, 4) for x in loss]}
        print(json.dumps(out[f"DPO, lr {lr:g}"]), flush=True)
    Path("results/dev/dpo_collapse.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
