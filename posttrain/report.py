"""Turn results/predictions.json into results/metrics.json and results/RESULTS.md. No number is typed by hand."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from posttrain.incidents import make_split, parse, reward
from posttrain.stats import bootstrap

OUT = Path("results")
LLM = ("SFT", "SFT + REINFORCE", "SFT + more SFT")


def pct(x: tuple[float, float, float], sign: bool = False) -> str:
    f = "{:+.1f}" if sign else "{:.1f}"
    return f"{f.format(100 * x[0])} [{f.format(100 * x[1])}, {f.format(100 * x[2])}]"


def write_report() -> None:
    raw = json.loads((OUT / "predictions.json").read_text())
    test = make_split("test", raw["setup"]["splits"]["test"])
    correct, metrics = {}, {"systems": {}, "differences": {}, "setup": raw["setup"]}
    for name, runs in raw["systems"].items():
        m = metrics["systems"][name] = {"runs": len(runs)}
        for template in ("plain", "shifted"):
            if template not in runs[0]:
                continue
            ok = np.array([[reward(a, x) == 1.0 for a, x in zip(r[template], test)] for r in runs])
            correct[name, template] = ok
            m[template] = {"accuracy": bootstrap(ok), "per_seed": ok.mean(1).round(4).tolist(),
                           "valid_json": float(np.mean([parse(a) is not None for r in runs for a in r[template]]))}
        if "arc_correct" in runs[0]:
            correct[name, "arc"] = np.array([r["arc_correct"] for r in runs])
            m["arc_easy"] = bootstrap(correct[name, "arc"])
            m["format_leak"] = [r["format_leak"] for r in runs]
        if name in raw["training"]:
            m["training_seconds"] = [t["seconds"] for t in raw["training"][name]]
    pairs = [("SFT + REINFORCE", "SFT"), ("SFT + more SFT", "SFT"), ("SFT + REINFORCE", "SFT + more SFT")]
    for a, b in pairs:
        metrics["differences"][f"{a} minus {b}"] = {
            t: bootstrap(correct[a, t], correct[b, t]) for t in ("plain", "shifted", "arc")}
    base = "base, rulebook prompt"
    for a in LLM:
        metrics["differences"][f"{a} minus base"] = {"arc": bootstrap(correct[a, "arc"], correct[base, "arc"])}
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=1))

    lines = ["| System | Test accuracy, % | Shifted wording, % | Valid JSON, % (test / shifted) | Training, min |",
             "|---|---|---|---|---|"]
    for name, m in metrics["systems"].items():
        s = m.get("shifted")
        minutes = f"{np.mean(m['training_seconds']) / 60:.1f}" if "training_seconds" in m else "-"
        lines.append(f"| {name} | {pct(m['plain']['accuracy'])} | {pct(s['accuracy']) if s else 'n/a'} | "
                     + (f"{100 * m['plain']['valid_json']:.1f} / {100 * s['valid_json']:.1f}" if s else "n/a")
                     + f" | {minutes} |")
    lines += ["", "| Paired difference, points | Test | Shifted wording | ARC-Easy |", "|---|---|---|---|"]
    for name, d in metrics["differences"].items():
        lines.append(f"| {name} | " + " | ".join(pct(d[t], True) if t in d else "-"
                                                 for t in ("plain", "shifted", "arc")) + " |")
    lines += ["", "| Forgetting check | ARC-Easy, % | General questions answered with JSON, out of 20 |",
              "|---|---|---|"]
    for name, m in metrics["systems"].items():
        if "arc_easy" in m:
            lines.append(f"| {name.replace(', rulebook prompt', ' model')} | {pct(m['arc_easy'])} | "
                         f"{', '.join(map(str, m['format_leak']))} |")
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    write_report()
