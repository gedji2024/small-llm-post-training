"""Tables of the second study, made only from the saved answers and timings. `python -m posttrain.report2`"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from pydantic import ValidationError

from posttrain.client import Diagnosis
from posttrain.incidents import make_split, parse, reward
from posttrain.report import pct
from posttrain.stats import bootstrap

PAIRS = [("SFT + GRPO", "SFT"), ("SFT + DPO, reward pairs", "SFT"), ("SFT + DPO, label pairs", "SFT"),
         ("SFT + GRPO", "SFT + REINFORCE"), ("SFT + DPO, reward pairs", "SFT + REINFORCE"),
         ("SFT + DPO, label pairs", "SFT + more SFT")]
STRICT = 1 - 0.05 / len(PAIRS)  # Bonferroni: six main comparisons


def right(answers: list[str], test: list) -> list[bool]:
    return [reward(a, x) == 1.0 for a, x in zip(answers, test)]


def valid(answers: list[str]) -> float:
    return float(np.mean([parse(a) is not None for a in answers]))


def coherent(answers: list[str]) -> float:
    """Share of answers accepted by the full check: known fault, known action, and the action of that fault."""
    def ok(text: str) -> bool:
        try:
            return bool(Diagnosis.model_validate_json(text))
        except ValidationError:
            return False
    return float(np.mean([ok(a) for a in answers]))


def training_tables(raw: dict, test: list) -> tuple[list[str], dict]:
    runs = {name: [r] for name, r in raw["baselines"].items()}
    for seed in sorted(raw["seeds"]):
        for name, r in raw["seeds"][seed].items():
            runs.setdefault(name, []).append(r)
    metrics, ok = {}, {}
    lines = ["| System | New test, % | Each seed | Shifted wording, % | Training, min |", "|---|---|---|---|---|"]
    more = ["| Other measurements | Valid JSON, % | ARC-Easy, % |", "|---|---|---|"]
    for name, rs in runs.items():
        for t in ("plain", "shifted"):
            if t in rs[0]:
                ok[name, t] = np.array([right(r[t], test) for r in rs])
        if "arc_correct" in rs[0]:
            ok[name, "arc"] = np.array([r["arc_correct"] for r in rs])
        m = metrics[name] = {t: bootstrap(ok[name, t]) for t in ("plain", "shifted", "arc") if (name, t) in ok}
        m["per_seed"] = (100 * ok[name, "plain"].mean(1)).round(1).tolist()
        m["valid_json"] = float(np.mean([valid(r["plain"]) for r in rs]))
        times = [r["training"]["seconds"] for r in rs if "training" in r]
        lines.append(
            f"| {name} | {pct(m['plain'])} | {', '.join(f'{v:.1f}' for v in m['per_seed'])} | "
            f"{pct(m['shifted']) if 'shifted' in m else 'n/a'} | {f'{np.mean(times) / 60:.1f}' if times else '-'} |")
        if "arc" in m:
            more.append(f"| {name} | {100 * m['valid_json']:.1f} | {pct(m['arc'])} |")
    lines += ["", "| Paired difference, points | New test, 95% | 99.2% interval | Verdict |", "|---|---|---|---|"]
    more += ["", "| Paired difference, points | Shifted wording, 95% |", "|---|---|"]
    for a, b in PAIRS:
        d95, strict = (bootstrap(ok[a, "plain"], ok[b, "plain"], level=lv) for lv in (0.95, STRICT))
        shifted = bootstrap(ok[a, "shifted"], ok[b, "shifted"])
        verdict = "clearly better" if strict[1] > 0 else "clearly worse" if strict[2] < 0 else "no clear difference"
        metrics[f"{a} minus {b}"] = {"plain": d95, "strict": strict, "shifted": shifted, "verdict": verdict}
        lines.append(f"| {a} minus {b} | {pct(d95, True)} | [{100 * strict[1]:+.1f}, {100 * strict[2]:+.1f}] | "
                     f"{verdict} |")
        more.append(f"| {a} minus {b} | {pct(shifted, True)} |")
    lines += ["", *more]
    pairs = {s: [r[f"SFT + DPO, {s} pairs"]["training"]["pairs"] for r in raw["seeds"].values()]
             for s in ("reward", "label")}
    lines += ["", f"Pairs found in 480 incidents, per seed: {pairs['reward']} from the reward, "
              f"{pairs['label']} from the labels."]
    if check := raw.get("dpo_by_hand_against_trl"):
        metrics["dpo_by_hand_against_trl"] = check
        lines += ["", f"Hand-written DPO against TRL on the real model, seed 0, {check['steps']} steps: largest loss "
                  f"gap {check['largest_loss_gap']:.1e}; final weights apart by "
                  f"{100 * check['weight_distance_over_distance_moved']:.2f}% of the distance moved in training; "
                  f"{100 * check['same_val_answers']:.1f}% identical validation answers."]
    return lines, metrics


def serving_tables(raw: dict, test: list) -> tuple[list[str], dict]:
    metrics: dict = {}
    free, reference = raw["answers"]["free"], "llama.cpp, F16"
    lines = ["| Served version | File, MB | New test, % | Change against F16, points | Same answer as F16, % | "
             "Shifted wording, % |", "|---|---|---|---|---|---|"]
    for name, a in free.items():
        ok, ref = np.array(right(a["plain"], test)), np.array(right(free[reference]["plain"], test))
        same = float(np.mean([x == y for x, y in zip(a["plain"], free[reference]["plain"])]))
        m = metrics[name] = {"plain": bootstrap(ok), "against_f16": bootstrap(ok, ref), "same_answer": same,
                             "shifted": bootstrap(np.array(right(a["shifted"], test))), "size_mb": raw["size_mb"][name]}
        lines.append(f"| {name} | {m['size_mb']:.0f} | {pct(m['plain'])} | "
                     f"{'-' if name == reference else pct(m['against_f16'], True)} | {100 * same:.1f} | "
                     f"{pct(m['shifted'])} |")
    lines += ["", "| Structured output | Valid JSON, % | Passes the full check, % | Accuracy, % |", "|---|---|---|---|"]
    rows = [("base model, vLLM, free", raw["answers"]["base"]["free"]["plain"]),
            ("base model, vLLM, JSON schema", raw["answers"]["base"]["structured"]["plain"])]
    for name, a in raw["answers"]["structured"].items():
        for t, label in (("plain", ""), ("shifted", ", shifted wording")):
            rows += [(f"tuned, {name}{label}, free", free[name][t]), (f"tuned, {name}{label}, JSON schema", a[t])]
    for name, a in rows:
        m = metrics[f"structured: {name}"] = {"valid": valid(a), "coherent": coherent(a),
                                              "accuracy": bootstrap(np.array(right(a, test)))}
        lines.append(f"| {name} | {100 * m['valid']:.1f} | {100 * m['coherent']:.1f} | {pct(m['accuracy'])} |")

    def cell(rows: list[dict], key: str, digits: int = 0) -> str:
        values = [r[key] for r in rows]
        return f"{np.median(values):.{digits}f} ({min(values):.{digits}f}-{max(values):.{digits}f})"

    lines += ["", "| Load (median of 3 runs, min-max) | Clients | Requests/s | Output tokens/s | Latency p50, ms | "
              "Latency p95, ms | First token p50, ms | First token p95, ms |", "|---|---|---|---|---|---|---|---|"]
    groups: dict = {}
    for r in raw["load"]:
        groups.setdefault((r["server"], r["mode"], r["concurrency"], r["rate"]), []).append(r)
    order = {name: i for i, name in enumerate(free)}
    for (name, mode, c, rate), rs in sorted(groups.items(), key=lambda g: (g[0][1], order[g[0][0]], g[0][3], g[0][2])):
        clients = f"{rate:g} requests/s arrive" if mode == "open" else f"{c}, JSON schema" if "schema" in mode else c
        lines.append(f"| {name} | {clients} | {cell(rs, 'requests_per_s', 1)} | {cell(rs, 'output_tokens_per_s')} | "
                     + " | ".join(cell(rs, k) for k in ("latency_p50_ms", "latency_p95_ms", "ttft_p50_ms",
                                                        "ttft_p95_ms")) + " |")
    memory = {n: int(np.median([r["memory_mb"] for r in raw["load"] if r["server"] == n and "memory_mb" in r]))
              for n in free}
    errors = sum(r["errors"] for r in raw["load"])
    metrics["memory_mb"] = memory
    lines += ["", "| Load summary | " + " | ".join(f"{c} client{'s' * (c > 1)}: requests/s; p50 / p95, ms"
                                                     for c in (1, 4, 16)) + " | Memory, MB |", "|---|---|---|---|---|"]
    for name in free:
        cells = []
        for c in (1, 4, 16):
            rs = groups[name, "closed", c, 0.0]
            speed, p50, p95 = (np.median([r[k] for r in rs]) for k in
                               ("requests_per_s", "latency_p50_ms", "latency_p95_ms"))
            cells.append(f"{speed:.1f}; {p50:.0f} / {p95:.0f}")
        lines.append(f"| {name} | {' | '.join(cells)} | {memory[name]} |")
    lines += ["", "Server memory under load, MB: " + ", ".join(f"{k}: {v}" for k, v in memory.items())
              + f". Failed requests in all load runs: {errors} of {sum(r['requests'] for r in raw['load'])}."]
    lines += ["", f"Checks: answers identical through the OpenAI Python library, out of 20: "
              f"{raw['answers']['same_as_openai_library']}; prompt tokens: {raw['answers']['prompt_tokens']}."]
    return lines, metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="results/study2")
    folder = Path(parser.parse_args().dir)
    raw = json.loads((folder / "predictions.json").read_text())
    test = make_split("test2", raw["setup"]["test2"])
    lines, metrics = training_tables(raw, test)
    if (folder / "serving.json").exists():
        served, metrics["serving"] = serving_tables(json.loads((folder / "serving.json").read_text()), test)
        lines += ["", *served]
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=1))
    (folder / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
