"""Compare a rerun with the published results. `python scripts/compare_rerun.py <published folder> <rerun folder>`"""
import json
import sys
from pathlib import Path

old, new = (Path(p) for p in sys.argv[1:3])
a, b = (json.loads((p / "predictions.json").read_text()) for p in (old, new))


def same(x: list, y: list) -> str:
    return f"{sum(i == j for i, j in zip(x, y))} of {len(x)}"


for name in a["baselines"]:
    print(f"{name}: identical answers {same(a['baselines'][name]['plain'], b['baselines'][name]['plain'])}")
for seed in b["seeds"]:
    for name, r in b["seeds"][seed].items():
        ref = a["seeds"][seed][name]
        parts = [f"{t} {same(ref[t], r[t])}" for t in ("plain", "shifted", "arc_correct")]
        print(f"seed {seed}, {name}: identical {', '.join(parts)}")

a, b = (json.loads((p / "serving.json").read_text()) for p in (old, new))
for kind in ("free", "structured"):
    for name, r in b["answers"][kind].items():
        ref = a["answers"][kind][name]
        print(f"served, {name}, {kind}: identical " + ", ".join(f"{t} {same(ref[t], r[t])}" for t in r))
print("server | mode | clients | rate | published median requests/s, p95 ms | rerun")
for r in b["load"]:
    key = [r[k] for k in ("server", "mode", "concurrency", "rate")]
    rows = [x for x in a["load"] if [x[k] for k in ("server", "mode", "concurrency", "rate")] == key]
    speed, p95 = (sorted(x[k] for x in rows)[len(rows) // 2] for k in ("requests_per_s", "latency_p95_ms"))
    print(*key, f"{speed:.1f}, {p95:.0f}", f"{r['requests_per_s']:.1f}, {r['latency_p95_ms']:.0f}", sep=" | ")
