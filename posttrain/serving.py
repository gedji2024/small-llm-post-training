"""Serve one fine-tuned model with vLLM and llama.cpp, then measure quality, structured output and load.

    python -m posttrain.serving --adapter artifacts/<name>     # everything, writes results/study2/serving.json

Servers run one at a time on this machine. The load comes from the C++ client in loadgen/.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from openai import OpenAI
from peft import PeftModel

from posttrain.client import ask, request_body
from posttrain.incidents import make_incident, make_split, render
from posttrain.model import RULEBOOK, chat, load

TOOLS = Path(os.environ.get("TOOLS", ".tools")).resolve()
MODELS = Path("artifacts/served").resolve()
PORT = 8100
THREADS = 3  # for the model; the fourth core is left to the web server and the load generator
SLOTS = 16   # answers generated at the same time, for both servers
CONFIGS = {"vLLM, 32-bit": "hf", "llama.cpp, F16": "f16.gguf", "llama.cpp, Q8_0": "q8_0.gguf",
           "llama.cpp, Q4_0": "q4_0.gguf"}
CONCURRENCY = (1, 2, 4, 8, 16)
RATES = (2.0, 4.0)  # requests per second, open loop: below, then near the capacity seen on validation
REPEATS = 3
N_LOAD = 128


def export(adapter: str | None, out: Path) -> None:
    """Merge LoRA into the weights, save for vLLM, convert to GGUF and quantize."""
    if (out / "q4_0.gguf").exists():
        return
    model, tok = load(lora=False)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.save_pretrained(out / "hf")
    tok.save_pretrained(out / "hf")
    llama = TOOLS / "llama.cpp"
    subprocess.run([".venv/bin/python", llama / "convert_hf_to_gguf.py", out / "hf", "--outtype", "f16", "--outfile",
                    out / "f16.gguf"], check=True, capture_output=True)
    for kind in ("Q8_0", "Q4_0"):
        subprocess.run([llama / "build/bin/llama-quantize", out / "f16.gguf", out / f"{kind.lower()}.gguf", kind],
                       check=True, capture_output=True)


def memory_mb(group: int) -> float:
    """Memory of all processes of the server (proportional set size: shared pages are counted once)."""
    total = 0
    for proc in Path("/proc").glob("[0-9]*"):
        with contextlib.suppress(OSError, ProcessLookupError):
            if os.getpgid(int(proc.name)) == group:
                total += int((proc / "smaps_rollup").read_text().split("Pss:")[1].split()[0])
    return round(total / 1024)


@contextlib.contextmanager
def server(files: Path, name: str):
    """Start one server and wait until it answers. Prompt caches are off: each request pays its full cost."""
    model = files / CONFIGS[name]
    if name.startswith("vLLM"):
        command = [TOOLS / "vllm-env/bin/vllm", "serve", model, "--served-model-name", "m", "--dtype", "float32",
                   "--max-model-len", "1024", "--max-num-seqs", SLOTS, "--enforce-eager",
                   "--no-enable-prefix-caching", "--port", PORT]
    else:
        command = [TOOLS / "llama.cpp/build/bin/llama-server", "-m", model, "--alias", "m", "-t", THREADS, "-tb",
                   THREADS, "-np", SLOTS, "-c", SLOTS * 1024, "--no-cache-prompt", "--cache-ram", "0", "--port", PORT]
    env = os.environ | {"VLLM_CPU_KVCACHE_SPACE": "1", "OMP_NUM_THREADS": str(THREADS), "HF_HUB_OFFLINE": "1",
                        "VLLM_NO_USAGE_STATS": "1"}
    with tempfile.NamedTemporaryFile("w+", suffix=".log") as log:
        start = time.perf_counter()
        process = subprocess.Popen(list(map(str, command)), env=env, stdout=log, stderr=log, start_new_session=True)
        try:
            while True:
                if process.poll() is not None or time.perf_counter() - start > 300:
                    raise RuntimeError(f"{name} did not start:\n" + Path(log.name).read_text()[-3000:])
                with contextlib.suppress(OSError):
                    if urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).status == 200:
                        break
                time.sleep(0.5)
            yield process.pid
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(20)
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            time.sleep(1)


def loadgen(bodies: list[dict], concurrency: int, rate: float = 0, warmup: int = 0) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        requests, out = Path(tmp, "requests.jsonl"), Path(tmp, "out.json")
        requests.write_text("\n".join(map(json.dumps, bodies)))
        subprocess.run(["loadgen/build/loadgen", "--port", str(PORT), "--requests", requests, "--concurrency",
                        str(concurrency), "--rate", str(rate), "--warmup", str(warmup), "--out", out],
                       check=True, capture_output=True)
        return json.loads(out.read_text())


def answers(bodies: list[dict]) -> list[str]:
    return [a["text"] for a in loadgen(bodies, concurrency=8)["answers"]]


def measure_answers(files: dict[str, Path], incidents: list) -> dict:
    """Quality of every served version, and free against schema-constrained decoding."""
    out: dict = {"free": {}, "structured": {}, "base": {}}

    def bodies(template: str, structured: bool, **kw) -> list[dict]:
        return [request_body(render(x, template), structured, **kw) for x in incidents]

    for name in CONFIGS:
        with server(files["tuned"], name):
            out["free"][name] = {t: answers(bodies(t, False)) for t in ("plain", "shifted")}
            constrained = name in ("vLLM, 32-bit", "llama.cpp, Q8_0")
            if constrained:
                out["structured"][name] = {t: answers(bodies(t, True)) for t in ("plain", "shifted")}
            # Two checks: the OpenAI library gets what the C++ client got; the server builds the training prompt.
            sdk = OpenAI(base_url=f"http://127.0.0.1:{PORT}/v1", api_key="not-used")
            text = [render(x, "plain") for x in incidents[:20]]
            for kind in ("free", "structured") if constrained else ("free",):
                same = [ask(sdk, t, kind == "structured") == a for t, a in zip(text, out[kind][name]["plain"])]
                out.setdefault("same_as_openai_library", {})[f"{name}, {kind}"] = sum(same)
            usage = sdk.chat.completions.create(model="m", **request_body(text[0], False)).usage
            out.setdefault("prompt_tokens", {})[name] = usage.prompt_tokens
        print("answers", name, flush=True)
    with server(files["base"], "vLLM, 32-bit"):
        for kind, structured in (("free", False), ("structured", True)):
            out["base"][kind] = {"plain": answers(bodies("plain", structured, system=RULEBOOK))}
    _, tok = load(lora=False)
    out["prompt_tokens"]["training"] = len(tok(chat(tok, render(incidents[0], "plain")))["input_ids"])
    return out


def measure_load(files: Path, repeats: int) -> list[dict]:
    rng = np.random.default_rng([2026, 99])  # new incidents, only for speed
    incidents = [make_incident(rng) for _ in range(N_LOAD)]
    free, structured = ([request_body(render(x, "plain"), s) for x in incidents] for s in (False, True))
    rows = []
    for repeat in range(repeats):  # servers take turns, so a slow period of the machine does not hit only one
        for name in CONFIGS:
            with server(files, name) as group:
                loadgen(free[:32], concurrency=8)  # warm-up
                plan = [("closed", c, 0.0, free) for c in CONCURRENCY]
                plan += [("open", 32, r, free) for r in RATES] + [("closed, schema", 8, 0.0, structured)]
                for mode, concurrency, rate, bodies in plan:
                    run = loadgen(bodies, concurrency, rate, warmup=concurrency if structured is bodies else 0)
                    run.pop("answers")
                    rows.append({"server": name, "mode": mode, "repeat": repeat, **run})
                rows[-1]["memory_mb"] = memory_mb(group)
            print("load", repeat, name, flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--out", default="results/study2/serving.json")
    parser.add_argument("--split", default="test2", help="use val while developing")
    parser.add_argument("--repeats", type=int, default=REPEATS, help="rounds of the load test")
    args = parser.parse_args()
    torch.set_num_threads(4)
    files = {"tuned": MODELS / Path(args.adapter).name, "base": MODELS / "base"}
    export(args.adapter, files["tuned"])
    export(None, files["base"])
    size = {n: sum(f.stat().st_size for f in [files["tuned"] / p] if f.is_file()) for n, p in CONFIGS.items()}
    size["vLLM, 32-bit"] = (files["tuned"] / "hf/model.safetensors").stat().st_size
    result = {"adapter": args.adapter, "split": args.split, "size_mb": {k: round(v / 1e6, 1) for k, v in size.items()},
              "answers": measure_answers(files, make_split(args.split, 300))}
    Path(args.out).write_text(json.dumps(result, indent=1))
    result["load"] = measure_load(files["tuned"], args.repeats)
    Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
