# small-llm-post-training

What do DPO and GRPO add to a small language model after supervised fine-tuning, and what does it cost to serve the result on a CPU?

Personal project, built with AI assistance. One 135M model, synthetic data, 4 CPU cores. This is a small study, not a tool for real use.

**Short answer.** GRPO was clearly better than supervised fine-tuning (SFT) alone. DPO with pairs chosen by the reward had the highest average, but this gain is not clear under the rule fixed in advance. DPO with labelled pairs was clearly worse than spending the same labels on more SFT. Simple rules still beat every language model. In serving, 8-bit weights lost nothing measurable, but 4-bit weights lost 22 points.

## Task and method

The model reads ten metrics and two log lines of one server and answers in JSON, for example `{"fault": "disk_full", "action": "rotate_logs"}`. There are ten classes. The reward is 1 if both fields are right, 0.1 for valid but wrong JSON, 0 otherwise.

- **Model:** [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) with LoRA, first fine-tuned on 400 labelled incidents.
- **Then one of five continuations**, from the same weights and on the same 480 new incidents:

| Continuation | Learns from | Code |
|---|---|---|
| REINFORCE | exact reward of 4 sampled answers | by hand |
| GRPO | the same reward, 4 sampled answers, each batch used twice | TRL |
| DPO, reward pairs | best against worst of 4 sampled answers | TRL |
| DPO, label pairs | the label against a wrong sampled answer | TRL |
| more SFT | the label | by hand |

- **DPO is also written by hand** ([`losses.py`](posttrain/losses.py), [`preferences.py`](posttrain/preferences.py)) and compared with TRL on the real model: same loss at each of 40 steps within 1e-5, and the same 200 validation answers.
- **Protocol:** test data, settings, six comparisons and the verdict rule were [committed](PROTOCOL2.md) before the test. The [first study](docs/FIRST_STUDY.md) had already used its test set, so this one has 300 new incidents.

## Results

Three seeds. Brackets are 95% bootstrap intervals over incidents and seeds. "Shifted" means the same incidents described in other words.

| System | New test, % | Each seed | Shifted wording, % | Valid JSON, % | ARC-Easy, % | Training, min |
|---|---|---|---|---|---|---|
| fixed rules | 99.0 [97.7, 100.0] | 99.0 | n/a | 100.0 | n/a | - |
| logistic regression, 400 labels | 98.3 [96.7, 99.7] | 98.3 | n/a | 100.0 | n/a | - |
| logistic regression, 880 labels | 98.7 [97.3, 99.7] | 98.7 | n/a | 100.0 | n/a | - |
| base model, rulebook prompt | 0.0 [0.0, 0.0] | 0.0 | 0.0 [0.0, 0.0] | 12.3 | 47.0 [40.0, 54.0] | - |
| SFT | 63.9 [57.4, 70.7] | 60.0, 69.3, 62.3 | 21.2 [13.0, 30.3] | 100.0 | 51.2 [44.3, 58.0] | 5.8 |
| SFT + REINFORCE | 63.2 [56.0, 70.3] | 62.7, 58.0, 69.0 | 22.6 [16.9, 28.7] | 100.0 | 47.8 [41.0, 54.5] | 5.6 |
| SFT + GRPO | 70.7 [64.3, 76.4] | 66.0, 73.0, 73.0 | 23.6 [15.4, 33.7] | 100.0 | 51.0 [44.2, 57.7] | 38.4 |
| SFT + DPO, reward pairs | 73.4 [67.4, 79.1] | 77.3, 74.0, 69.0 | 25.3 [10.6, 48.3] | 99.6 | 49.5 [42.5, 56.3] | 12.2 |
| SFT + DPO, label pairs | 62.3 [55.1, 69.4] | 62.7, 56.3, 68.0 | 16.7 [4.7, 26.7] | 99.3 | 51.0 [44.2, 57.8] | 11.7 |
| SFT + more SFT | 70.1 [61.3, 77.7] | 73.0, 61.7, 75.7 | 20.6 [10.8, 34.4] | 100.0 | 50.0 [42.8, 57.0] | 2.4 |

| Paired difference, points | New test, 95% | Interval used for the verdict (99.2%) | Verdict | Shifted wording, 95% |
|---|---|---|---|---|
| SFT + GRPO minus SFT | +6.8 [+2.2, +11.8] | [+0.6, +13.8] | clearly better | +2.3 [-2.3, +7.0] |
| SFT + DPO, reward pairs minus SFT | +9.6 [+2.6, +17.8] | [+0.0, +21.3] | no clear difference | +4.1 [-6.6, +18.3] |
| SFT + DPO, label pairs minus SFT | -1.6 [-12.8, +8.4] | [-17.7, +11.3] | no clear difference | -4.6 [-10.1, +1.6] |
| SFT + GRPO minus SFT + REINFORCE | +7.4 [+1.0, +15.2] | [-0.4, +19.1] | no clear difference | +1.0 [-5.1, +7.4] |
| SFT + DPO, reward pairs minus SFT + REINFORCE | +10.2 [+0.9, +19.6] | [-3.0, +22.1] | no clear difference | +2.8 [-9.9, +21.0] |
| SFT + DPO, label pairs minus SFT + more SFT | -7.8 [-12.3, -3.0] | [-14.1, -1.3] | clearly worse | -3.9 [-11.3, +5.3] |

- **"Clear" means that the 99.2% interval excludes 0**, because six comparisons are made. For DPO with reward pairs its lower end is exactly 0.0, so by this rule the gain is not clear.
- **DPO can destroy the model.** On validation, three of the four runs at learning rate 1e-3 ended at 0%. DPO only sees the gap between two answers: the gap grew while the probability of both answers collapsed ([log](results/dev/dpo_collapse.json)).
- **No method fixes the wording problem:** accuracy stays between 17% and 25% on shifted wording.
- **GRPO was the slowest.** TRL trains on every sampled answer, twice here; the hand-written REINFORCE skips answers with no gradient.

### Serving

One model, chosen on validation before the test (DPO, reward pairs, seed 0), is merged, converted to GGUF, quantized and served through an OpenAI-compatible API.

| Served version | File, MB | New test, % | Change against F16, points | Same answer as F16, % | Shifted wording, % |
|---|---|---|---|---|---|
| vLLM, 32-bit | 538 | 77.3 [72.3, 82.0] | +0.0 [+0.0, +0.0] | 100.0 | 50.0 [44.3, 55.7] |
| llama.cpp, F16 | 271 | 77.3 [72.3, 82.0] | - | 100.0 | 50.0 [44.3, 55.7] |
| llama.cpp, Q8_0 | 145 | 77.3 [72.3, 82.0] | +0.0 [-1.3, +1.3] | 97.3 | 50.7 [45.0, 56.3] |
| llama.cpp, Q4_0 | 92 | 55.0 [49.3, 60.7] | -22.3 [-27.7, -17.3] | 62.0 | 29.7 [24.7, 34.7] |

| Load summary | 1 client: requests/s; p50 / p95, ms | 4 clients: requests/s; p50 / p95, ms | 16 clients: requests/s; p50 / p95, ms | Memory, MB |
|---|---|---|---|---|
| vLLM, 32-bit | 1.2; 831 / 958 | 3.2; 1256 / 1451 | 5.6; 2805 / 3383 | 3657 |
| llama.cpp, F16 | 2.8; 355 / 400 | 2.9; 1378 / 1586 | 4.6; 3468 / 4405 | 688 |
| llama.cpp, Q8_0 | 3.1; 322 / 379 | 3.1; 1253 / 1515 | 4.0; 3996 / 5201 | 568 |
| llama.cpp, Q4_0 | 4.0; 244 / 296 | 4.0; 979 / 1201 | 5.3; 2964 / 3984 | 577 |

- **Test quantization before using it.** Q4_0 lost 22 points, and its answers still looked normal. In a rehearsal with another adapter (SFT, seed 99) the loss was under 1 point, so it depends on the weights.
- **llama.cpp against vLLM.** Alone, a request is answered 2.3 to 3.4 times faster by llama.cpp, with 5 to 6 times less memory. With 16 clients vLLM serves the most requests per second. 32-bit vLLM and 16-bit llama.cpp gave the same 300 answers.
- **A JSON schema guarantees form, not truth.** With it, the base model goes from 12% to 100% valid JSON and stays at 0% accuracy. For the tuned model, valid JSON goes from 98.7% to 100% and accuracy from 77.3% to 79.7% (vLLM).

- **A bug the measurements found.** The C++ client first sorted JSON keys, so the schema forced `action` before `fault`, the reverse of training. In a rehearsal on validation data, accuracy fell from 53% to 7% while every answer was still valid JSON. The client now keeps the order, and a test checks it.

The load comes from a [C++20 client](loadgen/) (threads, streaming, CMake, tests, ThreadSanitizer). It has a closed loop, and an open loop where latency starts when a request was due. All tables, including the open loop and time to first token, are in [`RESULTS.md`](results/study2/RESULTS.md).

## Limits

- One tiny model, one synthetic task, three seeds. This says nothing general about DPO against GRPO.
- Only four settings were tried per new method, and the kept learning rates are at the edge of the grid.
- The five continuations do not get equal information or equal compute.
- The new test comes from the same generator as the training data.
- Quantization is measured on one set of weights. Speed is measured on one shared 4-core virtual machine without a GPU; vLLM is mainly made for GPUs, uses a generic model path here, and its scheduler takes part of a fourth core.
- The rules were written with knowledge of the generator, which favours them.

## Run it

Needs Linux on x86-64 with AVX-512, Python 3.11+, `uv`, a C++20 compiler, 8 GB of RAM and about 10 GB of disk.

```bash
make test        # Python tests
make reproduce   # install, train 3 seeds, build, serve and measure: about 7 hours on 4 cores
make report      # only recompute the tables from the saved answers
make tune        # settings search on validation, about 4 hours
```

A rerun of seed 0 from a clean folder is described in [`rerun.txt`](results/study2/rerun.txt).

MLflow logs each run in a local SQLite file; the tables do not depend on it.

## Licences

Code: MIT. SmolLM2-135M-Instruct: [Apache-2.0](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct). ARC-Easy: [CC BY-SA 4.0](https://huggingface.co/datasets/allenai/ai2_arc), downloaded at run time. Tools: TRL and vLLM (Apache-2.0), llama.cpp, cpp-httplib and nlohmann/json (MIT); none is copied here.
