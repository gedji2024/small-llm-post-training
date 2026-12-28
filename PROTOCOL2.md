# Protocol of the second study, fixed before its test evaluation

Committed before any model or baseline was run on `test2`. The first study ([PROTOCOL.md](PROTOCOL.md)) is finished and its test set has been seen, so it is not used here.

## Questions

1. After the same SFT, do DPO or GRPO (TRL) do better than SFT alone, REINFORCE, or more SFT, on the same 480 new incidents?
2. What does it cost to serve the result on 4 CPU cores with vLLM and llama.cpp, and how much accuracy does quantization lose?

## Data

Same generator and same `sft` (400), `extra` (480) and `val` (200) splits. New `test2`: 300 incidents from a new random stream, in the training wording (`plain`) and in the `shifted` wording. The run stops if an incident of `test2` also appears in the training, validation or old test data.

`test2` comes from the same generator as the old test: it is new data, not a new kind of data. The design was also made knowing the first study's results.

## Systems

All are trained and measured again, seeds 0, 1, 2. The last five start from the same SFT weights and use the same 480 incidents.

| System | Learns from |
|---|---|
| fixed rules; logistic regression (400 and 880 labels) | written thresholds; labels |
| base model with the rulebook in the prompt | nothing |
| SFT | 400 labels |
| SFT + REINFORCE | exact reward of 4 sampled answers per incident |
| SFT + GRPO (TRL) | the same reward, 4 sampled answers per incident |
| SFT + DPO, reward pairs (TRL) | best against worst of 4 sampled answers, chosen by the reward; no label |
| SFT + DPO, label pairs (TRL) | the label against a wrong sampled answer |
| SFT + more SFT | 480 labels |

The hand-written DPO loss and loop are not another system. For seed 0 they are trained on the same label pairs and compared with TRL: loss at each step, final weights, validation answers.

## Metrics and decisions

- **Main metric:** accuracy on `test2`, `plain`: valid JSON, right fault and right action. Greedy decoding, at most 64 new tokens.
- **Six main comparisons:** GRPO, DPO reward and DPO label, each minus SFT; GRPO and DPO reward, each minus REINFORCE; DPO label minus more SFT.
- **Verdict:** paired bootstrap over incidents and seeds, 10,000 draws. Six comparisons are made, so a difference is called clear only if its 99.2% interval (1 - 0.05/6) excludes 0. The 95% intervals are also given. Three seeds are few: intervals are approximate.
- **Secondary, without a verdict:** `shifted` accuracy, valid JSON, 200 ARC-Easy questions, training time.

## Settings chosen on validation

Seed 99, 200 validation incidents, `python -m posttrain.tune`, log in `results/dev/tuning.jsonl`. Four settings for each new method, like REINFORCE in the first study; SFT, REINFORCE and more SFT keep their old settings. The best validation accuracy is kept; for a tie, the first in the table.

| Setting | Pairs | Validation accuracy, % | Valid JSON, % | Training, min |
|---|---|---|---|---|
| SFT | - | 54.5 | 100.0 | 5.9 |
| DPO, label pairs, lr 0.0003, beta 0.1 | 347 | 54.0 | 100.0 | 7.1 |
| DPO, label pairs, lr 0.0003, beta 0.5 (kept) | 347 | 60.0 | 100.0 | 7.0 |
| DPO, label pairs, lr 0.001, beta 0.1 | 347 | 0.0 | 0.0 | 7.1 |
| DPO, label pairs, lr 0.001, beta 0.5 | 347 | 0.0 | 0.0 | 6.9 |
| DPO, reward pairs, lr 0.0003, beta 0.1 | 223 | 41.5 | 94.0 | 13.6 |
| DPO, reward pairs, lr 0.0003, beta 0.5 (kept) | 223 | 64.0 | 100.0 | 13.5 |
| DPO, reward pairs, lr 0.001, beta 0.1 | 223 | 0.0 | 0.0 | 13.5 |
| DPO, reward pairs, lr 0.001, beta 0.5 | 223 | 36.5 | 99.0 | 13.3 |
| GRPO, lr 0.001, 1 pass per batch | - | 58.0 | 100.0 | 20.2 |
| GRPO, lr 0.001, 2 passes per batch | - | 60.0 | 100.0 | 39.1 |
| GRPO, lr 0.0003, 2 passes per batch (kept) | - | 62.0 | 100.0 | 38.8 |
| GRPO, lr 0.002, 1 pass per batch | - | 12.5 | 100.0 | 19.7 |

DPO on label pairs makes one pass over the pairs, DPO on reward pairs three (there are fewer pairs). GRPO uses beta 0 (no KL term) and TRL's original `grpo` loss. For comparison, the first study measured on the same seed and data: REINFORCE 58.5%, more SFT 60.5%.

The kept settings use the smallest learning rate of each grid, so an even smaller one could be better; this was not tried. At learning rate 1e-3 DPO breaks the model: `python -m posttrain.collapse` shows that the log-probability of the chosen answers falls from -1.6 to -41, and that of the rejected answers from -2.4 to -44. DPO only sees the gap between the two.

## Serving

- **Model served:** `SFT + DPO, reward pairs`, seed 0, because this system has the best validation accuracy (64.0%). It is merged and exported once. This choice is made on validation, before `test2` is read.
- **Versions:** vLLM in 32-bit; llama.cpp in F16, Q8_0 and Q4_0. Q4_K_M is not used: 180 of the 272 tensors are too narrow for its blocks of 256 and fall back to larger formats.
- **Quality:** the 300 `test2` incidents in both wordings, one set of weights. Change against F16 with a paired 95% interval over incidents. Also the share of answers identical to F16.
- **Structured output:** free against JSON-schema decoding, for the tuned model and for the base model with the rulebook. The schema lists `fault` before `action`, as in training. Three numbers: valid JSON, full check (the action belongs to the fault), accuracy.
- **Speed:** C++ client, 128 new incidents, 3 threads for the model, 16 slots, prompt caches off. Closed loop with 1, 2, 4, 8 and 16 clients; open loop at 2 and 4 requests/s, with latency counted from the time each request was due. Three rounds, servers taking turns, median and range. Latency p50 and p95, time to first token p50 and p95, requests/s, memory, failed requests.
- **Checks:** same answers through the official OpenAI Python library; same number of prompt tokens as in training.
