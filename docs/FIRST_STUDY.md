# First study: SFT and REINFORCE

Can a 135M language model learn a small diagnosis task on 4 CPU threads, and does reinforcement learning add anything after supervised fine-tuning?

Personal project, built with AI assistance. All incidents are synthetic. This is a small study, not a tool for real use. The second study is described in the [main README](../README.md).

**Short answer: on this task, no.** REINFORCE showed no clear gain over supervised fine-tuning (SFT). Spending the same new incidents on more SFT, with labels, was clearly better than REINFORCE. Simple rules and logistic regression beat every language model by a wide margin.

## Task

The model reads ten metrics and two log lines of one server and answers in JSON, for example `{"fault": "disk_full", "action": "rotate_logs"}`. There are ten classes. The reward is exact: 1 if fault and action are right, 0.1 if the JSON is valid but wrong, 0 otherwise. Symptoms can be weak, half of the faults leave no log line, and half of the incidents have a harmless drift in another metric.

Fault types and actions are adapted from my [ops-agent](https://github.com/gedji2024/ops-agent) project.

## Method

- **Model:** [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), with LoRA (rank 16) from PEFT.
- **SFT:** 400 labelled incidents, 3 epochs.
- **Then one of two continuations**, from the same weights and on the same 480 new incidents:
  - **REINFORCE:** sample 4 answers per incident; the baseline of each answer is the mean reward of the 3 others. The model never sees the label, only the reward.
  - **More SFT:** learn from the 480 labels.
- **Losses** are written by hand in [`losses.py`](../posttrain/losses.py). Tests check SFT against PyTorch and Transformers, and check that the REINFORCE gradient, averaged over every possible draw, equals the exact policy gradient.
- **Protocol:** splits, settings, metrics and comparisons were [committed](../PROTOCOL.md) before the only test evaluation. All tuning used validation data.

## Results

300 test incidents, 3 seeds for the fine-tuned models. Brackets are 95% bootstrap intervals over incidents and seeds.

| System | Test accuracy, % | Shifted wording, % | Valid JSON, % (test / shifted) | Training, min |
|---|---|---|---|---|
| fixed rules | 98.7 [97.3, 99.7] | n/a | n/a | - |
| logistic regression, 400 labels | 99.0 [97.7, 100.0] | n/a | n/a | - |
| logistic regression, 880 labels | 98.7 [97.3, 99.7] | n/a | n/a | - |
| base, rulebook prompt | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 11.7 / 0.7 | - |
| base, rulebook + 3 examples | 8.3 [5.3, 11.7] | 8.7 [5.7, 12.0] | 99.7 / 100.0 | - |
| SFT | 59.4 [53.8, 65.0] | 22.7 [15.1, 30.7] | 100.0 / 100.0 | 5.9 |
| SFT + REINFORCE | 58.6 [51.7, 65.2] | 23.7 [18.0, 29.2] | 100.0 / 99.9 | 5.7 |
| SFT + more SFT | 69.8 [60.0, 78.3] | 22.4 [13.3, 34.7] | 100.0 / 100.0 | 2.4 |

| Paired difference, points | Test | Shifted wording | ARC-Easy |
|---|---|---|---|
| SFT + REINFORCE minus SFT | -0.9 [-9.0, +5.9] | +1.0 [-5.0, +6.3] | -3.3 [-6.7, -0.2] |
| SFT + more SFT minus SFT | +10.3 [-1.3, +20.7] | -0.2 [-7.3, +6.3] | -1.2 [-4.0, +2.0] |
| SFT + REINFORCE minus SFT + more SFT | -11.2 [-17.3, -4.4] | +1.2 [-8.8, +10.6] | -2.2 [-5.2, +1.0] |
| SFT minus base | - | - | +4.2 [-0.5, +8.8] |
| SFT + REINFORCE minus base | - | - | +0.8 [-3.5, +5.0] |
| SFT + more SFT minus base | - | - | +3.0 [-1.7, +7.5] |

- **REINFORCE minus SFT:** the interval contains 0, so there is no clear difference. Only 1272 of 5760 sampled answers (22%) carried a gradient; for the others, all 4 samples had the same reward.
- **More SFT minus SFT:** the average is higher, but the interval also contains 0.
- **The base model fails.** With 3 examples it repeats the answer of the last one almost every time, which is chance level for ten classes.
- **Valid JSON is not understanding.** Fine-tuning brings valid JSON to about 100%, while accuracy drops to about 23% when the same incidents are worded differently.

An exploratory look, done after the test, shows where the errors are: the models do well when a log line names the problem and poorly when they must read the numbers (this second group includes healthy servers).

| Exploratory: test accuracy, % | Fault line in the logs | No fault line |
|---|---|---|
| SFT | 91.6 | 33.1 |
| SFT + REINFORCE | 87.2 | 35.1 |
| SFT + more SFT | 91.4 | 52.1 |

**Forgetting:** no clear loss against the base model on 200 ARC-Easy questions. After REINFORCE the score is slightly lower than after SFT. No general question got a JSON answer.

| Forgetting check | ARC-Easy, % | General questions answered with JSON, out of 20 |
|---|---|---|
| base model | 47.0 [40.0, 54.0] | 0 |
| SFT | 51.2 [44.3, 58.0] | 0, 0, 0 |
| SFT + REINFORCE | 47.8 [41.0, 54.5] | 0, 0, 0 |
| SFT + more SFT | 50.0 [42.8, 57.0] | 0, 0, 0 |

## Limits

- The comparison of continuations is not equal in information: SFT sees labels, REINFORCE only sees rewards. It is not equal in compute either: REINFORCE took more than twice as long, with half as many weight updates.
- One tiny model, one synthetic task, three seeds, one short pass of REINFORCE. This says nothing general about reinforcement learning for larger models.
- The rules were written with knowledge of the generator, which favours them. The rules and logistic regression read structured fields, so they do not face the wording change.
- The base model gets a different, longer prompt than the fine-tuned models.
- The forgetting check is small and would miss a modest loss.
- Not done: DPO, PPO, larger models, retrieval, GPU training, real incident data.

## Run it

Needs Linux, Python 3.11+, 8 GB of RAM and `make`. The full run took about 80 minutes on 4 CPU threads.

```bash
make study1      # install, test, train 3 seeds, evaluate, write results/
make test
```

Another CPU can give slightly different numbers. All model answers are in [`results/predictions.json`](../results/predictions.json).

## Licences

Code: MIT. SmolLM2-135M-Instruct: [Apache-2.0](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct). ARC-Easy: [CC BY-SA 4.0](https://huggingface.co/datasets/allenai/ai2_arc), downloaded at run time and not copied here.
