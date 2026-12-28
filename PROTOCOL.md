# Protocol, fixed before the final test evaluation

Committed before any model or baseline was run on the test set.

## Question

After a short supervised LoRA fine-tuning (SFT) of a very small language model, does REINFORCE with an exact reward improve held-out accuracy? Does it do better than spending the same new incidents on more SFT?

## Data

Synthetic incidents made by `posttrain/incidents.py`, with one independent random stream per split:

| Split | Incidents | Use |
|---|---|---|
| sft | 400 | first SFT, all systems |
| extra | 480 | either REINFORCE (reward only) or more SFT (labels) |
| val | 200 | every choice of setting |
| test | 300 | one final evaluation, in the training wording (`plain`) and in new wording (`shifted`) |

The run stops if an incident of one split (all metrics, or full prompt) also appears in another. The shifted wording was written before training and never used to choose anything.

## Systems

1. Fixed rules on the structured fields. The thresholds were written with knowledge of the generator, so this baseline is close to the best possible score.
2. Logistic regression on the structured fields, with 400 and with 880 labels.
3. Base model with the full rulebook in the prompt, and the same with 3 examples.
4. SFT: LoRA rank 16, 3 epochs on `sft`, learning rate 2e-3, batch 8.
5. SFT + REINFORCE: one pass over `extra`, 4 sampled answers per incident, leave-one-out baseline, learning rate 1e-3, batch 16.
6. SFT + more SFT: one pass over `extra` with labels, learning rate 1e-3, batch 8.

Systems 5 and 6 start from the same SFT weights. Fine-tuned models get a short prompt without the rulebook. Final seeds: 0, 1, 2. Tuning used seed 99.

## Metrics

- Main: accuracy, i.e. the whole answer is valid JSON and both fault and action are right. Greedy decoding, at most 64 new tokens.
- Main comparisons: 5 minus 4, and 5 minus 6, on the `plain` test. A 95% interval that contains 0 is reported as "no clear difference".
- Secondary: valid JSON rate, `shifted` accuracy, training time.
- Forgetting: accuracy on 200 ARC-Easy test questions (highest log-probability per token) and number of 20 general questions answered with incident-style JSON.
- Intervals: percentile bootstrap, 10,000 draws, resampling incidents and seeds, paired for differences. Three seeds are few, so intervals are approximate.

## Choices made on validation (seed 99, 200 incidents)

Logs in `results/dev/`. The first SFT reached 54.5%.

| Continuation | Incidents | Validation accuracy |
|---|---|---|
| REINFORCE, lr 3e-4, batch 8 | 240 | 51.5% |
| REINFORCE, lr 1e-3, batch 8 | 240 | 51.5% |
| REINFORCE, lr 5e-4, batch 8 | 480 | 54.5% |
| REINFORCE, lr 1e-3, batch 16 (kept) | 480 | 58.5% |
| More SFT, lr 1e-3, batch 8 | 240 | 66.0% |
| More SFT, lr 1e-3, batch 8 (kept) | 480 | 60.5% |

The 480-incident version of more SFT is kept although it scored lower than 240, so that systems 5 and 6 see the same incidents. REINFORCE had four settings tried and more SFT only two data sizes, so tuning favours REINFORCE. An earlier SFT trial (learning rate 1e-3, before metric values were rounded in the prompt) reached 56%.
