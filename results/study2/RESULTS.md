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

Pairs found in 480 incidents, per seed: [194, 194, 218] from the reward, [323, 301, 329] from the labels.

Hand-written DPO against TRL on the real model, seed 0, 40 steps: largest loss gap 8.5e-06; final weights apart by 0.01% of the distance moved in training; 100.0% identical validation answers.
