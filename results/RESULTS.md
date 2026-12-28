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

| Forgetting check | ARC-Easy, % | General questions answered with JSON, out of 20 |
|---|---|---|
| base model | 47.0 [40.0, 54.0] | 0 |
| SFT | 51.2 [44.3, 58.0] | 0, 0, 0 |
| SFT + REINFORCE | 47.8 [41.0, 54.5] | 0, 0, 0 |
| SFT + more SFT | 50.0 [42.8, 57.0] | 0, 0, 0 |

| Exploratory: test accuracy, % | Fault visible in the logs | Metrics only |
|---|---|---|
| SFT | 91.6 | 33.1 |
| SFT + REINFORCE | 87.2 | 35.1 |
| SFT + more SFT | 91.4 | 52.1 |

REINFORCE answers that carried a gradient: 1272 of 5760 (22%).
