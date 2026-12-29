| System | New test, % | Each seed | Shifted wording, % | Training, min |
|---|---|---|---|---|
| fixed rules | 99.0 [97.7, 100.0] | 99.0 | n/a | - |
| logistic regression, 400 labels | 98.3 [96.7, 99.7] | 98.3 | n/a | - |
| logistic regression, 880 labels | 98.7 [97.3, 99.7] | 98.7 | n/a | - |
| base model, rulebook prompt | 0.0 [0.0, 0.0] | 0.0 | 0.0 [0.0, 0.0] | - |
| SFT | 63.9 [57.4, 70.7] | 60.0, 69.3, 62.3 | 21.2 [13.0, 30.3] | 5.8 |
| SFT + REINFORCE | 63.2 [56.0, 70.3] | 62.7, 58.0, 69.0 | 22.6 [16.9, 28.7] | 5.6 |
| SFT + GRPO | 70.7 [64.3, 76.4] | 66.0, 73.0, 73.0 | 23.6 [15.4, 33.7] | 38.4 |
| SFT + DPO, reward pairs | 73.4 [67.4, 79.1] | 77.3, 74.0, 69.0 | 25.3 [10.6, 48.3] | 12.2 |
| SFT + DPO, label pairs | 62.3 [55.1, 69.4] | 62.7, 56.3, 68.0 | 16.7 [4.7, 26.7] | 11.7 |
| SFT + more SFT | 70.1 [61.3, 77.7] | 73.0, 61.7, 75.7 | 20.6 [10.8, 34.4] | 2.4 |

| Paired difference, points | New test, 95% | 99.2% interval | Verdict |
|---|---|---|---|
| SFT + GRPO minus SFT | +6.8 [+2.2, +11.8] | [+0.6, +13.8] | clearly better |
| SFT + DPO, reward pairs minus SFT | +9.6 [+2.6, +17.8] | [+0.0, +21.3] | no clear difference |
| SFT + DPO, label pairs minus SFT | -1.6 [-12.8, +8.4] | [-17.7, +11.3] | no clear difference |
| SFT + GRPO minus SFT + REINFORCE | +7.4 [+1.0, +15.2] | [-0.4, +19.1] | no clear difference |
| SFT + DPO, reward pairs minus SFT + REINFORCE | +10.2 [+0.9, +19.6] | [-3.0, +22.1] | no clear difference |
| SFT + DPO, label pairs minus SFT + more SFT | -7.8 [-12.3, -3.0] | [-14.1, -1.3] | clearly worse |

| Other measurements | Valid JSON, % | ARC-Easy, % |
|---|---|---|
| base model, rulebook prompt | 12.3 | 47.0 [40.0, 54.0] |
| SFT | 100.0 | 51.2 [44.3, 58.0] |
| SFT + REINFORCE | 100.0 | 47.8 [41.0, 54.5] |
| SFT + GRPO | 100.0 | 51.0 [44.2, 57.7] |
| SFT + DPO, reward pairs | 99.6 | 49.5 [42.5, 56.3] |
| SFT + DPO, label pairs | 99.3 | 51.0 [44.2, 57.8] |
| SFT + more SFT | 100.0 | 50.0 [42.8, 57.0] |

| Paired difference, points | Shifted wording, 95% |
|---|---|
| SFT + GRPO minus SFT | +2.3 [-2.3, +7.0] |
| SFT + DPO, reward pairs minus SFT | +4.1 [-6.6, +18.3] |
| SFT + DPO, label pairs minus SFT | -4.6 [-10.1, +1.6] |
| SFT + GRPO minus SFT + REINFORCE | +1.0 [-5.1, +7.4] |
| SFT + DPO, reward pairs minus SFT + REINFORCE | +2.8 [-9.9, +21.0] |
| SFT + DPO, label pairs minus SFT + more SFT | -3.9 [-11.3, +5.3] |

Pairs found in 480 incidents, per seed: [194, 194, 218] from the reward, [323, 301, 329] from the labels.

Hand-written DPO against TRL on the real model, seed 0, 40 steps: largest loss gap 8.5e-06; final weights apart by 0.01% of the distance moved in training; 100.0% identical validation answers.

| Served version | File, MB | New test, % | Change against F16, points | Same answer as F16, % | Shifted wording, % |
|---|---|---|---|---|---|
| vLLM, 32-bit | 538 | 77.3 [72.3, 82.0] | +0.0 [+0.0, +0.0] | 100.0 | 50.0 [44.3, 55.7] |
| llama.cpp, F16 | 271 | 77.3 [72.3, 82.0] | - | 100.0 | 50.0 [44.3, 55.7] |
| llama.cpp, Q8_0 | 145 | 77.3 [72.3, 82.0] | +0.0 [-1.3, +1.3] | 97.3 | 50.7 [45.0, 56.3] |
| llama.cpp, Q4_0 | 92 | 55.0 [49.3, 60.7] | -22.3 [-27.7, -17.3] | 62.0 | 29.7 [24.7, 34.7] |

| Structured output | Valid JSON, % | Passes the full check, % | Accuracy, % |
|---|---|---|---|
| base model, vLLM, free | 12.3 | 0.0 | 0.0 [0.0, 0.0] |
| base model, vLLM, JSON schema | 100.0 | 8.0 | 0.0 [0.0, 0.0] |
| tuned, vLLM, 32-bit, free | 98.7 | 97.3 | 77.3 [72.3, 82.0] |
| tuned, vLLM, 32-bit, JSON schema | 100.0 | 100.0 | 79.7 [75.0, 84.3] |
| tuned, vLLM, 32-bit, shifted wording, free | 97.0 | 96.3 | 50.0 [44.3, 55.7] |
| tuned, vLLM, 32-bit, shifted wording, JSON schema | 100.0 | 100.0 | 52.3 [46.7, 58.0] |
| tuned, llama.cpp, Q8_0, free | 99.0 | 97.7 | 77.3 [72.3, 82.0] |
| tuned, llama.cpp, Q8_0, JSON schema | 100.0 | 100.0 | 79.3 [74.7, 84.0] |
| tuned, llama.cpp, Q8_0, shifted wording, free | 97.7 | 97.0 | 50.7 [45.0, 56.3] |
| tuned, llama.cpp, Q8_0, shifted wording, JSON schema | 100.0 | 100.0 | 52.3 [46.7, 58.0] |

| Load (median of 3 runs, min-max) | Clients | Requests/s | Output tokens/s | Latency p50, ms | Latency p95, ms | First token p50, ms | First token p95, ms |
|---|---|---|---|---|---|---|---|
| vLLM, 32-bit | 1 | 1.2 (1.2-1.2) | 24 (24-24) | 831 (824-845) | 958 (946-960) | 136 (134-137) | 173 (169-179) |
| vLLM, 32-bit | 2 | 2.0 (1.9-2.0) | 39 (38-40) | 1018 (986-1044) | 1173 (1100-1213) | 170 (165-171) | 269 (261-277) |
| vLLM, 32-bit | 4 | 3.2 (3.0-3.2) | 63 (60-64) | 1256 (1232-1276) | 1451 (1397-1632) | 178 (174-197) | 356 (355-436) |
| vLLM, 32-bit | 8 | 4.4 (4.4-4.6) | 88 (87-90) | 1786 (1739-1793) | 2168 (2027-2171) | 289 (278-293) | 822 (812-846) |
| vLLM, 32-bit | 16 | 5.6 (5.6-5.7) | 111 (111-113) | 2805 (2781-2821) | 3383 (3330-3504) | 449 (445-502) | 1495 (1486-1526) |
| llama.cpp, F16 | 1 | 2.8 (2.8-2.8) | 55 (55-55) | 355 (355-359) | 400 (399-403) | 154 (154-155) | 180 (171-184) |
| llama.cpp, F16 | 2 | 2.8 (2.8-2.8) | 55 (55-56) | 715 (714-722) | 833 (833-870) | 175 (174-176) | 316 (278-317) |
| llama.cpp, F16 | 4 | 2.9 (2.9-3.0) | 58 (58-60) | 1378 (1323-1387) | 1586 (1554-1639) | 220 (220-220) | 458 (434-534) |
| llama.cpp, F16 | 8 | 3.3 (3.2-3.4) | 66 (64-68) | 2374 (2326-2463) | 2956 (2834-3024) | 395 (382-412) | 964 (871-1185) |
| llama.cpp, F16 | 16 | 4.6 (4.5-4.7) | 91 (90-92) | 3468 (3419-3489) | 4405 (4163-4461) | 600 (599-622) | 2307 (2227-2419) |
| llama.cpp, Q8_0 | 1 | 3.1 (3.0-3.1) | 61 (59-62) | 322 (317-329) | 379 (361-398) | 180 (180-185) | 229 (211-256) |
| llama.cpp, Q8_0 | 2 | 3.1 (3.0-3.1) | 60 (60-62) | 653 (645-660) | 770 (712-825) | 194 (194-197) | 355 (354-356) |
| llama.cpp, Q8_0 | 4 | 3.1 (3.1-3.2) | 62 (62-64) | 1253 (1241-1284) | 1515 (1471-1546) | 229 (228-235) | 559 (542-654) |
| llama.cpp, Q8_0 | 8 | 3.4 (3.4-3.5) | 67 (67-69) | 2356 (2311-2394) | 2881 (2841-2911) | 449 (430-451) | 1008 (933-1120) |
| llama.cpp, Q8_0 | 16 | 4.0 (3.9-4.2) | 79 (77-82) | 3996 (3890-4132) | 5201 (4862-5402) | 684 (679-722) | 3122 (2581-3170) |
| llama.cpp, Q4_0 | 1 | 4.0 (3.9-4.0) | 84 (81-84) | 244 (242-249) | 296 (275-299) | 139 (139-140) | 154 (154-163) |
| llama.cpp, Q4_0 | 2 | 3.9 (3.8-3.9) | 81 (80-82) | 506 (505-509) | 596 (584-625) | 150 (150-151) | 277 (246-280) |
| llama.cpp, Q4_0 | 4 | 4.0 (4.0-4.0) | 83 (83-84) | 979 (978-980) | 1201 (1194-1270) | 178 (176-182) | 340 (317-428) |
| llama.cpp, Q4_0 | 8 | 4.2 (4.2-4.3) | 89 (88-90) | 1832 (1817-1871) | 2351 (2311-2351) | 340 (336-342) | 845 (709-983) |
| llama.cpp, Q4_0 | 16 | 5.3 (5.2-5.3) | 111 (110-112) | 2964 (2914-2992) | 3984 (3974-4095) | 622 (606-643) | 2002 (1938-2054) |
| vLLM, 32-bit | 8, JSON schema | 4.5 (4.4-4.5) | 88 (86-89) | 1751 (1748-1811) | 2126 (2112-2158) | 281 (276-289) | 818 (735-869) |
| llama.cpp, F16 | 8, JSON schema | 3.4 (3.3-3.4) | 66 (65-66) | 2376 (2346-2413) | 2832 (2813-2901) | 406 (391-420) | 877 (856-1150) |
| llama.cpp, Q8_0 | 8, JSON schema | 3.5 (3.3-3.5) | 68 (66-69) | 2349 (2309-2414) | 2787 (2765-2948) | 440 (422-454) | 1332 (1307-1391) |
| llama.cpp, Q4_0 | 8, JSON schema | 4.3 (4.3-4.4) | 85 (84-86) | 1849 (1806-1861) | 2205 (2193-2292) | 335 (333-338) | 784 (628-1090) |
| vLLM, 32-bit | 2 requests/s arrive | 2.0 (2.0-2.0) | 39 (39-39) | 1010 (977-1010) | 1253 (1210-1303) | 157 (152-161) | 202 (191-204) |
| vLLM, 32-bit | 4 requests/s arrive | 3.9 (3.9-3.9) | 78 (78-78) | 1482 (1439-1519) | 1774 (1672-2132) | 167 (160-171) | 212 (193-225) |
| llama.cpp, F16 | 2 requests/s arrive | 2.0 (2.0-2.0) | 40 (40-40) | 363 (360-365) | 429 (427-440) | 157 (156-158) | 193 (191-203) |
| llama.cpp, F16 | 4 requests/s arrive | 3.9 (3.9-3.9) | 77 (77-78) | 3043 (2969-3051) | 3514 (3299-3520) | 241 (237-244) | 287 (281-289) |
| llama.cpp, Q8_0 | 2 requests/s arrive | 2.0 (2.0-2.0) | 40 (40-40) | 333 (326-337) | 397 (395-398) | 189 (184-190) | 250 (248-250) |
| llama.cpp, Q8_0 | 4 requests/s arrive | 3.9 (3.9-3.9) | 77 (77-77) | 3750 (3523-3789) | 4224 (4032-4465) | 281 (255-323) | 419 (296-498) |
| llama.cpp, Q4_0 | 2 requests/s arrive | 2.0 (2.0-2.0) | 42 (42-42) | 254 (253-258) | 322 (318-332) | 143 (142-145) | 183 (178-197) |
| llama.cpp, Q4_0 | 4 requests/s arrive | 4.0 (4.0-4.0) | 83 (83-84) | 878 (741-1015) | 1523 (1440-1691) | 162 (160-172) | 205 (193-206) |

| Load summary | 1 client: requests/s; p50 / p95, ms | 4 clients: requests/s; p50 / p95, ms | 16 clients: requests/s; p50 / p95, ms | Memory, MB |
|---|---|---|---|---|
| vLLM, 32-bit | 1.2; 831 / 958 | 3.2; 1256 / 1451 | 5.6; 2805 / 3383 | 3657 |
| llama.cpp, F16 | 2.8; 355 / 400 | 2.9; 1378 / 1586 | 4.6; 3468 / 4405 | 688 |
| llama.cpp, Q8_0 | 3.1; 322 / 379 | 3.1; 1253 / 1515 | 4.0; 3996 / 5201 | 568 |
| llama.cpp, Q4_0 | 4.0; 244 / 296 | 4.0; 979 / 1201 | 5.3; 2964 / 3984 | 577 |

Server memory under load, MB: vLLM, 32-bit: 3657, llama.cpp, F16: 688, llama.cpp, Q8_0: 568, llama.cpp, Q4_0: 577. Failed requests in all load runs: 0 of 12288.

Checks: answers identical through the OpenAI Python library, out of 20: {'vLLM, 32-bit, free': 20, 'vLLM, 32-bit, structured': 20, 'llama.cpp, F16, free': 20, 'llama.cpp, Q8_0, free': 19, 'llama.cpp, Q8_0, structured': 20, 'llama.cpp, Q4_0, free': 20}; prompt tokens: {'vLLM, 32-bit': 165, 'llama.cpp, F16': 165, 'llama.cpp, Q8_0': 165, 'llama.cpp, Q4_0': 165, 'training': 165}.
