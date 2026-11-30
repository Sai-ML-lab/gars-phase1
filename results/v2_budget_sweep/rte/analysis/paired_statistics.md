# Budget sweep: aggregate metrics and paired tests

## Fraction kept: 0.60

| Method | A/B parameters | Accuracy | Macro-F1 | Loss (per example) |
| --- | ---: | ---: | ---: | ---: |
| activation_gars | 708096 | 0.8303 ± 0.0108 | 0.8283 ± 0.0118 | 0.4489 ± 0.0118 |
| depth_monotone_gars | 708096 | 0.8315 ± 0.0127 | 0.8295 ± 0.0137 | 0.4482 ± 0.0113 |
| gars | 708096 | 0.8315 ± 0.0127 | 0.8295 ± 0.0137 | 0.4484 ± 0.0115 |
| global_singular_value | 708096 | 0.8303 ± 0.0144 | 0.8283 ± 0.0156 | 0.4489 ± 0.0124 |
| parent | n/a | 0.8315 ± 0.0127 | 0.8295 ± 0.0137 | 0.4473 ± 0.0106 |
| small_lora_r19 | 700416 | 0.8147 ± 0.0163 | 0.8112 ± 0.0180 | 0.4590 ± 0.0282 |
| uniform_local_energy | 708096 | 0.8315 ± 0.0127 | 0.8293 ± 0.0138 | 0.4516 ± 0.0138 |

gars minus comparator. Differences and 95% CIs: paired bootstrap over the validation examples: each example's difference is averaged over seeds and the examples (277 on RTE) are resampled. McNemar: exact test run separately for each seed (277 pairs), Holm-adjusted over all comparator x seed tests at this fraction; per-seed values are listed as seed:only-reference-correct/only-comparator-correct:Holm p. Study-wide Holm p adjusts over all 81 tests at every fraction.

| Comparator | Accuracy diff [CI] | Loss diff [CI] | Discordant (sum) | Min Holm p | Min study-wide Holm p | Per-seed McNemar |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| activation_gars | +0.0012 [+0.0000, +0.0036] | -0.00046 [-0.00110, +0.00017] | 1 | 1.000 | 1.000 | 42:0/0:1.000; 123:1/0:1.000; 999:0/0:1.000 |
| depth_monotone_gars | +0.0000 [+0.0000, +0.0000] | +0.00026 [-0.00016, +0.00070] | 0 | 1.000 | 1.000 | 42:0/0:1.000; 123:0/0:1.000; 999:0/0:1.000 |
| global_singular_value | +0.0012 [+0.0000, +0.0036] | -0.00048 [-0.00136, +0.00037] | 1 | 1.000 | 1.000 | 42:1/0:1.000; 123:0/0:1.000; 999:0/0:1.000 |
| parent | +0.0000 [+0.0000, +0.0000] | +0.00115 [+0.00006, +0.00224] | 0 | 1.000 | 1.000 | 42:0/0:1.000; 123:0/0:1.000; 999:0/0:1.000 |
| small_lora_r19 | +0.0168 [+0.0012, +0.0337] | -0.01053 [-0.03207, +0.01149] | 44 | 1.000 | 1.000 | 42:9/3:1.000; 123:10/6:1.000; 999:10/6:1.000 |
| uniform_local_energy | +0.0000 [-0.0048, +0.0048] | -0.00319 [-0.00536, -0.00104] | 4 | 1.000 | 1.000 | 42:1/1:1.000; 123:1/1:1.000; 999:0/0:1.000 |

## Fraction kept: 0.40

| Method | A/B parameters | Accuracy | Macro-F1 | Loss (per example) |
| --- | ---: | ---: | ---: | ---: |
| activation_gars | 471552 | 0.8291 ± 0.0146 | 0.8270 ± 0.0156 | 0.4499 ± 0.0131 |
| depth_monotone_gars | 471552 | 0.8291 ± 0.0127 | 0.8270 ± 0.0138 | 0.4492 ± 0.0120 |
| gars | 471552 | 0.8303 ± 0.0144 | 0.8283 ± 0.0156 | 0.4493 ± 0.0123 |
| global_singular_value | 471552 | 0.8303 ± 0.0130 | 0.8283 ± 0.0138 | 0.4486 ± 0.0108 |
| parent | n/a | 0.8315 ± 0.0127 | 0.8295 ± 0.0137 | 0.4473 ± 0.0106 |
| uniform_local_energy | 471552 | 0.8303 ± 0.0108 | 0.8280 ± 0.0117 | 0.4548 ± 0.0159 |

gars minus comparator. Differences and 95% CIs: paired bootstrap over the validation examples: each example's difference is averaged over seeds and the examples (277 on RTE) are resampled. McNemar: exact test run separately for each seed (277 pairs), Holm-adjusted over all comparator x seed tests at this fraction; per-seed values are listed as seed:only-reference-correct/only-comparator-correct:Holm p. Study-wide Holm p adjusts over all 81 tests at every fraction.

| Comparator | Accuracy diff [CI] | Loss diff [CI] | Discordant (sum) | Min Holm p | Min study-wide Holm p | Per-seed McNemar |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| activation_gars | +0.0012 [-0.0024, +0.0060] | -0.00060 [-0.00185, +0.00065] | 3 | 1.000 | 1.000 | 42:0/0:1.000; 123:1/1:1.000; 999:1/0:1.000 |
| depth_monotone_gars | +0.0012 [+0.0000, +0.0036] | +0.00008 [-0.00019, +0.00034] | 1 | 1.000 | 1.000 | 42:0/0:1.000; 123:1/0:1.000; 999:0/0:1.000 |
| global_singular_value | +0.0000 [-0.0048, +0.0048] | +0.00074 [-0.00089, +0.00243] | 4 | 1.000 | 1.000 | 42:0/1:1.000; 123:1/1:1.000; 999:1/0:1.000 |
| parent | -0.0012 [-0.0036, +0.0000] | +0.00203 [-0.00089, +0.00507] | 1 | 1.000 | 1.000 | 42:0/1:1.000; 123:0/0:1.000; 999:0/0:1.000 |
| uniform_local_energy | +0.0000 [-0.0084, +0.0084] | -0.00545 [-0.01105, +0.00005] | 12 | 1.000 | 1.000 | 42:1/2:1.000; 123:2/1:1.000; 999:3/3:1.000 |

## Fraction kept: 0.25

| Method | A/B parameters | Accuracy | Macro-F1 | Loss (per example) |
| --- | ---: | ---: | ---: | ---: |
| activation_gars | 294912 | 0.8279 ± 0.0116 | 0.8257 ± 0.0125 | 0.4520 ± 0.0128 |
| depth_monotone_gars | 294912 | 0.8279 ± 0.0127 | 0.8258 ± 0.0138 | 0.4509 ± 0.0137 |
| gars | 294912 | 0.8291 ± 0.0110 | 0.8270 ± 0.0121 | 0.4513 ± 0.0141 |
| global_singular_value | 294912 | 0.8291 ± 0.0146 | 0.8270 ± 0.0156 | 0.4498 ± 0.0114 |
| parent | n/a | 0.8315 ± 0.0127 | 0.8295 ± 0.0137 | 0.4473 ± 0.0106 |
| small_lora_r8 | 294912 | 0.7653 ± 0.0063 | 0.7585 ± 0.0066 | 0.4943 ± 0.0162 |
| uniform_local_energy | 294912 | 0.8267 ± 0.0125 | 0.8242 ± 0.0130 | 0.4555 ± 0.0171 |

gars minus comparator. Differences and 95% CIs: paired bootstrap over the validation examples: each example's difference is averaged over seeds and the examples (277 on RTE) are resampled. McNemar: exact test run separately for each seed (277 pairs), Holm-adjusted over all comparator x seed tests at this fraction; per-seed values are listed as seed:only-reference-correct/only-comparator-correct:Holm p. Study-wide Holm p adjusts over all 81 tests at every fraction.

| Comparator | Accuracy diff [CI] | Loss diff [CI] | Discordant (sum) | Min Holm p | Min study-wide Holm p | Per-seed McNemar |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| activation_gars | +0.0012 [-0.0024, +0.0060] | -0.00075 [-0.00289, +0.00137] | 3 | 1.000 | 1.000 | 42:1/1:1.000; 123:0/0:1.000; 999:1/0:1.000 |
| depth_monotone_gars | +0.0012 [+0.0000, +0.0036] | +0.00040 [-0.00034, +0.00110] | 1 | 1.000 | 1.000 | 42:1/0:1.000; 123:0/0:1.000; 999:0/0:1.000 |
| global_singular_value | +0.0000 [-0.0036, +0.0036] | +0.00150 [-0.00079, +0.00391] | 2 | 1.000 | 1.000 | 42:1/0:1.000; 123:0/1:1.000; 999:0/0:1.000 |
| parent | -0.0024 [-0.0084, +0.0036] | +0.00400 [-0.00100, +0.00903] | 6 | 1.000 | 1.000 | 42:1/1:1.000; 123:1/2:1.000; 999:0/1:1.000 |
| small_lora_r8 | +0.0638 [+0.0325, +0.0951] | -0.04303 [-0.09184, +0.00597] | 109 | 0.017 | 0.076 | 42:19/6:0.234; 123:32/10:0.017; 999:30/12:0.135 |
| uniform_local_energy | +0.0024 [-0.0084, +0.0132] | -0.00424 [-0.01050, +0.00190] | 20 | 1.000 | 1.000 | 42:4/2:1.000; 123:5/3:1.000; 999:2/4:1.000 |

## Fraction kept: 0.15

| Method | A/B parameters | Accuracy | Macro-F1 | Loss (per example) |
| --- | ---: | ---: | ---: | ---: |
| activation_gars | 176640 | 0.8267 ± 0.0144 | 0.8242 ± 0.0150 | 0.4582 ± 0.0274 |
| depth_monotone_gars | 176640 | 0.8279 ± 0.0146 | 0.8254 ± 0.0154 | 0.4563 ± 0.0197 |
| gars | 176640 | 0.8291 ± 0.0127 | 0.8267 ± 0.0137 | 0.4570 ± 0.0196 |
| global_singular_value | 176640 | 0.8267 ± 0.0144 | 0.8246 ± 0.0154 | 0.4505 ± 0.0116 |
| parent | n/a | 0.8315 ± 0.0127 | 0.8295 ± 0.0137 | 0.4473 ± 0.0106 |
| uniform_local_energy | 176640 | 0.8291 ± 0.0083 | 0.8269 ± 0.0087 | 0.4497 ± 0.0197 |

gars minus comparator. Differences and 95% CIs: paired bootstrap over the validation examples: each example's difference is averaged over seeds and the examples (277 on RTE) are resampled. McNemar: exact test run separately for each seed (277 pairs), Holm-adjusted over all comparator x seed tests at this fraction; per-seed values are listed as seed:only-reference-correct/only-comparator-correct:Holm p. Study-wide Holm p adjusts over all 81 tests at every fraction.

| Comparator | Accuracy diff [CI] | Loss diff [CI] | Discordant (sum) | Min Holm p | Min study-wide Holm p | Per-seed McNemar |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| activation_gars | +0.0024 [-0.0036, +0.0096] | -0.00117 [-0.00453, +0.00218] | 8 | 1.000 | 1.000 | 42:2/1:1.000; 123:2/2:1.000; 999:1/0:1.000 |
| depth_monotone_gars | +0.0012 [-0.0024, +0.0048] | +0.00076 [-0.00065, +0.00223] | 3 | 1.000 | 1.000 | 42:1/0:1.000; 123:1/1:1.000; 999:0/0:1.000 |
| global_singular_value | +0.0024 [-0.0060, +0.0108] | +0.00651 [+0.00173, +0.01139] | 12 | 1.000 | 1.000 | 42:2/1:1.000; 123:1/1:1.000; 999:4/3:1.000 |
| parent | -0.0024 [-0.0120, +0.0072] | +0.00976 [+0.00025, +0.01933] | 16 | 1.000 | 1.000 | 42:2/3:1.000; 123:2/3:1.000; 999:3/3:1.000 |
| uniform_local_energy | +0.0000 [-0.0096, +0.0085] | +0.00733 [+0.00045, +0.01462] | 20 | 1.000 | 1.000 | 42:2/3:1.000; 123:6/4:1.000; 999:2/3:1.000 |

## Fraction kept: 0.10

| Method | A/B parameters | Accuracy | Macro-F1 | Loss (per example) |
| --- | ---: | ---: | ---: | ---: |
| activation_gars | 118272 | 0.8267 ± 0.0063 | 0.8243 ± 0.0065 | 0.4573 ± 0.0341 |
| depth_monotone_gars | 118272 | 0.8315 ± 0.0075 | 0.8295 ± 0.0078 | 0.4500 ± 0.0196 |
| gars | 118272 | 0.8303 ± 0.0096 | 0.8281 ± 0.0102 | 0.4515 ± 0.0191 |
| global_singular_value | 118272 | 0.8267 ± 0.0144 | 0.8246 ± 0.0151 | 0.4547 ± 0.0137 |
| parent | n/a | 0.8315 ± 0.0127 | 0.8295 ± 0.0137 | 0.4473 ± 0.0106 |
| uniform_local_energy | 118272 | 0.8327 ± 0.0055 | 0.8306 ± 0.0059 | 0.4486 ± 0.0210 |

gars minus comparator. Differences and 95% CIs: paired bootstrap over the validation examples: each example's difference is averaged over seeds and the examples (277 on RTE) are resampled. McNemar: exact test run separately for each seed (277 pairs), Holm-adjusted over all comparator x seed tests at this fraction; per-seed values are listed as seed:only-reference-correct/only-comparator-correct:Holm p. Study-wide Holm p adjusts over all 81 tests at every fraction.

| Comparator | Accuracy diff [CI] | Loss diff [CI] | Discordant (sum) | Min Holm p | Min study-wide Holm p | Per-seed McNemar |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| activation_gars | +0.0036 [-0.0036, +0.0108] | -0.00577 [-0.00987, -0.00184] | 9 | 1.000 | 1.000 | 42:1/2:1.000; 123:0/0:1.000; 999:5/1:1.000 |
| depth_monotone_gars | -0.0012 [-0.0048, +0.0024] | +0.00157 [-0.00072, +0.00382] | 3 | 1.000 | 1.000 | 42:1/2:1.000; 123:0/0:1.000; 999:0/0:1.000 |
| global_singular_value | +0.0036 [-0.0048, +0.0132] | -0.00312 [-0.00873, +0.00228] | 11 | 1.000 | 1.000 | 42:2/0:1.000; 123:1/3:1.000; 999:4/1:1.000 |
| parent | -0.0012 [-0.0132, +0.0120] | +0.00428 [-0.00841, +0.01662] | 25 | 1.000 | 1.000 | 42:3/3:1.000; 123:5/8:1.000; 999:4/2:1.000 |
| uniform_local_energy | -0.0024 [-0.0060, +0.0000] | +0.00293 [-0.00009, +0.00597] | 2 | 1.000 | 1.000 | 42:0/2:1.000; 123:0/0:1.000; 999:0/0:1.000 |

