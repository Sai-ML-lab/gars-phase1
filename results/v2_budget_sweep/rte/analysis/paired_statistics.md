# Budget sweep: aggregate metrics and paired tests

## Fraction kept: 0.60

| Method | A/B parameters | Accuracy | Macro-F1 | Loss |
| --- | ---: | ---: | ---: | ---: |
| activation_gars | 708096 | 0.8303 ± 0.0108 | 0.8283 ± 0.0118 | 0.4459 ± 0.0107 |
| depth_monotone_gars | 708096 | 0.8315 ± 0.0127 | 0.8295 ± 0.0137 | 0.4452 ± 0.0102 |
| gars | 708096 | 0.8315 ± 0.0127 | 0.8295 ± 0.0137 | 0.4455 ± 0.0105 |
| global_singular_value | 708096 | 0.8303 ± 0.0144 | 0.8283 ± 0.0156 | 0.4459 ± 0.0113 |
| parent | n/a | 0.8315 ± 0.0127 | 0.8295 ± 0.0137 | 0.4444 ± 0.0094 |
| small_lora_r19 | 700416 | 0.8147 ± 0.0163 | 0.8112 ± 0.0180 | 0.4550 ± 0.0274 |
| uniform_local_energy | 708096 | 0.8315 ± 0.0127 | 0.8293 ± 0.0138 | 0.4484 ± 0.0128 |

gars minus comparator, pooled over seeds (95% bootstrap CI over examples); McNemar min Holm-adjusted p over seeds.

| Comparator | Accuracy diff [CI] | Loss diff [CI] | Discordant (sum) | Min Holm p |
| --- | ---: | ---: | ---: | ---: |
| activation_gars | +0.0012 [+0.0000, +0.0036] | -0.00046 [-0.00110, +0.00017] | 1 | 1.000 |
| depth_monotone_gars | +0.0000 [+0.0000, +0.0000] | +0.00026 [-0.00016, +0.00070] | 0 | 1.000 |
| global_singular_value | +0.0012 [+0.0000, +0.0036] | -0.00048 [-0.00136, +0.00037] | 1 | 1.000 |
| parent | +0.0000 [+0.0000, +0.0000] | +0.00115 [+0.00006, +0.00224] | 0 | 1.000 |
| small_lora_r19 | +0.0168 [+0.0012, +0.0337] | -0.01053 [-0.03207, +0.01149] | 44 | 1.000 |
| uniform_local_energy | +0.0000 [-0.0048, +0.0048] | -0.00319 [-0.00536, -0.00104] | 4 | 1.000 |

## Fraction kept: 0.40

| Method | A/B parameters | Accuracy | Macro-F1 | Loss |
| --- | ---: | ---: | ---: | ---: |
| activation_gars | 471552 | 0.8291 ± 0.0146 | 0.8270 ± 0.0156 | 0.4468 ± 0.0119 |
| depth_monotone_gars | 471552 | 0.8291 ± 0.0127 | 0.8270 ± 0.0138 | 0.4462 ± 0.0109 |
| gars | 471552 | 0.8303 ± 0.0144 | 0.8283 ± 0.0156 | 0.4463 ± 0.0112 |
| global_singular_value | 471552 | 0.8303 ± 0.0130 | 0.8283 ± 0.0138 | 0.4455 ± 0.0097 |
| parent | n/a | 0.8315 ± 0.0127 | 0.8295 ± 0.0137 | 0.4444 ± 0.0094 |
| uniform_local_energy | 471552 | 0.8303 ± 0.0108 | 0.8280 ± 0.0117 | 0.4514 ± 0.0145 |

gars minus comparator, pooled over seeds (95% bootstrap CI over examples); McNemar min Holm-adjusted p over seeds.

| Comparator | Accuracy diff [CI] | Loss diff [CI] | Discordant (sum) | Min Holm p |
| --- | ---: | ---: | ---: | ---: |
| activation_gars | +0.0012 [-0.0024, +0.0060] | -0.00060 [-0.00185, +0.00065] | 3 | 1.000 |
| depth_monotone_gars | +0.0012 [+0.0000, +0.0036] | +0.00008 [-0.00018, +0.00034] | 1 | 1.000 |
| global_singular_value | +0.0000 [-0.0048, +0.0048] | +0.00074 [-0.00089, +0.00243] | 4 | 1.000 |
| parent | -0.0012 [-0.0036, +0.0000] | +0.00203 [-0.00089, +0.00507] | 1 | 1.000 |
| uniform_local_energy | +0.0000 [-0.0084, +0.0084] | -0.00545 [-0.01105, +0.00005] | 12 | 1.000 |

## Fraction kept: 0.25

| Method | A/B parameters | Accuracy | Macro-F1 | Loss |
| --- | ---: | ---: | ---: | ---: |
| activation_gars | 294912 | 0.8279 ± 0.0116 | 0.8257 ± 0.0125 | 0.4487 ± 0.0118 |
| depth_monotone_gars | 294912 | 0.8279 ± 0.0127 | 0.8258 ± 0.0138 | 0.4477 ± 0.0126 |
| gars | 294912 | 0.8291 ± 0.0110 | 0.8270 ± 0.0121 | 0.4481 ± 0.0131 |
| global_singular_value | 294912 | 0.8291 ± 0.0146 | 0.8270 ± 0.0156 | 0.4466 ± 0.0105 |
| parent | n/a | 0.8315 ± 0.0127 | 0.8295 ± 0.0137 | 0.4444 ± 0.0094 |
| small_lora_r8 | 294912 | 0.7653 ± 0.0063 | 0.7585 ± 0.0066 | 0.4907 ± 0.0153 |
| uniform_local_energy | 294912 | 0.8267 ± 0.0125 | 0.8242 ± 0.0130 | 0.4518 ± 0.0161 |

gars minus comparator, pooled over seeds (95% bootstrap CI over examples); McNemar min Holm-adjusted p over seeds.

| Comparator | Accuracy diff [CI] | Loss diff [CI] | Discordant (sum) | Min Holm p |
| --- | ---: | ---: | ---: | ---: |
| activation_gars | +0.0012 [-0.0024, +0.0060] | -0.00075 [-0.00289, +0.00137] | 3 | 1.000 |
| depth_monotone_gars | +0.0012 [+0.0000, +0.0036] | +0.00040 [-0.00034, +0.00110] | 1 | 1.000 |
| global_singular_value | +0.0000 [-0.0036, +0.0036] | +0.00150 [-0.00079, +0.00391] | 2 | 1.000 |
| parent | -0.0024 [-0.0084, +0.0036] | +0.00400 [-0.00100, +0.00903] | 6 | 1.000 |
| small_lora_r8 | +0.0638 [+0.0325, +0.0951] | -0.04303 [-0.09185, +0.00597] | 109 | 0.017 |
| uniform_local_energy | +0.0024 [-0.0084, +0.0132] | -0.00424 [-0.01050, +0.00190] | 20 | 1.000 |

## Fraction kept: 0.15

| Method | A/B parameters | Accuracy | Macro-F1 | Loss |
| --- | ---: | ---: | ---: | ---: |
| activation_gars | 176640 | 0.8267 ± 0.0144 | 0.8242 ± 0.0150 | 0.4544 ± 0.0262 |
| depth_monotone_gars | 176640 | 0.8279 ± 0.0146 | 0.8254 ± 0.0154 | 0.4526 ± 0.0186 |
| gars | 176640 | 0.8291 ± 0.0127 | 0.8267 ± 0.0137 | 0.4534 ± 0.0184 |
| global_singular_value | 176640 | 0.8267 ± 0.0144 | 0.8246 ± 0.0154 | 0.4471 ± 0.0106 |
| parent | n/a | 0.8315 ± 0.0127 | 0.8295 ± 0.0137 | 0.4444 ± 0.0094 |
| uniform_local_energy | 176640 | 0.8291 ± 0.0083 | 0.8269 ± 0.0087 | 0.4458 ± 0.0189 |

gars minus comparator, pooled over seeds (95% bootstrap CI over examples); McNemar min Holm-adjusted p over seeds.

| Comparator | Accuracy diff [CI] | Loss diff [CI] | Discordant (sum) | Min Holm p |
| --- | ---: | ---: | ---: | ---: |
| activation_gars | +0.0024 [-0.0036, +0.0096] | -0.00117 [-0.00453, +0.00218] | 8 | 1.000 |
| depth_monotone_gars | +0.0012 [-0.0024, +0.0048] | +0.00076 [-0.00065, +0.00223] | 3 | 1.000 |
| global_singular_value | +0.0024 [-0.0060, +0.0108] | +0.00651 [+0.00173, +0.01139] | 12 | 1.000 |
| parent | -0.0024 [-0.0120, +0.0072] | +0.00976 [+0.00025, +0.01933] | 16 | 1.000 |
| uniform_local_energy | +0.0000 [-0.0096, +0.0085] | +0.00733 [+0.00045, +0.01462] | 20 | 1.000 |

## Fraction kept: 0.10

| Method | A/B parameters | Accuracy | Macro-F1 | Loss |
| --- | ---: | ---: | ---: | ---: |
| activation_gars | 118272 | 0.8267 ± 0.0063 | 0.8243 ± 0.0065 | 0.4533 ± 0.0331 |
| depth_monotone_gars | 118272 | 0.8315 ± 0.0075 | 0.8295 ± 0.0078 | 0.4460 ± 0.0188 |
| gars | 118272 | 0.8303 ± 0.0096 | 0.8281 ± 0.0102 | 0.4476 ± 0.0184 |
| global_singular_value | 118272 | 0.8267 ± 0.0144 | 0.8246 ± 0.0151 | 0.4508 ± 0.0130 |
| parent | n/a | 0.8315 ± 0.0127 | 0.8295 ± 0.0137 | 0.4444 ± 0.0094 |
| uniform_local_energy | 118272 | 0.8327 ± 0.0055 | 0.8306 ± 0.0059 | 0.4447 ± 0.0202 |

gars minus comparator, pooled over seeds (95% bootstrap CI over examples); McNemar min Holm-adjusted p over seeds.

| Comparator | Accuracy diff [CI] | Loss diff [CI] | Discordant (sum) | Min Holm p |
| --- | ---: | ---: | ---: | ---: |
| activation_gars | +0.0036 [-0.0036, +0.0108] | -0.00577 [-0.00987, -0.00184] | 9 | 1.000 |
| depth_monotone_gars | -0.0012 [-0.0048, +0.0024] | +0.00157 [-0.00072, +0.00382] | 3 | 1.000 |
| global_singular_value | +0.0036 [-0.0048, +0.0132] | -0.00312 [-0.00873, +0.00228] | 11 | 1.000 |
| parent | -0.0012 [-0.0132, +0.0120] | +0.00428 [-0.00841, +0.01662] | 25 | 1.000 |
| uniform_local_energy | -0.0024 [-0.0060, +0.0000] | +0.00293 [-0.00009, +0.00597] | 2 | 1.000 |
