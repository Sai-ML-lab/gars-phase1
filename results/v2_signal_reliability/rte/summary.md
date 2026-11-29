# Signal reliability against layer-ablation importance

Spearman correlation between each layer score and the validation-loss rise when
that layer's LoRA update is removed (mean ± sample SD over seeds 42, 123, 999).

| Signal | Spearman rho | Partial rho, depth controlled |
| --- | ---: | ---: |
| gradient | +0.142 ± 0.116 | +0.145 ± 0.246 |
| activation_lora_output | +0.131 ± 0.165 | +0.085 ± 0.163 |
| activation_input | -0.009 ± 0.343 | -0.011 ± 0.345 |
| spectral_entropy | -0.184 ± 0.170 | -0.240 ± 0.155 |
| spectral_flatness | -0.112 ± 0.193 | -0.089 ± 0.174 |
| depth | +0.091 ± 0.168 | n/a |

Cross-seed agreement of the ablation profile: mean pairwise rho +0.347 ± 0.328.

Descriptive only: 12 layers per seed, validation-split reference, no significance claim.
