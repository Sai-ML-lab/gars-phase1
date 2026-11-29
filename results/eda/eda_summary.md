# GLUE exploratory data analysis

## RTE

| Split | Examples | Label balance | Median pair tokens | p95 | Max | Truncated at 256 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| train | 2490 | entailment 50.2%, not_entailment 49.8% | 53 | 151 | 286 | 1 (0.04%) |
| validation | 277 | entailment 52.7%, not_entailment 47.3% | 51 | 152 | 243 | 0 (0.00%) |

Exact duplicate pairs shared by train and validation: 0.

## MRPC

| Split | Examples | Label balance | Median pair tokens | p95 | Max | Truncated at 256 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| train | 3668 | not_equivalent 32.6%, equivalent 67.4% | 51 | 71 | 102 | 0 (0.00%) |
| validation | 408 | not_equivalent 31.6%, equivalent 68.4% | 52 | 70 | 81 | 0 (0.00%) |

Exact duplicate pairs shared by train and validation: 0.
