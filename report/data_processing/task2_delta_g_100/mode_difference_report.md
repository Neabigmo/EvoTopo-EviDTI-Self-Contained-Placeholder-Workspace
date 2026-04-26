# 四模式差异性报告

- fold: 1
- delta_g_only: True
- sample_limit: 100
- split_ratios: train=0.80, val=0.10, test=0.10

| left | right | shared | same | diff | agreement | train_jaccard | val_jaccard | test_jaccard |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| coldboth | ligand_scaffold | 100 | 64 | 36 | 0.640000 | 0.666667 | 0.000000 | 0.000000 |
| coldboth | protein_cluster | 100 | 63 | 37 | 0.630000 | 0.632653 | 0.052632 | 0.000000 |
| coldboth | random | 100 | 68 | 32 | 0.680000 | 0.684211 | 0.111111 | 0.052632 |
| ligand_scaffold | protein_cluster | 100 | 66 | 34 | 0.660000 | 0.649485 | 0.000000 | 0.176471 |
| ligand_scaffold | random | 100 | 70 | 30 | 0.700000 | 0.702128 | 0.111111 | 0.111111 |
| protein_cluster | random | 100 | 62 | 38 | 0.620000 | 0.632653 | 0.000000 | 0.000000 |
