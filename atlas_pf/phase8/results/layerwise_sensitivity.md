# ATLAS-PF Phase 8: Layer-wise Compression Sensitivity Profile

Evaluates relative activation L2 error distributions (Mean, Median, P90, P95) across depth:
- Early Layer (Layer 0)
- Middle Layer (Layer 13)
- Late Layer (Layer 27)

| Layer | Variant | Init Strategy | Mean Rel L2 Error | Median Rel L2 Error | P90 Rel L2 Error | P95 Rel L2 Error |
|---|---|---|---|---|---|---|
| Layer 0 | `reduced_energy` | Energy Truncation | 0.6088 | 0.6086 | 0.6451 | 0.6537 |
| Layer 0 | `reduced_random` | Random | 1.7883 | 1.7893 | 1.8863 | 1.9361 |
| Layer 0 | `reduced_reconstruction` | Reconstruction Opt | 0.7345 | 0.7337 | 0.7784 | 0.7946 |
| Layer 0 | `factorized_50_svd` | Truncated SVD | 0.5860 | 0.5853 | 0.6084 | 0.6129 |
| Layer 0 | `factorized_50_reconstruction` | Reconstruction Opt | 0.7373 | 0.7360 | 0.7816 | 0.7949 |
| Layer 0 | `factorized_70_svd` | Truncated SVD | 0.7731 | 0.7732 | 0.7957 | 0.8021 |
| Layer 0 | `factorized_84_svd` | Truncated SVD | 0.9070 | 0.9081 | 0.9224 | 0.9263 |
| Layer 13 | `reduced_energy` | Energy Truncation | 0.6575 | 0.6591 | 0.6975 | 0.7031 |
| Layer 13 | `reduced_random` | Random | 1.5426 | 1.5317 | 1.6636 | 1.7029 |
| Layer 13 | `reduced_reconstruction` | Reconstruction Opt | 0.7082 | 0.7084 | 0.7484 | 0.7608 |
| Layer 13 | `factorized_50_svd` | Truncated SVD | 0.7793 | 0.7795 | 0.8043 | 0.8116 |
| Layer 13 | `factorized_50_reconstruction` | Reconstruction Opt | 0.8154 | 0.8161 | 0.8414 | 0.8477 |
| Layer 13 | `factorized_70_svd` | Truncated SVD | 0.8956 | 0.8985 | 0.9172 | 0.9266 |
| Layer 13 | `factorized_84_svd` | Truncated SVD | 0.9517 | 0.9519 | 0.9661 | 0.9729 |
| Layer 27 | `reduced_energy` | Energy Truncation | 0.7107 | 0.7079 | 0.7695 | 0.7951 |
| Layer 27 | `reduced_random` | Random | 1.4962 | 1.4952 | 1.6205 | 1.6357 |
| Layer 27 | `reduced_reconstruction` | Reconstruction Opt | 0.7164 | 0.7135 | 0.7605 | 0.7706 |
| Layer 27 | `factorized_50_svd` | Truncated SVD | 0.8345 | 0.8415 | 0.8670 | 0.8708 |
| Layer 27 | `factorized_50_reconstruction` | Reconstruction Opt | 0.8554 | 0.8601 | 0.8919 | 0.8997 |
| Layer 27 | `factorized_70_svd` | Truncated SVD | 0.9340 | 0.9423 | 0.9600 | 0.9638 |
| Layer 27 | `factorized_84_svd` | Truncated SVD | 0.9729 | 0.9801 | 0.9925 | 0.9947 |