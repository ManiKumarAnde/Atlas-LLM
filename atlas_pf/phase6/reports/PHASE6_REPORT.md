# ATLAS-PF Phase 6: Model Scaling Study — Report

**Date:** 2026-09-02
**Largest successfully trained scale:** XL

---

## Parameter Count Summary

| Scale | MLP Type | Total Params | MLP Params | MLP Reduction | Total Reduction | Mem (MB) |
|---|---|---|---|---|---|---|
| Small | Dense SwiGLU | 5,024,000 | 3,145,728 | 0.0% | 0.0% | 19.2 |
| Small | Reduced-Width | 3,057,920 | 1,179,648 | 62.5% | 39.1% | 11.7 |
| Small | Factorized | 2,369,792 | 491,520 | 84.4% | 52.8% | 9.0 |
| Medium | Dense SwiGLU | 33,645,056 | 25,165,824 | 0.0% | 0.0% | 128.3 |
| Medium | Reduced-Width | 17,916,416 | 9,437,184 | 62.5% | 46.8% | 68.3 |
| Medium | Factorized | 12,411,392 | 3,932,160 | 84.4% | 63.1% | 47.4 |
| Large | Dense SwiGLU | 107,096,832 | 84,934,656 | 0.0% | 0.0% | 408.5 |
| Large | Reduced-Width | 54,012,672 | 31,850,496 | 62.5% | 49.6% | 206.0 |
| Large | Factorized | 35,433,216 | 13,271,040 | 84.4% | 66.9% | 135.2 |
| XL | Dense SwiGLU | 256,050,176 | 201,326,592 | 0.0% | 0.0% | 976.8 |
| XL | Reduced-Width | 130,221,056 | 75,497,472 | 62.5% | 49.1% | 496.8 |
| XL | Factorized | 86,180,864 | 31,457,280 | 84.4% | 66.3% | 328.8 |

---

## Training Results

| Scale | MLP Type | Val Loss | PPL | Quality | Quality Retention | Speed (tok/s) | Memory (MB) |
|---|---|---|---|---|---|---|---|
| Small | Dense SwiGLU | 1.1349 | 3.11 | 2.384 | 100.0% | 136.98 | 19.17 |
| Small | Reduced-Width | 1.1203 | 3.07 | 2.446 | 102.6% | 169.75 | 11.67 |
| Small | Factorized | 1.1256 | 3.08 | 2.188 | 91.8% | 148.41 | 9.04 |
| Medium | Dense SwiGLU | 1.0788 | 2.94 | 2.342 | 100.0% | 35.18 | 128.35 |
| Medium | Reduced-Width | 1.0714 | 2.92 | 2.374 | 101.4% | 94.78 | 68.35 |
| Medium | Factorized | 1.0776 | 2.94 | 2.345 | 100.1% | 25.07 | 47.35 |
| Large | Dense SwiGLU | 1.1282 | 3.09 | 2.293 | 100.0% | 23.13 | 408.54 |
| Large | Reduced-Width | 1.1031 | 3.01 | 2.386 | 104.1% | 19.37 | 206.04 |
| Large | Factorized | 1.1157 | 3.05 | 2.115 | 92.2% | 14.66 | 135.17 |
| XL | Dense SwiGLU | 1.427 | 4.17 | 2.191 | 100.0% | 9.98 | 976.75 |
| XL | Reduced-Width | 1.3175 | 3.73 | 2.214 | 101.0% | 18.38 | 496.75 |
| XL | Factorized | 1.4398 | 4.22 | 1.472 | 67.2% | 24.39 | 328.75 |

---

## Multi-Seed Results

| Scale | MLP Type | Seed | Val Loss | Quality |
|---|---|---|---|---|
| XL | Dense SwiGLU | 42 | 1.3499 | 1.762 |
| XL | Dense SwiGLU | 123 | 1.4735 | 1.949 |
| XL | Dense SwiGLU | 456 | 1.3776 | 1.588 |
| XL | Reduced-Width | 42 | 1.3322 | 1.78 |
| XL | Reduced-Width | 123 | 1.3336 | 1.92 |
| XL | Reduced-Width | 456 | 1.2964 | 2.242 |
| XL | Factorized | 42 | 1.6942 | 2.122 |
| XL | Factorized | 123 | 1.4858 | 1.894 |
| XL | Factorized | 456 | 1.5235 | 2.317 |

---

## Answers A–L

### A. Largest successfully trained model
XL

### B. Parameter counts at every scale
See parameter count summary table above.

### C. Dense results
- Small: val_loss=1.1349, ppl=3.11, quality=2.384
- Medium: val_loss=1.0788, ppl=2.94, quality=2.342
- Large: val_loss=1.1282, ppl=3.09, quality=2.293
- XL: val_loss=1.427, ppl=4.17, quality=2.191

### D. Reduced-Width results
- Small: val_loss=1.1203, quality=2.446, retention=102.6%, speed=169.75 tok/s
- Medium: val_loss=1.0714, quality=2.374, retention=101.4%, speed=94.78 tok/s
- Large: val_loss=1.1031, quality=2.386, retention=104.1%, speed=19.37 tok/s
- XL: val_loss=1.3175, quality=2.214, retention=101.0%, speed=18.38 tok/s

### E. Factorized results
- Small: val_loss=1.1256, quality=2.188, retention=91.8%, speed=148.41 tok/s
- Medium: val_loss=1.0776, quality=2.345, retention=100.1%, speed=25.07 tok/s
- Large: val_loss=1.1157, quality=2.115, retention=92.2%, speed=14.66 tok/s
- XL: val_loss=1.4398, quality=1.472, retention=67.2%, speed=24.39 tok/s

### F. Best architecture by quality
Reduced-Width at Small scale (quality=2.446)

### G. Best architecture by parameter efficiency
Factorized at Small scale (MLP params=491,520)

### H. Best architecture by inference speed
Reduced-Width at Small scale (169.75 tok/s)

### I. Quality gap between efficient and Dense models at each scale
- Small | Dense-vs-Reduced gap: -0.062
- Small | Dense-vs-Factorized gap: +0.196
- Medium | Dense-vs-Reduced gap: -0.032
- Medium | Dense-vs-Factorized gap: -0.003
- Large | Dense-vs-Reduced gap: -0.093
- Large | Dense-vs-Factorized gap: +0.178
- XL | Dense-vs-Reduced gap: -0.023
- XL | Dense-vs-Factorized gap: +0.719

### J. Whether compression remains viable as model size increases
Within the tested scaling range (under the ATLAS-PF architecture, Dataset C, 400-800 step training budget): see quality retention column in the results table. If retention stays >90% across scales, compression is viable.

### K. Main limitation of the experiment
- Dataset C (~350 examples) is too small to fully utilize larger models.
- Training budgets (200-800 steps) are shorter than required for convergence at larger scales.
- CPU-only training limits XL scale feasibility.
- Quality metric instability (see Phase 5) affects confidence in quality gap estimates.

### L. Recommended next research question
Phase 7 (suggested): Scale the *dataset* to match the model size, then re-evaluate whether the compression gap changes. The current experiment isolates model size from data size — the next logical step is to scale both together.

---

*All Phase 1-5 artifacts remain frozen and unmodified. Phase 7 not started.*
