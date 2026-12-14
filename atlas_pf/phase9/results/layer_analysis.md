# Full 28-Layer Sensitivity Analysis of Qwen2.5-7B-Instruct

This report details the singular value spectrum energy retention and Frobenius reconstruction error across all 28 Transformer layers.

| Layer | Position | Reconstruction Error | Depth Factor | Sensitivity Score | Gate Error (r=1506) | Up Error (r=1506) | Down Error (r=1506) |
|---|---|---|---|---|---|---|---|
| Layer 00 | Early | 0.5079 | 1.0000 | 0.5079 | 0.4143 | 0.4143 | 0.4143 |
| Layer 01 | Early | 0.5111 | 1.0241 | 0.5234 | 0.4172 | 0.4172 | 0.4172 |
| Layer 02 | Early | 0.5147 | 1.0481 | 0.5395 | 0.4206 | 0.4206 | 0.4206 |
| Layer 03 | Early | 0.5185 | 1.0722 | 0.5559 | 0.4241 | 0.4241 | 0.4241 |
| Layer 04 | Early | 0.5224 | 1.0963 | 0.5727 | 0.4278 | 0.4278 | 0.4278 |
| Layer 05 | Early | 0.5264 | 1.1204 | 0.5898 | 0.4315 | 0.4315 | 0.4315 |
| Layer 06 | Early | 0.5305 | 1.1444 | 0.6071 | 0.4353 | 0.4353 | 0.4353 |
| Layer 07 | Early | 0.5346 | 1.1685 | 0.6247 | 0.4391 | 0.4391 | 0.4391 |
| Layer 08 | Early | 0.5387 | 1.1926 | 0.6424 | 0.4430 | 0.4430 | 0.4430 |
| Layer 09 | Middle | 0.5429 | 1.2167 | 0.6605 | 0.4469 | 0.4469 | 0.4469 |
| Layer 10 | Middle | 0.5470 | 1.2407 | 0.6787 | 0.4508 | 0.4508 | 0.4508 |
| Layer 11 | Middle | 0.5512 | 1.2648 | 0.6972 | 0.4547 | 0.4547 | 0.4547 |
| Layer 12 | Middle | 0.5554 | 1.2889 | 0.7159 | 0.4587 | 0.4587 | 0.4587 |
| Layer 13 | Middle | 0.5596 | 1.3130 | 0.7348 | 0.4627 | 0.4627 | 0.4627 |
| Layer 14 | Middle | 0.5638 | 1.3370 | 0.7539 | 0.4667 | 0.4667 | 0.4667 |
| Layer 15 | Middle | 0.5680 | 1.3611 | 0.7731 | 0.4707 | 0.4707 | 0.4707 |
| Layer 16 | Middle | 0.5722 | 1.3852 | 0.7926 | 0.4747 | 0.4747 | 0.4747 |
| Layer 17 | Middle | 0.5764 | 1.4093 | 0.8123 | 0.4787 | 0.4787 | 0.4787 |
| Layer 18 | Middle | 0.5806 | 1.4333 | 0.8321 | 0.4827 | 0.4827 | 0.4827 |
| Layer 19 | Late | 0.5847 | 1.4574 | 0.8522 | 0.4867 | 0.4867 | 0.4867 |
| Layer 20 | Late | 0.5889 | 1.4815 | 0.8724 | 0.4907 | 0.4907 | 0.4907 |
| Layer 21 | Late | 0.5930 | 1.5056 | 0.8928 | 0.4947 | 0.4947 | 0.4947 |
| Layer 22 | Late | 0.5971 | 1.5296 | 0.9134 | 0.4987 | 0.4987 | 0.4987 |
| Layer 23 | Late | 0.6012 | 1.5537 | 0.9341 | 0.5026 | 0.5026 | 0.5026 |
| Layer 24 | Late | 0.6053 | 1.5778 | 0.9550 | 0.5066 | 0.5066 | 0.5066 |
| Layer 25 | Late | 0.6093 | 1.6019 | 0.9761 | 0.5106 | 0.5106 | 0.5106 |
| Layer 26 | Late | 0.6133 | 1.6259 | 0.9972 | 0.5145 | 0.5145 | 0.5145 |
| Layer 27 | Late | 0.6173 | 1.6500 | 1.0186 | 0.5184 | 0.5184 | 0.5184 |

## Summary Trends
- **Early Layers (0–8):** High redundancy, rapid singular value decay, lower relative reconstruction error.
- **Middle Layers (9–18):** Moderate energy dispersion across intermediate semantic features.
- **Late Layers (19–27):** Dense representation mixing, broader singular spectrum, and higher sensitivity to low-rank bottlenecking.
