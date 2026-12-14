# ATLAS-PF

**ATLAS-PF** (*Parameter-Efficient Feed-Forward / Transformer Research*) is a dedicated research project investigating parameter efficiency in modern Transformer architectures.

---

## Research Motivation & Objective

### The "Why"
In modern decoder-only Transformers (e.g. Llama, Mistral, Qwen), the Feed-Forward Network (FFN / SwiGLU) accounts for a massive portion of the non-embedding parameter budget—typically **~48% to 67%** of the model's computation and memory footprint.

The long-term objective of ATLAS-PF is to investigate whether the large dense MLP/SwiGLU component can be replaced with a substantially more parameter-efficient nonlinear feature-processing mechanism while retaining competitive representation quality.

---

## Phase Roadmap

- **Phase 1 (Baseline Transformer)**: Established a verified, CPU-friendly baseline Transformer with standard dense SwiGLU ($R=1024$).
- **Phase 2 (Reduced-Width Gated Nonlinear MLP Experiment)**: Implemented `LowRankGatedMLP` with reduced latent dimensions $R \in \{256, 384, 512\}$.
- **Phase 2.1 (Extended Training & Robust Validation)**: Conducted 1,000-step training, multi-seed repeatability testing, statistical inference profiling, runtime memory measurement, and Pareto efficiency analysis.
- **Phase 3 (Factorized Low-Rank Gated MLP Experiment)**: Implemented `FactorizedLowRankGatedMLP` with full intermediate dimension ($R=1024$) and factorized projection bottleneck ranks $r \in \{32, 64, 128, 256\}$.

---

## Phase 1: Baseline Architecture

The baseline is a small, decoder-only autoregressive language model designed for fast iteration on commodity CPUs:

```text
Token IDs
    │
    ▼
Token + Position Embedding
    │
    ▼
┌─────────────────────────────────────────────────┐
│ Transformer Block × 4                           │
│   Input                                         │
│     │                                           │
│     ▼                                           │
│   RMSNorm (Pre-Norm)                            │
│     │                                           │
│     ▼                                           │
│   Grouped-Query Causal Attention (8 Q, 4 KV)    │
│     │                                           │
│     ▼                                           │
│   Residual Add (x + Attn)                       │
│     │                                           │
│     ▼                                           │
│   RMSNorm (Pre-Norm)                            │
│     │                                           │
│     ▼                                           │
│   Dense SwiGLU MLP                              │
│     │                                           │
│     ▼                                           │
│   Residual Add (x + MLP)                        │
└─────────────────────────────────────────────────┘
    │
    ▼
Final RMSNorm
    │
    ▼
Language Model Head (LM Head)
    │
    ▼
Logits (Next-Token CrossEntropyLoss)
```

### Baseline Configuration ([`configs/baseline.yaml`](configs/baseline.yaml))

| Hyperparameter | Value | Description |
| :--- | :--- | :--- |
| `vocab_size` | **10,000** | Token vocabulary size |
| `hidden_size` | **256** | Model dimension ($d_{\text{model}}$) |
| `num_layers` | **4** | Number of Transformer blocks |
| `num_attention_heads` | **8** | Query attention heads |
| `num_kv_heads` | **4** | Key/Value heads (GQA 2:1) |
| `head_dim` | **32** | Per-head dimension (`hidden_size / 8`) |
| `ffn_hidden_size` | **1024** | SwiGLU intermediate expansion ($4 \times d_{\text{model}}$) |
| `max_sequence_length` | **256** | Context length |
| `norm_eps` | **1e-5** | RMSNorm epsilon |
| `dropout` | **0.0** | Dropout rate |

---

## Phase 2: Reduced-Width Gated Nonlinear MLP

In Phase 2, we implemented `LowRankGatedMLP` (Reduced-Width Gated Nonlinear MLP) in [`model/efficient_mlp.py`](model/efficient_mlp.py):

### Mathematical Formulation
For input representation $x \in \mathbb{R}^{B \times T \times 256}$:
$$\text{gate} = W_{\text{gate}} x \quad (W_{\text{gate}} \in \mathbb{R}^{R \times 256})$$
$$\text{up} = W_{\text{up}} x \quad (W_{\text{up}} \in \mathbb{R}^{R \times 256})$$
$$\text{hidden} = \text{SiLU}(\text{gate}) \odot \text{up} \quad (\text{hidden} \in \mathbb{R}^{B \times T \times R})$$
$$\text{output} = W_{\text{down}} \text{hidden} \quad (W_{\text{down}} \in \mathbb{R}^{256 \times R})$$

Parameters per layer = $3 \times 256 \times R$.

---

## Phase 3: Factorized Low-Rank Gated MLP

In Phase 3, we investigated whether we can **retain a large intermediate feature space ($R=1024$) while compressing parameters via low-rank linear factorization** ($W \approx B \cdot A$).

Implemented in [`model/factorized_mlp.py`](model/factorized_mlp.py):

```text
               Input x (dim = 256)
               ┌────────┴────────┐
               ▼                 ▼
         Gate Branch         Up Branch
        (256 -> r -> 1024)  (256 -> r -> 1024)
               │                 │
             SiLU                │
               │                 │
               └────────┬────────┘
                        ▼
                Elementwise Multiply
                 (dim = 1024)
                        │
                        ▼
                   Down Branch
                (1024 -> r -> 256)
                        │
                        ▼
               Output (dim = 256)
```

### Mathematical Formulation
For input $x \in \mathbb{R}^{B \times T \times 256}$ and factorization rank $r \in \{32, 64, 128, 256\}$:
- **Gate Projection**: $\text{gate} = B_{\text{gate}}(A_{\text{gate}} x)$ where $A_{\text{gate}} \in \mathbb{R}^{r \times 256}, B_{\text{gate}} \in \mathbb{R}^{1024 \times r}$
- **Up Projection**: $\text{up} = B_{\text{up}}(A_{\text{up}} x)$ where $A_{\text{up}} \in \mathbb{R}^{r \times 256}, B_{\text{up}} \in \mathbb{R}^{1024 \times r}$
- **Nonlinear Hidden State**: $\text{hidden} = \text{SiLU}(\text{gate}) \odot \text{up} \in \mathbb{R}^{B \times T \times 1024}$
- **Down Projection**: $\text{output} = B_{\text{down}}(A_{\text{down}} \text{hidden})$ where $A_{\text{down}} \in \mathbb{R}^{r \times 1024}, B_{\text{down}} \in \mathbb{R}^{256 \times r}$

### Exact Parameter Formulas
- Per factorized linear layer ($d_{\text{in}} \to r \to d_{\text{out}}$): $r \cdot (d_{\text{in}} + d_{\text{out}})$.
- Gate branch: $r \times (256 + 1024) = 1280 \cdot r$.
- Up branch: $r \times (256 + 1024) = 1280 \cdot r$.
- Down branch: $r \times (1024 + 256) = 1280 \cdot r$.
- **Total MLP parameters per block**: $3840 \cdot r$.
- **Total MLP parameters across 4 blocks**: $15,360 \cdot r$.

---

## Parameter, Memory, and FLOP Comparison (All Variants, Vocab 10,000)

Directly measured via [`scripts/count_parameters.py --compare`](scripts/count_parameters.py):

| Architecture Family | Model Variant | Total Params | MLP Params | MLP % Total | MLP % Non-Emb | MLP Red% | FP32 MB | FP16 MB | Est. MLP FLOPs/tok | FLOP Red% |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 1 Baseline** | Dense SwiGLU ($R=1024$) | $9,120,000$ | $3,145,728$ | $34.49\%$ | $48.44\%$ | $0.00\%$ | $34.79\text{ MB}$ | $17.40\text{ MB}$ | $6,299,648$ | $0.00\%$ |
| **Phase 2 Reduced-Width** | LowRank Gated ($R=256$) | $6,760,704$ | $786,432$ | $11.63\%$ | $19.02\%$ | **$75.00\%$** | $25.79\text{ MB}$ | $12.90\text{ MB}$ | $1,574,912$ | **$75.00\%$** |
| | LowRank Gated ($R=384$) | $7,153,920$ | $1,179,648$ | $16.49\%$ | $26.05\%$ | **$62.50\%$** | $27.29\text{ MB}$ | $13.65\text{ MB}$ | $2,362,368$ | **$62.50\%$** |
| | LowRank Gated ($R=512$) | $7,547,136$ | $1,572,864$ | $20.84\%$ | $31.96\%$ | **$50.00\%$** | $28.79\text{ MB}$ | $14.40\text{ MB}$ | $3,149,824$ | **$50.00\%$** |
| **Phase 3 Factorized** | Factorized ($r=32$) | $6,465,792$ | $491,520$ | $7.60\%$ | $12.87\%$ | **$84.38\%$** | $24.67\text{ MB}$ | $12.33\text{ MB}$ | $991,232$ | **$84.27\%$** |
| | Factorized ($r=64$) | $6,957,312$ | $983,040$ | $14.13\%$ | $22.75\%$ | **$68.75\%$** | $26.54\text{ MB}$ | $13.27\text{ MB}$ | $1,974,272$ | **$68.66\%$** |
| | Factorized ($r=128$) | $7,940,352$ | $1,966,080$ | $24.76\%$ | $37.06\%$ | **$37.50\%$** | $30.29\text{ MB}$ | $15.15\text{ MB}$ | $3,940,352$ | **$37.45\%$** |
| | Factorized ($r=256$) | $9,906,432$ | $3,932,160$ | $39.70\%$ | $53.79\%$ | **$-25.00\%$** | $37.79\text{ MB}$ | $18.90\text{ MB}$ | $7,872,512$ | **$-24.97\%$** |

> [!NOTE]
> **Why does $r=256$ increase parameters and FLOPs?**
> A dense projection $256 \to 1024$ has $262,144$ weights. Factorizing into $256 \to 256$ and $256 \to 1024$ requires $256 \times 256 + 256 \times 1024 = 327,680$ weights ($+25\%$). Compression occurs exclusively when $r < \frac{d_{\text{in}} \cdot d_{\text{out}}}{d_{\text{in}} + d_{\text{out}}} = \frac{256 \cdot 1024}{1280} = 204.8$.

---

## Phase 3 Experimental Results (1,000 Steps, Controlled Harness)

### 1. Primary Evaluation Table (Seed 42)

| Model Variant | MLP Params | MLP Red% | Best Val Loss | Diff vs Baseline | Best PPL | Training Speed | CPU Infer Throughput (Mean $\pm$ Std) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense SwiGLU ($R=1024$)** | $3,145,728$ | $0.0\%$ | $7.6704$ | $0.0000$ | $2143.86$ | $2,541\text{ tok/s}$ | $8,298.4 \pm 689.0\text{ tok/s}$ |
| **Reduced-Width ($R=256$)** | $786,432$ | $75.0\%$ | $7.7134$ | $+0.0431$ | $2238.19$ | $3,588\text{ tok/s}$ | **$11,226.9 \pm 682.1\text{ tok/s}$** |
| **Reduced-Width ($R=384$)** | $1,179,648$ | $62.5\%$ | $7.6548$ | $-0.0156$ | $2110.77$ | $3,479\text{ tok/s}$ | **$10,836.6 \pm 590.0\text{ tok/s}$** |
| **Factorized ($r=32$)** | $491,520$ | **$84.4\%$** | $7.6746$ | $+0.0042$ | $2152.96$ | **$3,646\text{ tok/s}$** | $8,746.8 \pm 1,575.2\text{ tok/s}$ |
| **Factorized ($r=64$)** | $983,040$ | **$68.8\%$** | **$7.6538$** | **$-0.0166$** | **$2108.61$** | $3,467\text{ tok/s}$ | $9,353.1 \pm 411.4\text{ tok/s}$ |
| **Factorized ($r=128$)** | $1,966,080$ | $37.5\%$ | $7.6611$ | $-0.0093$ | $2124.03$ | $3,178\text{ tok/s}$ | $8,389.9 \pm 763.0\text{ tok/s}$ |
| **Factorized ($r=256$)** | $3,932,160$ | $-25.0\%$ | $7.6420$ | $-0.0284$ | $2083.86$ | $2,694\text{ tok/s}$ | $7,385.1 \pm 360.1\text{ tok/s}$ |

### 2. Multi-Seed Repeatability Analysis (3 Seeds: 42, 1337, 2026)

| Model Variant | Seed 42 | Seed 1337 | Seed 2026 | Mean Val Loss $\pm$ Std | Mean PPL |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dense SwiGLU ($R=1024$)** | $7.6704$ | $7.6575$ | $7.6593$ | $7.6624 \pm 0.0070$ | $2126.89$ |
| **Reduced-Width ($R=256$)** | $7.7134$ | $7.6500$ | $7.6301$ | $7.6645 \pm 0.0435$ | $2132.68$ |
| **Factorized Low-Rank ($r=32$)** | $7.6746$ | $7.6580$ | $7.6242$ | **$7.6523 \pm 0.0257$** | **$2105.91$** |
| **Factorized Low-Rank ($r=64$)** | $7.6538$ | $7.6465$ | $7.6653$ | **$7.6552 \pm 0.0094$** | **$2111.66$** |

### 3. Visual Artifacts
- **Phase 3 Pareto Trade-Offs**: [`experiments/phase3_parameter_efficiency.png`](experiments/phase3_parameter_efficiency.png)
- **Validation Loss Learning Curves**: [`experiments/phase3_learning_curves.png`](experiments/phase3_learning_curves.png)
- **Quality vs Parameters**: [`experiments/phase3_quality_vs_parameters.png`](experiments/phase3_quality_vs_parameters.png)
- **Speed vs Parameters**: [`experiments/phase3_speed_vs_parameters.png`](experiments/phase3_speed_vs_parameters.png)
- **Structured Metrics Data**: [`experiments/results_phase3.json`](experiments/results_phase3.json) and [`experiments/results_phase3.csv`](experiments/results_phase3.csv)

---

## Reduced-Width (Phase 2) vs Factorized Low-Rank (Phase 3)
## Phase 4: Quality-First Extended Training & Diagnostic Evaluation

In Phase 4, we addressed the core research challenge:
> **"Can we improve the actual response quality of the parameter-efficient ATLAS architectures while preserving their parameter-efficiency advantages?"**

### Dataset Telemetry & Diagnostic Analysis
Evaluated on a rich domain quality curriculum spanning NLP, Machine Learning, Transformer concepts, Mathematics, Logical Reasoning, Python Programming, Algorithmic problems, Summarization, and Structured Generation:
- **Total Examples**: 40 curated Q&A pairs (32 train, 8 validation)
- **Total Tokens**: 9,268 tokens (7,381 train tokens, 1,887 validation tokens)
- **Sequence Length**: Mean $230.7$ tokens, Median $240.5$ tokens (Min $108$, Max $380$)
- **Vocabulary Usage**: 86 unique byte/character tokens used
- **Train/Val Overlap & Duplicate Rate**: $0$ overlapping examples, $0.0\%$ duplicates

### Extended 5,000-Step Checkpoint Training Trajectory

| Model Architecture | Step 0 Val Loss (PPL) | Step 1,000 Val Loss (PPL) | Step 2,500 Val Loss (PPL) | Step 5,000 Val Loss (PPL) | Step 5,000 Val Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dense SwiGLU ($R=1024$)** | $7.5360$ ($1874.3$) | $2.7297$ ($15.33$) | $4.2473$ ($69.92$) | $4.6048$ ($99.97$) | $38.49\%$ |
| **Reduced-Width ($R=256$)** | $7.7589$ ($2342.3$) | $2.6869$ ($14.69$) | $4.2599$ ($70.81$) | $5.0621$ ($157.92$) | $36.77\%$ |
| **Reduced-Width ($R=384$)** | $7.6398$ ($2079.3$) | $2.7842$ ($16.19$) | $4.1335$ ($62.40$) | **$4.6015$ ($99.64$)** | **$39.80\%$** |
| **Factorized Low-Rank ($r=32$)** | $7.6299$ ($2058.9$) | **$2.4061$ ($11.09$)** | **$3.7533$ ($42.66$)** | $5.0512$ ($156.21$) | $35.82\%$ |
| **Factorized Low-Rank ($r=64$)** | $7.5833$ ($1965.0$) | **$2.3827$ ($10.83$)** | $4.0434$ ($57.02$) | $5.1383$ ($170.42$) | $37.65\%$ |

### Phase 4 Comprehensive 50-Prompt Quality Results (5,000 Steps)

| Model Architecture | Total Params | MLP Params | MLP Red% | Overall Quality (0-5) | Quality Retention (%) | Quality / Million Params | Reasoning Quality | Programming Quality |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense SwiGLU ($R=1024$)** | $5,024,000$ | $3,145,728$ | $0.00\%$ | **$3.31$** | **$100.00\%$** | $0.66$ | $2.50$ | $1.12$ |
| **Reduced-Width ($R=256$)** | $2,664,704$ | $786,432$ | **$75.00\%$** | **$3.24$** | **$98.11\%$** | **$1.22$** | **$2.65$** | $1.12$ |
| **Reduced-Width ($R=384$)** | $3,057,920$ | $1,179,648$ | **$62.50\%$** | **$3.27$** | **$98.78\%$** | **$1.07$** | **$2.65$** | $1.00$ |
| **Factorized ($r=32$)** | $2,369,792$ | $491,520$ | **$84.38\%$** | **$3.24$** | **$98.12\%$** | **$1.37$** | $2.45$ | **$1.44$** |
| **Factorized ($r=64$)** | $2,861,312$ | $983,040$ | **$68.75\%$** | **$3.17$** | **$95.83\%$** | **$1.11$** | $2.50$ | $1.25$ |

### Multi-Seed Repeatability Analysis (3 Seeds: 42, 1337, 2026)

| Model Architecture | Mean Val Loss $\pm$ Std | Mean Overall Quality $\pm$ Std | Mean Reasoning $\pm$ Std | Mean Programming $\pm$ Std |
| :--- | :---: | :---: | :---: | :---: |
| **Reduced-Width ($R=384$)** | $4.3569 \pm 0.2244$ | **$3.15 \pm 0.10$** | **$2.58 \pm 0.12$** | $1.08 \pm 0.07$ |
| **Factorized Low-Rank ($r=32$)** | **$4.2072 \pm 0.7338$** | **$3.11 \pm 0.12$** | $2.08 \pm 0.32$ | **$1.25 \pm 0.17$** |

---

## How to Run

Navigate into `atlas_pf/`:
```bash
cd atlas_pf
```

### 1. Run Complete Unit Test Suite (68 tests)
```bash
python -m pytest tests/ -v
```

### 2. Run Comparative Parameter Accounting & FLOPs
```bash
python scripts/count_parameters.py --compare
```

### 3. Run Phase 2.1 Extended 1,000-Step Multi-Seed Experiment Suite
```bash
python scripts/run_extended_ffn_experiment.py --run-all --steps 1000 --run-multiseed
```

### 4. Run Phase 3 Factorized Low-Rank Experiment Suite
```bash
python scripts/run_factorized_experiment.py --run-all --steps 1000 --run-multiseed
```

### 5. Run Phase 3.1 Response Quality & Parameter Efficiency Evaluation Suite
```bash
python scripts/run_response_quality_experiment.py --run-all --max-tokens 64
```

### 6. Run Phase 4 Quality-First Extended Training & Evaluation Suite
```bash
python scripts/run_phase4_quality_experiment.py --run-all --steps 5000
```
