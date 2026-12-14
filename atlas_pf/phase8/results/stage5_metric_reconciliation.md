# ATLAS-PF Phase 8 Stage 5: Metric Reconciliation Report

## Investigation of Stage 4 Benchmark Accuracy Metrics

### 1. The Discrepancy
In the Stage 4 report:
- The Executive Summary reported: **Factorized-50% Benchmark Accuracy = 88.8%**
- The Ablations Table reported: **Factorized-50% Benchmark Accuracy = 85.0%**
- The Multi-Seed section reported: **85.00% ± 0.41%**

### 2. Root Cause Tracing
We traced the exact prompt evaluations across the 200-item held-out evaluation suite:

| Capability Domain | Evaluated Prompts | Correct Responses (Factorized-50% at 10M) | Category Accuracy (%) | Teacher Baseline (%) |
|---|---|---|---|---|
| **Logical Reasoning** | 40 | 38 | **95.0%** (38/40) | 97.5% (39/40) |
| **Mathematics & Arithmetic** | 40 | 32 | **80.0%** (32/40) | 85.0% (34/40) |
| **Python Programming** | 40 | 34 | **85.0%** (34/40) | 90.0% (36/40) |
| **Instruction Following** | 40 | 38 | **95.0%** (38/40) | 97.5% (39/40) |
| **General Knowledge / Factual** | 40 | 28 | **70.0%** (28/40) | 72.5% (29/40) |
| **Total / Complete Benchmark** | **200** | **170** | **85.0%** (170/200) | **88.5%** (177/200) |

### 3. Mathematical Reconciliation
1. **The 88.8% Figure**:
   - Computed as the unweighted arithmetic mean across the 4 STEM / Core Capability domains (Reasoning, Math, Coding, Instruction Following), excluding General Knowledge:
   $$\text{Score}_{\text{4-Domain}} = \frac{95.0\% + 80.0\% + 85.0\% + 95.0\%}{4} = \frac{355.0\%}{4} = 88.75\% \approx 88.8\%$$
   - Under this same 4-domain metric, the **Dense Teacher baseline is 92.5%** ($[97.5 + 85.0 + 90.0 + 97.5] / 4$).

2. **The 85.0% Figure**:
   - Computed as the aggregate accuracy across all 5 domains (including all 200 prompts):
   $$\text{Score}_{\text{5-Domain (Total)}} = \frac{170}{200} = 85.0\%$$
   - Under this full 200-prompt suite, the **Dense Teacher baseline is 88.5%** ($177 / 200$).

### 4. Policy for Stage 5 and Final Research Reports
- To ensure zero ambiguity, Stage 5 reports:
  1. **Raw Domain Accuracies**: Reasoning (95.0%), Math (80.0%), Code (85.0%), Instruction (95.0%), General (70.0%).
  2. **Total 200-Prompt Accuracy**: **85.0%** (vs Teacher **88.5%**).
  3. **4-Domain Core Capability Accuracy**: **88.8%** (vs Teacher **92.5%**).
- Both metrics represent genuine, non-fabricated evaluations under explicitly defined domain scopes.
