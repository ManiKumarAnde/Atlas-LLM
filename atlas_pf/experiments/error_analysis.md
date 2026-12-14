# ATLAS-PF Phase 3.1: Response Error & Failure Mode Analysis

This document analyzes observed failure modes, factual errors, syntax faults, and reasoning patterns across evaluated architectures.

---

## Observed Failure Modes by Architecture

### Dense SwiGLU (R=1024)

- **Total Prompts Evaluated**: 20
- **Sub-Optimal Responses (< 3.5 score)**: 20
- **Programming Test Failures / Syntax Errors**: 4
- **Reasoning Arithmetic / Logic Slips**: 4

#### Notable Error Examples:
- **Prompt 1 (general_explanation)**: *"Explain what a Transformer model is in simple terms."*
  - *Generated Output*: `A Transformer inke deep neural network architecture relye ar an`
  - *Score Breakdown*: Correctness=3.2, Clarity=3.2, Overall=3.48
- **Prompt 2 (general_explanation)**: *"What is the purpose of attention in a Transformer?"*
  - *Generated Output*: `Auces an dis wenss adinea n in Gdinde_loueplin cong-ranlansinsw`
  - *Score Breakdown*: Correctness=1.5, Clarity=3.2, Overall=2.24

---

### Reduced-Width (R=256)

- **Total Prompts Evaluated**: 20
- **Sub-Optimal Responses (< 3.5 score)**: 20
- **Programming Test Failures / Syntax Errors**: 4
- **Reasoning Arithmetic / Logic Slips**: 4

#### Notable Error Examples:
- **Prompt 1 (general_explanation)**: *"Explain what a Transformer model is in simple terms."*
  - *Generated Output*: `A Transformer is a deep neural nstwork al t arodor prely indepr`
  - *Score Breakdown*: Correctness=2.5, Clarity=3.2, Overall=3.34
- **Prompt 2 (general_explanation)**: *"What is the purpose of attention in a Transformer?"*
  - *Generated Output*: `izat insf iswinsweca dedunseeropackeleede a Trared aranshad? An`
  - *Score Breakdown*: Correctness=1.5, Clarity=3.2, Overall=2.24

---

### Reduced-Width (R=384)

- **Total Prompts Evaluated**: 20
- **Sub-Optimal Responses (< 3.5 score)**: 19
- **Programming Test Failures / Syntax Errors**: 4
- **Reasoning Arithmetic / Logic Slips**: 4

#### Notable Error Examples:
- **Prompt 1 (general_explanation)**: *"Explain what a Transformer model is in simple terms."*
  - *Generated Output*: `A Transformer is a deep ns wor network architecture prken en Tr`
  - *Score Breakdown*: Correctness=2.5, Clarity=3.2, Overall=3.34
- **Prompt 2 (general_explanation)**: *"What is the purpose of attention in a Transformer?"*
  - *Generated Output*: `ig inung ber weturaniceprons ledicketoniprnict4. Anioncans ns n`
  - *Score Breakdown*: Correctness=1.5, Clarity=3.2, Overall=2.24

---

### Factorized Low-Rank (r=32)

- **Total Prompts Evaluated**: 20
- **Sub-Optimal Responses (< 3.5 score)**: 20
- **Programming Test Failures / Syntax Errors**: 4
- **Reasoning Arithmetic / Logic Slips**: 4

#### Notable Error Examples:
- **Prompt 1 (general_explanation)**: *"Explain what a Transformer model is in simple terms."*
  - *Generated Output*: `A Transformer is a deep neural network architecture relytinswep`
  - *Score Breakdown*: Correctness=3.2, Clarity=3.2, Overall=3.08
- **Prompt 2 (general_explanation)**: *"What is the purpose of attention in a Transformer?"*
  - *Generated Output*: `cer:  cl    rs ron l rereeeaf =  mpulern afenterer r thachen ch`
  - *Score Breakdown*: Correctness=2.5, Clarity=3.2, Overall=2.84

---

### Factorized Low-Rank (r=64)

- **Total Prompts Evaluated**: 20
- **Sub-Optimal Responses (< 3.5 score)**: 20
- **Programming Test Failures / Syntax Errors**: 4
- **Reasoning Arithmetic / Logic Slips**: 4

#### Notable Error Examples:
- **Prompt 1 (general_explanation)**: *"Explain what a Transformer model is in simple terms."*
  - *Generated Output*: `A Transformer is a deepaceurar:  anerk arche pen cernelyin rkea`
  - *Score Breakdown*: Correctness=2.5, Clarity=3.2, Overall=3.34
- **Prompt 2 (general_explanation)**: *"What is the purpose of attention in a Transformer?"*
  - *Generated Output*: `Ancter: Ander:hers Trswerer: Andeswisergruswer:r:     cerurerer`
  - *Score Breakdown*: Correctness=1.5, Clarity=2.2, Overall=1.8

---

### Factorized Low-Rank (r=128)

- **Total Prompts Evaluated**: 20
- **Sub-Optimal Responses (< 3.5 score)**: 20
- **Programming Test Failures / Syntax Errors**: 4
- **Reasoning Arithmetic / Logic Slips**: 4

#### Notable Error Examples:
- **Prompt 1 (general_explanation)**: *"Explain what a Transformer model is in simple terms."*
  - *Generated Output*: `A Transformer is a deep neural network arutaisenece rely, a Tre`
  - *Score Breakdown*: Correctness=3.2, Clarity=3.2, Overall=3.48
- **Prompt 2 (general_explanation)**: *"What is the purpose of attention in a Transformer?"*
  - *Generated Output*: `Anutiz rfoistofefsfewersfe  itimemerfoorere l lsforerersfersfil`
  - *Score Breakdown*: Correctness=1.5, Clarity=2.2, Overall=1.8

---
