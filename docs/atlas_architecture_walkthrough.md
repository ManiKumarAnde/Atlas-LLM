# ATLAS — Complete End-to-End Technical & Architectural Walkthrough

---

## PART 1 — What Atlas Actually Is

### The Problem Atlas Solves
Building a modern Large Language Model (LLM) system from scratch often leaves developers with a "black box" abstraction provided by monolithic third-party libraries. **Atlas** solves this by providing a clean, modular, CPU-first, and completely transparent Transformer implementation written in pure PyTorch. Atlas allows us to understand, verify, inspect, and execute every mathematical operation—from sub-token string decomposition to tensor matrix multiplications and KV-cache management.

### What We Built vs. What We Did Not Build

```mermaid
graph LR
    subgraph Built ["What We Built in Atlas (Our Code)"]
        A["Input Pipeline & EncodedBatch"]
        B["RMSNorm & RoPE Implementations"]
        C["Per-Head Q/K Norm & GQA Engine"]
        D["SwiGLU MLP & Decoder Block Stack"]
        E["KVCache Tensor Memory Manager"]
        F["Autoregressive Decode & Sampling Engine"]
        G["Safetensors Shard Weight Loader"]
        H["Streamlit Chat Interface"]
    end

    subgraph External ["What We Ingested (External Intelligence)"]
        W["Qwen3-4B Pretrained Weights: 4.02B Parameters"]
        V["Qwen3 Vocabulary & Merge Table: 151,643 BPE Tokens"]
    end

    Built --> Combined["End-to-End Local Execution"]
    External --> Combined
```

- **What We Built Ourselves**:
  - The complete mathematical computation graph (`TokenEmbedding`, `RMSNorm`, `RotaryEmbedding`, `GroupedQueryAttention`, `SwiGLUMLP`, `DecoderBlock`, `AtlasTransformer`).
  - The inference engine (`KVCache`, `generate`, `sample_next_token`, Top-K, Top-P, Greedy decoding).
  - The parameter translation layer (`weight_loader.py`) that maps external checkpoint tensors to Atlas parameters.
  - The user interface (`apps/streamlit_app.py`).
  - A 378-test offline regression test suite.

- **What We Did Not Build (Ingested from Qwen3-4B)**:
  - We did not spend millions of dollars pretraining a model on trillions of web tokens.
  - We did not invent a custom BPE merge table; we use the official Qwen3 vocabulary and merge rules.

### Core Conceptual Distinctions

| Concept | What It Is | Role in Atlas |
|---|---|---|
| **Model Architecture** | Mathematical structure & computation graph | Defined in `atlas/model/transformer.py` (layers, head dimensions, normalization equations). |
| **Pretrained Weights** | 4.02 billion learned numerical values | Stored in safetensors files. Ingested into Atlas `nn.Parameter` objects. **This is where all reasoning and world knowledge lives.** |
| **Tokenizer** | Text $\leftrightarrow$ integer ID translation table | Converts raw strings into token sequences (`AtlasTokenizer`). |
| **Inference Engine** | Autoregressive generation & cache loop | Evaluates the model step-by-step, appending to the KV cache and sampling tokens (`atlas/model/generation.py`). |
| **Streamlit UI** | Web-based chat frontend | Renders chat history and captures user input (`apps/streamlit_app.py`). |

---

## PART 2 — Project Architecture & Codebase Map

```
LLM Model/
├── atlas/
│   ├── core/                      # Hardware-independent tensor conventions and exceptions
│   │   ├── exceptions.py          # Custom domain exceptions (AtlasError, ConfigError, etc.)
│   │   └── tensor_spec.py         # Canonical tensor shape & dtype contracts
│   ├── config/                    # Configuration management
│   │   ├── architecture_config.py # Frozen dataclass defining Transformer hyper-parameters
│   │   └── model_config.py        # Presets (debug, tiny, small, base, qwen3-4b)
│   └── model/                     # Core Neural Network Implementation
│       ├── tokenizer.py           # HuggingFace Qwen tokenizer wrapper
│       ├── input_prep.py          # InputBatch and prepare_inputs tensor container
│       ├── embeddings.py          # TokenEmbedding layer ([B, S] -> [B, S, H])
│       ├── rms_norm.py            # RMSNorm with float32 variance precision
│       ├── rope.py                # Rotary Position Embeddings (RoPE) & rotation logic
│       ├── attention.py           # GroupedQueryAttention (GQA) with Q/K norm
│       ├── mlp.py                 # SwiGLU Feed-Forward Network
│       ├── decoder_block.py       # Pre-norm DecoderBlock with dual residual streams
│       ├── transformer.py         # Full AtlasTransformer (36 stacked DecoderBlocks + LM Head)
│       ├── weight_loader.py       # Checkpoint loader & Qwen-to-Atlas parameter mapper
│       ├── kv_cache.py            # Multi-layer Key-Value activation cache
│       └── generation.py          # Autoregressive generation, sampling, & chat loop
├── apps/
│   └── streamlit_app.py           # Streamlit Chat UI
├── scripts/
│   ├── benchmark_generation.py    # Generation speed & sampling validation script
│   └── benchmark_qwen3_4b.py      # Real Qwen3-4B deployment benchmark on CPU
├── tests/
│   ├── unit/                      # 378 offline unit tests covering every component
│   └── conftest.py
└── docs/                          # Architectural documentation & tensor layout standards
    ├── architecture.md
    ├── tensor_conventions.md
    └── atlas_architecture_walkthrough.md
```

---

## PART 3 — Qwen3-4B Architecture & Dimensions

Atlas implements the exact architectural specification of **Qwen3-4B**:

```
Vocabulary Size (V):         151,936
Hidden Dimension (H):        2,560
Number of Decoder Layers:    36
Query Attention Heads (NH):  32
KV Attention Heads (KH):     8
Head Dimension (HD):         128 (Explicit override: 32 * 128 = 4096 Q-proj dim)
Intermediate MLP Size:       9,728
Weight Tying:                True (lm_head.weight is embedding.weight)
Model Dtype:                 bfloat16
RoPE Base Theta:             1,000,000.0 (1e6)
RMSNorm Epsilon:             1e-6
```

### Why 32 Query Heads but 8 KV Heads? (Grouped Query Attention)
Standard Multi-Head Attention (MHA) pairs each Query head with an independent Key/Value head ($32 \text{ Q}, 32 \text{ K}, 32 \text{ V}$). In autoregressive generation, caching $32 \text{ KV}$ heads consumes massive memory bandwidth. 

**Grouped Query Attention (GQA)** groups 4 Query heads to share **1 Key/Value head** ($\frac{32}{8} = 4$):
- KV Cache memory footprint is reduced by **$75\%$** ($4\times$ smaller).
- Memory bandwidth during CPU decoding is reduced by **$75\%$**.

```mermaid
graph TD
    subgraph GQA ["Grouped Query Attention (GQA) Group Ratio 4:1"]
        Q0["Q Head 0"] & Q1["Q Head 1"] & Q2["Q Head 2"] & Q3["Q Head 3"] --> KV0["Shared KV Head 0"]
        Q4["Q Head 4"] & Q5["Q Head 5"] & Q6["Q Head 6"] & Q7["Q Head 7"] --> KV1["Shared KV Head 1"]
        Qdots["... (up to Q31)"] --> KVdots["... (up to KV Head 7)"]
    end
```

### Complete Decoder Block Flow

```
                        Hidden State [B, S, 2560]
                                   │
                    ┌──────────────┴──────────────┐
                    │ (Residual 1)                ▼
                    │                     Input RMSNorm
                    │                             ▼
                    │                      Q / K / V Projections
                    │                             ▼
                    │                       Q / K Normalization
                    │                             ▼
                    │                      Rotary Embedding (RoPE)
                    │                             ▼
                    │                     GQA Attention + Causal Mask
                    │                             ▼
                    │                      Output Projection (O_proj)
                    │                             │
                    └──────────────┬──────────────┘
                                   ▼
                         Add (+) Residual 1
                                   │
                    ┌──────────────┴──────────────┐
                    │ (Residual 2)                ▼
                    │                      Post-Attn RMSNorm
                    │                             ▼
                    │                      SwiGLU MLP Block
                    │                        ├── Gate Proj + SiLU
                    │                        ├── Up Proj
                    │                        └── Multiply & Down Proj
                    │                             │
                    └──────────────┬──────────────┘
                                   ▼
                         Add (+) Residual 2
                                   │
                         Output [B, S, 2560]
```

---

## PART 4 — Where the Qwen Weights Come From

### What is Safetensors?
The official Qwen3-4B checkpoint is published as a set of `.safetensors` files. Safetensors is a secure binary serialization format created by Hugging Face that:
1. Stores raw tensor data in contiguous memory chunks without executing executable bytecode (unlike Python `pickle`/`.pt` files).
2. Contains a JSON header at byte 0 describing each tensor's name, dtype, and shape.

### Why Multiple Shards?
A 4B model in `bfloat16` contains $\approx 8.04\text{ GB}$ of parameters. Checkpoints are split across 3 shards (`model-00001-of-00003.safetensors`, etc.) so that individual files remain under typical 5 GB HTTP transfer limits.

### What is a `state_dict`?
In PyTorch, a `state_dict` is a Python dictionary mapping parameter strings to tensor data:
$$\text{key} \rightarrow \text{torch.Tensor}$$

```
model.embed_tokens.weight                 -> [151936, 2560]  (Token embedding matrix)
model.layers.0.self_attn.q_proj.weight    -> [4096, 2560]    (Layer 0 Query projection)
model.layers.0.self_attn.k_proj.weight    -> [1024, 2560]    (Layer 0 Key projection)
model.layers.0.self_attn.v_proj.weight    -> [1024, 2560]    (Layer 0 Value projection)
model.layers.0.self_attn.q_norm.weight    -> [128]           (Layer 0 Q-Norm scale)
model.layers.0.self_attn.k_norm.weight    -> [128]           (Layer 0 K-Norm scale)
model.layers.0.self_attn.o_proj.weight    -> [2560, 4096]    (Layer 0 Attention Output proj)
model.layers.0.mlp.gate_proj.weight       -> [9728, 2560]    (Layer 0 SwiGLU Gate proj)
model.layers.0.mlp.up_proj.weight         -> [9728, 2560]    (Layer 0 SwiGLU Up proj)
model.layers.0.mlp.down_proj.weight       -> [2560, 9728]    (Layer 0 SwiGLU Down proj)
model.norm.weight                         -> [2560]          (Final Transformer RMSNorm)
```

---

## PART 5 — Exact Qwen $\rightarrow$ Atlas Parameter Mapping

Atlas defines its own parameter names. The weight loader in `atlas/model/weight_loader.py` performs direct memory copies:

| Checkpoint Name (Hugging Face / Qwen3) | Atlas Name (`AtlasTransformer`) | Shape | Mathematical Role |
|---|---|---|---|
| `model.embed_tokens.weight` | `embedding._embedding.weight` | `[151936, 2560]` | Maps token ID to 2560-dim dense representation |
| `model.layers.{i}.input_layernorm.weight` | `layers.{i}.attn_norm.weight` | `[2560]` | RMSNorm scale gain before attention |
| `model.layers.{i}.self_attn.q_proj.weight` | `layers.{i}.attn.q_proj.weight` | `[4096, 2560]` | Linear projection for 32 query heads |
| `model.layers.{i}.self_attn.k_proj.weight` | `layers.{i}.attn.k_proj.weight` | `[1024, 2560]` | Linear projection for 8 key heads |
| `model.layers.{i}.self_attn.v_proj.weight` | `layers.{i}.attn.v_proj.weight` | `[1024, 2560]` | Linear projection for 8 value heads |
| `model.layers.{i}.self_attn.q_norm.weight` | `layers.{i}.attn.q_norm.weight` | `[128]` | Per-head RMSNorm scaling for Query |
| `model.layers.{i}.self_attn.k_norm.weight` | `layers.{i}.attn.k_norm.weight` | `[128]` | Per-head RMSNorm scaling for Key |
| `model.layers.{i}.self_attn.o_proj.weight` | `layers.{i}.attn.o_proj.weight` | `[2560, 4096]` | Projects concatenated attention heads back to hidden size |
| `model.layers.{i}.post_attention_layernorm.weight` | `layers.{i}.mlp_norm.weight` | `[2560]` | RMSNorm scale gain before MLP |
| `model.layers.{i}.mlp.gate_proj.weight` | `layers.{i}.mlp.gate_proj.weight` | `[9728, 2560]` | Projects to gate dimension for SiLU activation |
| `model.layers.{i}.mlp.up_proj.weight` | `layers.{i}.mlp.up_proj.weight` | `[9728, 2560]` | Projects to up dimension for gating |
| `model.layers.{i}.mlp.down_proj.weight` | `layers.{i}.mlp.down_proj.weight` | `[2560, 9728]` | Projects gated MLP representation back to 2560 |
| `model.norm.weight` | `norm.weight` | `[2560]` | Final RMSNorm scaling before LM head |
| *(Tied to embed_tokens)* | `lm_head.weight` | `[151936, 2560]` | Projects hidden state to vocabulary logits |

---

## PART 6 — Weight Tying (`tie_word_embeddings = True`)

In Qwen3-4B, **the token embedding matrix and the output LM head matrix are the exact same tensor in memory**:

```mermaid
graph LR
    subgraph Lookup ["Input Lookup"]
        TokenID["Token ID: 3838"] --> Row["Row 3838 of Matrix W"]
        Row --> DenseVector["Dense Vector [2560]"]
    end

    subgraph MatrixW ["Shared Parameter: Matrix W [151936, 2560]"]
        W["Embedding / LM Head Weights"]
    end

    subgraph HeadProj ["Output Projection"]
        HiddenState["Final Hidden State [2560]"] --> DotProduct["Matrix Multiply: Hidden @ W.T"]
        DotProduct --> Logits["151,936 Logit Scores"]
    end

    MatrixW -.-> Lookup
    MatrixW -.-> HeadProj
```

1. **Embedding**: $\text{Vector} = W[\text{token\_id}, :]$ (retrieves row $i$).
2. **LM Head**: $\text{Logits} = \text{HiddenState} \cdot W^T$ (computes cosine similarity / dot-product with every vocabulary row).

---

## PART 7 — Model Initialization Step-by-Step

When `AtlasTransformer.from_config(ModelConfig.from_preset("qwen3-4b"))` is called:

1. **Configuration Resolution**: Resolves all hyper-parameters ($L=36, H=2560, NH=32, KH=8, HD=128$).
2. **Direct BF16 Module Instantiation**:
   - `TokenEmbedding` allocates `[151936, 2560]` in `torch.bfloat16`.
   - 36 `DecoderBlock` modules are instantiated.
   - `RMSNorm` final normalization layer is allocated.
   - `lm_head` is created and tied (`lm_head.weight = embedding.weight`).
3. **Parameter Ingestion**:
   - `load_qwen3_weights()` reads the safetensors tensors.
   - Iterates through the 398 checkpoint keys, validates tensor shapes, and copies numerical floats directly into each Atlas `nn.Parameter`.
   - Ties verified: `assert model.lm_head.weight is model.embedding.weight`.

---

## PART 8 — User Query Enters Atlas (Execution Flow)

Let us follow the concrete prompt:
$$\text{"What is artificial intelligence?"}$$

- `input_ids`: `torch.tensor([[3838, 374, 20443, 11229, 30]], dtype=torch.long)` $\rightarrow \text{Shape } [1, 5]$
- `attention_mask`: `torch.tensor([[1, 1, 1, 1, 1]], dtype=torch.long)` $\rightarrow \text{Shape } [1, 5]$
- `position_ids`: `torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.long)` $\rightarrow \text{Shape } [1, 5]$

---

## PART 9 — Tokenization

The tokenizer converts raw UTF-8 text into integer indices:
- `"What"` $\rightarrow$ Token ID `3838`
- `" is"` $\rightarrow$ Token ID `374`
- `" artificial"` $\rightarrow$ Token ID `20443`
- `" intelligence"` $\rightarrow$ Token ID `11229`
- `"?"` $\rightarrow$ Token ID `30`

---

## PART 10 — Token Embedding

$$\text{hidden\_states} = W_{\text{embed}}[\text{input\_ids}]$$
- **Input Tensor**: `input_ids` with shape `[1, 5]`
- **Embedding Matrix**: `[151936, 2560]`
- **Output Tensor**: `hidden_states` with shape **`[1, 5, 2560]`**

---

## PART 11 — First Decoder Block (Layer 0)

Input to Layer 0: `hidden_states` `[1, 5, 2560]`.

1. **Pre-Attention RMSNorm**: Normalizes to unit variance $\rightarrow [1, 5, 2560]$.
2. **Q, K, V Projections**:
   - $Q \rightarrow [1, 5, 4096] \xrightarrow{\text{reshape}} \mathbf{[1, 32, 5, 128]}$
   - $K \rightarrow [1, 5, 1024] \xrightarrow{\text{reshape}} \mathbf{[1, 8, 5, 128]}$
   - $V \rightarrow [1, 5, 1024] \xrightarrow{\text{reshape}} \mathbf{[1, 8, 5, 128]}$

---

## PART 12 — Q/K Normalization

- $Q_{\text{norm}} = \text{RMSNorm}(Q, \gamma_{\text{q\_norm}}) \rightarrow [1, 32, 5, 128]$
- $K_{\text{norm}} = \text{RMSNorm}(K, \gamma_{\text{k\_norm}}) \rightarrow [1, 8, 5, 128]$

---

## PART 13 — Rotary Position Embedding (RoPE)

- Rotates Query and Key vectors in 2D coordinate pairs by angle $m \theta$.
- Relative distance property: $\langle R_m q, R_n k \rangle = q^T R_{n - m} k$.
- Shapes remain: $Q \rightarrow [1, 32, 5, 128]$, $K \rightarrow [1, 8, 5, 128]$.

---

## PART 14 — Grouped Query Attention (GQA) Computation

1. Expand KV heads $4\times$: $K, V \rightarrow [1, 32, 5, 128]$.
2. Compute $\text{Scores} = \frac{Q K^T}{\sqrt{128}} \rightarrow [1, 32, 5, 5]$.
3. Apply additive causal mask and softmax $\rightarrow [1, 32, 5, 5]$.
4. Multiply by $V \rightarrow [1, 32, 5, 128] \rightarrow [1, 5, 4096]$.
5. Project via $W_O^T \rightarrow \mathbf{[1, 5, 2560]}$.

---

## PART 15 — Causal Attention Masking

Additive mask ensures token $i$ only attends to keys $k \le i$:
$$\text{Mask}[q, k] = \begin{cases} 0.0 & \text{if } k \le q \\ -\infty & \text{if } k > q \end{cases}$$

---

## PART 16 — First Residual Connection

$$\text{Residual}_1 = x + \text{AttnOutput} \rightarrow [1, 5, 2560]$$

---

## PART 17 — SwiGLU MLP Block

$$\text{MLP}(x) = \left( \text{SiLU}(x W_{\text{gate}}^T) \odot (x W_{\text{up}}^T) \right) W_{\text{down}}^T$$
- Dimension: $2560 \rightarrow 9728 \rightarrow 2560$.
- Add second residual: $\text{Output} = \text{Residual}_1 + \text{MLP}(\text{Norm}(\text{Residual}_1))$.

---

## PART 18 — Layer Stacking Across 36 Layers

- Output of Layer $i$ becomes input to Layer $i+1$.
- 36 independently parameterized layers in total.

---

## PART 19 — Final RMSNorm

$$\text{final\_hidden} = \text{RMSNorm}(h_{35}, \gamma_{\text{final}}) \rightarrow [1, 5, 2560]$$

---

## PART 20 — LM Head & Logits

$$\text{Logits} = \text{final\_hidden} \cdot W_{\text{embed}}^T \rightarrow \mathbf{[1, 5, 151936]}$$
Extract `last_logits` at index 4: shape `[1, 151936]`.

---

## PART 21 — Next Token Selection & Sampling Logic

- **Greedy**: $\text{argmax}(\text{logits})$.
- **Sampling**: $\text{Logits} \rightarrow \text{Scale by } T \rightarrow \text{Top-K} \rightarrow \text{Top-P} \rightarrow \text{Softmax} \rightarrow \text{Multinomial Sampling}$.

---

## PART 22 — Key-Value (KV) Cache Mechanism

- Stores historical Key and Value activations per layer: `[1, 8, S, 128]`.
- Reduces decoding complexity from $O(S^2)$ to $O(1)$ per newly generated token.
- Memory footprint: $4.32\text{ MB}$ for 30 cached tokens across 36 layers.

---

## PART 23 — Autoregressive Generation Loop

1. **Prefill**: Process 5 prompt tokens $\rightarrow$ Populate KV cache (len = 5) $\rightarrow$ Generate Token 5.
2. **Decode Step 1**: Pass Token 5 only $\rightarrow$ Append to KV cache (len = 6) $\rightarrow$ Generate Token 6.
3. **Decode Step 2**: Pass Token 6 only $\rightarrow$ Append to KV cache (len = 7) $\rightarrow$ Generate Token 7.
4. Loop continues until EOS token `<|im_end|>` or `max_new_tokens` is reached.

---

## PART 24 — Streamlit Frontend Integration

- UI defined in `apps/streamlit_app.py`.
- `@st.cache_resource` caches the 4.02B parameter model and tokenizer once in RAM.
- `st.session_state.messages` preserves user chat history.

---

## PART 25 — Memory Hierarchy Breakdown

- **Model Weights (BF16)**: $\approx 8,040\text{ MB}$ (Static)
- **Process Memory**: $\approx 8,888\text{ MB}$ ($\approx 8.89\text{ GB}$)
- **KV Cache (30 tokens)**: $\approx 4.32\text{ MB}$ (Dynamic)

---

## PART 26 — Complete End-to-End Inference Map

```
User Input ──> Streamlit UI ──> ChatML Format ──> Tokenizer ──> TokenEmbedding
    ──> 36 Decoder Blocks (RMSNorm + GQA + RoPE + SwiGLU + Residuals + KVCache)
    ──> Final RMSNorm ──> Tied LM Head ──> Logits ──> Sampling / Argmax ──> Next Token
    ──> Detokenize ──> Streamlit UI Output
```

---

## PART 27 — Where the Learning Lives

- **Architecture**: Tensor computation rules.
- **Weights**: 4.02 billion fixed learned numbers (all world knowledge and logic).
- **Inference**: Weights are completely frozen; only transient activations are computed.

---

## PART 28 — What Happens When Weights Change

Loading a fine-tuned Qwen3-4B checkpoint updates the `state_dict` tensor numbers without requiring any changes to Atlas architecture code.

---

## PART 29 — CPU Performance & Bottleneck Analysis

- **Prefill Speed**: $5.45 - 7.58\text{ tokens/sec}$ (Compute-bound GEMM).
- **Decode Speed**: $1.65\text{ tokens/sec}$ (Memory-bandwidth bound: reads 8.04 GB of weights from RAM per generated token).

---

## PART 30 — Final Summary

- **378 Tests Passing Green**.
- Transparent, modular, CPU-first PyTorch LLM platform executing real Qwen3-4B weights locally with full KV-cache autoregressive generation and a Streamlit chat UI.
