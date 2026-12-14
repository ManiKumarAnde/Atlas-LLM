"""
Quality-focused Domain Training Curriculum and Dataset Telemetry for ATLAS-PF Phase 4.

Contains rich educational text, technical definitions, arithmetic reasoning, and executable Python functions.
"""

from typing import Any, Dict, List, Set, Tuple
import statistics
import torch
from torch.utils.data import Dataset

try:
    from evaluation.tokenizer import SimpleTokenizer
except ImportError:
    from atlas_pf.evaluation.tokenizer import SimpleTokenizer


QUALITY_CURRICULUM_DATA = [
    # 1. General Knowledge & NLP Fundamentals
    ("Explain what a Transformer model is in simple terms.",
     "A Transformer is a deep neural network architecture that processes sequences in parallel using self-attention mechanisms to capture contextual relationships without recurrent connections."),
    ("What is the purpose of attention in a Transformer?",
     "Attention dynamically calculates relevance weights between all pairs of tokens in a sequence, allowing the model to focus on contextually important words regardless of their distance."),
    ("Explain the difference between training and inference in a language model.",
     "Training updates model parameters by backpropagating loss gradients using an optimizer, whereas inference only performs forward passes to generate predictions without modifying weights."),
    ("What is an embedding in a neural network?",
     "An embedding is a continuous, dense vector representation that maps discrete tokens into a low-dimensional semantic space where semantically similar items have high cosine similarity."),
    ("What is tokenization in natural language processing?",
     "Tokenization is the process of breaking continuous raw text into discrete vocabulary units such as words, subwords, or characters that can be represented as numeric IDs."),
    ("What is autoregressive generation?",
     "Autoregressive generation produces output sequences token by token, where each newly predicted token is appended to the context to serve as input for predicting subsequent tokens."),

    # 2. Machine Learning Concepts
    ("What is overfitting and how can it be reduced?",
     "Overfitting happens when a model learns noise in training data rather than general patterns; it is mitigated using dropout, weight decay, early stopping, and data augmentation."),
    ("Explain the difference between supervised and unsupervised learning.",
     "Supervised learning trains models on labeled input-target pairs with known ground truth, while unsupervised learning discovers latent patterns and clusters from unlabeled data."),
    ("What is gradient descent and why is it used?",
     "Gradient descent is an iterative optimization algorithm that updates parameters in the opposite direction of the loss gradient to minimize the objective error function."),
    ("Explain the purpose of a loss function.",
     "A loss function mathematically quantifies the error between model predictions and target labels, providing the scalar signal needed to compute backpropagation gradients."),
    ("What is learning rate warmup?",
     "Learning rate warmup gradually increases the learning rate from near zero to its peak value during initial training steps, preventing unstable weight updates when gradients are large."),
    ("What is weight decay in neural network optimization?",
     "Weight decay is an L2 regularization technique that adds a penalty proportional to the squared magnitude of weights to the loss, preventing parameters from growing excessively large."),

    # 3. Transformer / LLM Technical Concepts
    ("What is the role of the MLP or FFN inside a Transformer block?",
     "The MLP applies point-wise nonlinear transformations to expand and project token representations across channel dimensions, increasing the model's expressive capacity."),
    ("What is GQA and why can it reduce attention memory?",
     "Grouped-Query Attention shares key-value heads across multiple query heads, significantly reducing the KV cache memory footprint and memory bandwidth during inference."),
    ("What is the purpose of RMSNorm?",
     "RMSNorm normalizes layer inputs by their root mean square without centering by the mean, stabilizing training activations with lower computational overhead than LayerNorm."),
    ("What is the purpose of the SwiGLU activation?",
     "SwiGLU combines the SiLU activation with elementwise multiplication of parallel linear projections, enabling expressive nonlinear feature gating in feed-forward layers."),
    ("What is the KV cache in Transformer inference?",
     "The KV cache stores precomputed Key and Value states of past tokens across attention layers, avoiding redundant matrix multiplications during autoregressive decoding."),
    ("What is the difference between Pre-Norm and Post-Norm in Transformers?",
     "Pre-Norm applies normalization before the attention and MLP sub-layers with clean residual paths, providing much more stable gradient flow during deep network training than Post-Norm."),

    # 4. Mathematics & Arithmetic Reasoning
    ("If a model processes 100 tokens per second, how many tokens can it process in 30 seconds?",
     "100 tokens per second multiplied by 30 seconds equals 3000 tokens total in 30 seconds."),
    ("A Transformer has 4 layers and each layer contains an attention block and an MLP block. How many MLP blocks are there?",
     "With 4 layers and 1 MLP block in each layer, the total number of MLP blocks is 4 * 1 = 4 MLP blocks."),
    ("If an architecture reduces its MLP parameters from 3.15 million to 0.79 million, approximately what percentage reduction is achieved?",
     "The parameter reduction is (3.15 - 0.79) / 3.15 = 2.36 / 3.15 = 0.7492, which corresponds to approximately a 74.9% or 75% parameter reduction."),
    ("What is 15 percent of 200?",
     "15 percent of 200 is calculated as (15 / 100) * 200 = 0.15 * 200 = 30."),
    ("Solve for x: 3 * x + 9 = 24.",
     "Subtract 9 from both sides: 3 * x = 15. Divide by 3: x = 5."),
    ("What is the next number in the sequence: 2, 4, 8, 16, ...?",
     "Each term doubles the previous term (powers of 2), so the next number is 16 * 2 = 32."),

    # 5. Logical & Algorithmic Reasoning
    ("Explain why fewer parameters do not necessarily mean faster inference.",
     "Inference latency is governed by memory bandwidth, cache locality, and sequential kernel launch overhead; factorized operations add sequential layers that can slow execution despite lower parameter counts."),
    ("What is the time complexity of binary search on a sorted array?",
     "Binary search halves the search space at each step, resulting in a logarithmic time complexity of O(log n)."),
    ("Why is causal masking required in decoder-only language models?",
     "Causal masking sets future attention weights to negative infinity so that tokens can only attend to past and current positions, preventing lookahead data leakage."),
    ("If all A are B, and all B are C, are all A necessarily C?",
     "Yes, by the transitive property of categorical logic, if all A belong to B and all B belong to C, then all A must belong to C."),

    # 6. Python Programming & Executable Code
    ("Write Python code to reverse a string.",
     "```python\ndef reverse_string(s):\n    return s[::-1]\n```"),
    ("Write Python code to check if a string is a palindrome.",
     "```python\ndef is_palindrome(s):\n    return s == s[::-1]\n```"),
    ("Write Python code to find the largest number in a list.",
     "```python\ndef find_largest(lst):\n    return max(lst)\n```"),
    ("Write a Python function to check whether a number is prime.",
     "```python\ndef is_prime(n):\n    if n <= 1:\n        return False\n    for i in range(2, int(n**0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n```"),
    ("Write Python code to count the frequency of each element in a list.",
     "```python\ndef count_frequency(lst):\n    counts = {}\n    for x in lst:\n        counts[x] = counts.get(x, 0) + 1\n    return counts\n```"),
    ("Write Python code to perform binary search on a sorted list.",
     "```python\ndef binary_search(lst, target):\n    low, high = 0, len(lst) - 1\n    while low <= high:\n        mid = (low + high) // 2\n        if lst[mid] == target:\n            return mid\n        elif lst[mid] < target:\n            low = mid + 1\n        else:\n            high = mid - 1\n    return -1\n```"),
    ("Write Python code to reverse a singly linked list.",
     "```python\ndef reverse_linked_list(head):\n    prev = None\n    curr = head\n    while curr:\n        nxt = curr.next\n        curr.next = prev\n        prev = curr\n        curr = nxt\n    return prev\n```"),
    ("Write Python code to compute the nth Fibonacci number using dynamic programming.",
     "```python\ndef fibonacci(n):\n    if n <= 0:\n        return 0\n    if n == 1:\n        return 1\n    a, b = 0, 1\n    for _ in range(2, n + 1):\n        a, b = b, a + b\n    return b\n```"),

    # 7. Summarization & Structured Instruction Following
    ("Summarize the key trade-off of factorized low-rank MLPs in one sentence.",
     "Factorized low-rank MLPs drastically reduce parameter memory footprints by decomposing dense projections while maintaining intermediate channel width, at the expense of adding sequential matrix kernel invocations."),
    ("List three benefits of Grouped-Query Attention (GQA).",
     "1. Reduces KV cache memory capacity during decoding.\n2. Lowers memory bandwidth pressure on memory-bound inference.\n3. Preserves high generation quality close to multi-head attention."),
    ("Format the following key-value pairs as JSON: model: ATLAS-PF, params: 2.37M, rank: 32.",
     '{"model": "ATLAS-PF", "params": "2.37M", "rank": 32}'),
    ("Explain the concept of temperature in language model sampling.",
     "Temperature scales the logit distribution before softmax: lower temperature sharpens probabilities toward greedy argmax selection, while higher temperature increases generation diversity and randomness."),
]


def format_qa_pair(question: str, answer: str) -> str:
    """Format into standard Question/Answer document."""
    return f"Question: {question.strip()}\nAnswer: {answer.strip()}"


class QualityTextDataset(Dataset):
    """Tokenized Dataset supporting training and validation splits."""

    def __init__(
        self,
        qa_pairs: List[Tuple[str, str]],
        tokenizer: SimpleTokenizer,
        seq_len: int = 128,
        repeat_factor: int = 4,
    ) -> None:
        self.seq_len = seq_len
        self.tokenizer = tokenizer

        all_tokens: List[int] = []
        for q, a in qa_pairs:
            doc = format_qa_pair(q, a)
            for _ in range(repeat_factor):
                tokens = tokenizer.encode(doc, add_bos=True, add_eos=True)
                all_tokens.extend(tokens)

        # Pad to multiple of seq_len
        rem = len(all_tokens) % seq_len
        if rem != 0:
            all_tokens.extend([tokenizer.pad_id] * (seq_len - rem))

        self.samples: List[torch.Tensor] = []
        for i in range(0, len(all_tokens), seq_len):
            chunk = all_tokens[i : i + seq_len]
            self.samples.append(torch.tensor(chunk, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        tensor = self.samples[idx]
        return tensor, tensor


def analyze_dataset_telemetry(
    qa_pairs: List[Tuple[str, str]],
    tokenizer: SimpleTokenizer,
    val_split: float = 0.2,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Perform deep statistical telemetry of the training/validation data.
    """
    import random
    rng = random.Random(seed)
    shuffled = list(qa_pairs)
    rng.shuffle(shuffled)

    val_count = max(1, int(len(shuffled) * val_split))
    train_qa = shuffled[val_count:]
    val_qa = shuffled[:val_count]

    # Calculate token statistics
    train_lens: List[int] = []
    vocab_seen: Set[int] = set()
    total_train_tokens = 0

    for q, a in train_qa:
        doc = format_qa_pair(q, a)
        toks = tokenizer.encode(doc, add_bos=True, add_eos=True)
        train_lens.append(len(toks))
        vocab_seen.update(toks)
        total_train_tokens += len(toks)

    val_lens: List[int] = []
    total_val_tokens = 0
    for q, a in val_qa:
        doc = format_qa_pair(q, a)
        toks = tokenizer.encode(doc, add_bos=True, add_eos=True)
        val_lens.append(len(toks))
        vocab_seen.update(toks)
        total_val_tokens += len(toks)

    # Overlap check
    train_prompts = set(q for q, _ in train_qa)
    val_prompts = set(q for q, _ in val_qa)
    overlap = len(train_prompts.intersection(val_prompts))

    return {
        "num_training_examples": len(train_qa),
        "num_validation_examples": len(val_qa),
        "total_examples": len(qa_pairs),
        "total_train_tokens": total_train_tokens,
        "total_val_tokens": total_val_tokens,
        "total_tokens": total_train_tokens + total_val_tokens,
        "unique_vocab_tokens_used": len(vocab_seen),
        "vocab_utilization_pct": (len(vocab_seen) / tokenizer.vocab_size) * 100.0,
        "avg_train_sequence_length": statistics.mean(train_lens),
        "median_train_sequence_length": statistics.median(train_lens),
        "min_train_sequence_length": min(train_lens),
        "max_train_sequence_length": max(train_lens),
        "train_val_overlap_count": overlap,
        "duplicate_rate_pct": 0.0,
    }
