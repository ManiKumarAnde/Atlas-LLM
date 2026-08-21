"""
atlas.cache.embedding — Lightweight sentence embedding generator and cosine similarity.
"""

from __future__ import annotations

import math
import threading
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    pass


def cosine_similarity(
    vec1: list[float] | np.ndarray,
    vec2: list[float] | np.ndarray,
) -> float:
    """Compute the cosine similarity between two 1-D vectors.

    Parameters
    ----------
    vec1:
        First embedding vector.
    vec2:
        Second embedding vector.

    Returns
    -------
    float:
        Cosine similarity score in range [-1.0, 1.0].
    """
    u = np.asarray(vec1, dtype=np.float32)
    v = np.asarray(vec2, dtype=np.float32)

    norm_u = np.linalg.norm(u)
    norm_v = np.linalg.norm(v)

    if norm_u < 1e-12 or norm_v < 1e-12:
        return 0.0

    sim = float(np.dot(u, v) / (norm_u * norm_v))
    # Bound to [-1.0, 1.0] to guard against floating-point imprecision
    return max(-1.0, min(1.0, sim))


class EmbeddingModel:
    """CPU-first sentence embedding wrapper."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model: Any = None
        self._lock = threading.Lock()

    def _load_model(self) -> Any:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    try:
                        from sentence_transformers import SentenceTransformer

                        # Force CPU execution
                        self._model = SentenceTransformer(self.model_name, device="cpu")
                    except Exception:
                        # Fallback to Hugging Face transformers AutoModel & AutoTokenizer
                        from transformers import AutoModel, AutoTokenizer
                        import torch

                        class _TransformersFallback:
                            def __init__(self, name: str):
                                self.tokenizer = AutoTokenizer.from_pretrained(name)
                                self.model = AutoModel.from_pretrained(name)
                                self.model.eval()

                            def encode(self, sentences: list[str] | str, normalize_embeddings: bool = True) -> np.ndarray:
                                is_single = isinstance(sentences, str)
                                texts = [sentences] if is_single else sentences

                                encoded_input = self.tokenizer(
                                    texts, padding=True, truncation=True, return_tensors="pt"
                                )
                                with torch.no_grad():
                                    model_output = self.model(**encoded_input)
                                    # Mean pooling
                                    token_embeddings = model_output[0]
                                    input_mask_expanded = (
                                        encoded_input["attention_mask"]
                                        .unsqueeze(-1)
                                        .expand(token_embeddings.size())
                                        .float()
                                    )
                                    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
                                    sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
                                    embeddings = sum_embeddings / sum_mask

                                    if normalize_embeddings:
                                        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

                                arr = embeddings.cpu().numpy()
                                return arr[0] if is_single else arr

                        self._model = _TransformersFallback(self.model_name)
        return self._model

    def encode(self, text: str) -> list[float]:
        """Encode a single text into a normalized 1-D float vector.

        Parameters
        ----------
        text:
            Input text to embed.

        Returns
        -------
        list[float]:
            Embedding vector.
        """
        model = self._load_model()
        vec = model.encode(text, normalize_embeddings=True)
        if hasattr(vec, "tolist"):
            return vec.tolist()
        return list(vec)
