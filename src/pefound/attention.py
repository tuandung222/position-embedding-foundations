"""Self-attention tối giản, viết để đọc và để kiểm chứng định lý."""

from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    weights = np.exp(shifted)
    return weights / weights.sum(axis=axis, keepdims=True)


def causal_mask(length: int) -> np.ndarray:
    """Ma trận bool, ``mask[m, n]`` là True khi query ``m`` được nhìn key ``n``."""
    return np.tril(np.ones((length, length), dtype=bool))


def self_attention(
    x: np.ndarray,
    w_q: np.ndarray,
    w_k: np.ndarray,
    w_v: np.ndarray,
    mask: np.ndarray | None = None,
    bias: np.ndarray | None = None,
) -> np.ndarray:
    """Một đầu attention: softmax(QK^T / sqrt(d_k) + bias) V."""
    q, k, v = x @ w_q, x @ w_k, x @ w_v
    logits = q @ k.T / np.sqrt(k.shape[-1])
    if bias is not None:
        logits = logits + bias
    if mask is not None:
        logits = np.where(mask, logits, -np.inf)
    return softmax(logits) @ v


def distance_matrix(length: int) -> np.ndarray:
    """``D[m, n] = m - n``."""
    pos = np.arange(length)
    return pos[:, None] - pos[None, :]
