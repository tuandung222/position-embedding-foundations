"""Position embedding tương đối dạng bias và dạng vector."""

from __future__ import annotations

import numpy as np

from pefound.attention import distance_matrix


def shaw_index(length: int, clip: int) -> np.ndarray:
    """Chỉ số vào bảng 2*clip + 1 vector của Shaw et al.: clip(n - m) + clip."""
    return np.clip(-distance_matrix(length), -clip, clip) + clip


def rel_shift(scores: np.ndarray) -> np.ndarray:
    """Đổi ma trận đánh chỉ số theo khoảng cách sang đánh chỉ số theo key.

    ``scores[m, c]`` ứng với ``n - m = c - (L - 1)``, shape ``(L, 2L - 1)``.
    Trả về ``out[m, n] = scores[m, n - m + L - 1]`` mà không dùng fancy indexing.
    """
    length, width = scores.shape
    if width != 2 * length - 1:
        raise ValueError("cần shape (L, 2L - 1)")
    padded = np.concatenate([scores, np.zeros((length, 1), scores.dtype)], axis=1)
    flat = padded.reshape(-1)[: length * width]
    return flat.reshape(length, width)[:, length - 1 :]


def t5_bucket(
    relative_position: np.ndarray,
    bidirectional: bool = True,
    num_buckets: int = 32,
    max_distance: int = 128,
) -> np.ndarray:
    """Bucket của T5. ``relative_position = n - m`` (vị trí key trừ vị trí query)."""
    rel = np.asarray(relative_position)
    offset = np.zeros_like(rel)
    if bidirectional:
        num_buckets //= 2
        offset = np.where(rel > 0, num_buckets, 0)
        dist = np.abs(rel)
    else:
        dist = np.maximum(-rel, 0)
    exact = num_buckets // 2
    ratio = np.log(np.maximum(dist, 1) / exact) / np.log(max_distance / exact)
    coarse = np.minimum(exact + (ratio * (num_buckets - exact)).astype(int), num_buckets - 1)
    return offset + np.where(dist < exact, dist, coarse)


def alibi_slopes(num_heads: int) -> np.ndarray:
    """m_h = 2^(-8h / H) với h = 1..H (H là lũy thừa của 2)."""
    return 2.0 ** (-8.0 * np.arange(1, num_heads + 1) / num_heads)


def alibi_bias(delta: np.ndarray, slope: float) -> np.ndarray:
    return -slope * np.abs(delta)


def kerple_power_bias(delta: np.ndarray, r1: float, r2: float) -> np.ndarray:
    return -r1 * np.abs(delta).astype(float) ** r2


def kerple_log_bias(delta: np.ndarray, r1: float, r2: float) -> np.ndarray:
    return -r1 * np.log1p(r2 * np.abs(delta))


def tail_mass(bias: np.ndarray, distance: int) -> float:
    """Khối lượng attention rơi vào khoảng cách >= distance khi nội dung không phân biệt.

    ``bias[t]`` là bias tại khoảng cách ``t = 0..L-1``.
    """
    weights = np.exp(bias - np.max(bias))
    return float(weights[distance:].sum() / weights.sum())


def is_conditionally_pd(kernel: np.ndarray, tol: float = 1e-9) -> bool:
    """Kiểm tra c^T K c >= 0 với mọi c có tổng bằng 0."""
    n = kernel.shape[0]
    center = np.eye(n) - np.ones((n, n)) / n
    scale = max(1.0, float(np.abs(kernel).max()))
    return bool(np.linalg.eigvalsh(center @ kernel @ center).min() >= -tol * scale * n)
