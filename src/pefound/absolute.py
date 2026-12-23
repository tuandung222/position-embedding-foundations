"""Position embedding tuyệt đối: sinusoidal và các công cụ phân tích nó."""

from __future__ import annotations

import numpy as np
from scipy.special import sici


def geometric_frequencies(dim: int, base: float = 10_000.0) -> np.ndarray:
    """omega_k = base^(-2k/dim) với k = 0..dim/2 - 1."""
    if dim % 2:
        raise ValueError("dim phải chẵn")
    return base ** (-2.0 * np.arange(dim // 2) / dim)


def sinusoidal(positions: np.ndarray, dim: int, base: float = 10_000.0) -> np.ndarray:
    """Bảng sinusoidal của Vaswani et al. (2017): kênh chẵn là sin, kênh lẻ là cos."""
    angles = np.asarray(positions, dtype=float)[:, None] * geometric_frequencies(dim, base)
    table = np.empty((angles.shape[0], dim))
    table[:, 0::2] = np.sin(angles)
    table[:, 1::2] = np.cos(angles)
    return table


def shift_matrix(offset: float, dim: int, base: float = 10_000.0) -> np.ndarray:
    """Ma trận M(t) thỏa e(p + t) = M(t) e(p) với mọi p."""
    out = np.zeros((dim, dim))
    for k, omega in enumerate(geometric_frequencies(dim, base)):
        c, s = np.cos(offset * omega), np.sin(offset * omega)
        out[2 * k : 2 * k + 2, 2 * k : 2 * k + 2] = [[c, s], [-s, c]]
    return out


def cosine_kernel(delta: np.ndarray, dim: int, base: float = 10_000.0) -> np.ndarray:
    """Trung bình cos(omega_k * delta) theo k, tức <e(p), e(p - delta)> / (dim / 2)."""
    omega = geometric_frequencies(dim, base)
    return np.cos(np.asarray(delta, dtype=float)[..., None] * omega).mean(axis=-1)


def cosine_kernel_limit(delta: np.ndarray, base: float = 10_000.0) -> np.ndarray:
    """Giới hạn dim -> vô cùng: [Ci(delta) - Ci(delta / base)] / ln(base), delta > 0."""
    delta = np.asarray(delta, dtype=float)
    return (sici(delta)[1] - sici(delta / base)[1]) / np.log(base)


def cosine_kernel_log(delta: np.ndarray, base: float = 10_000.0) -> np.ndarray:
    """Xấp xỉ khi 1 << delta << base: 1 - (ln delta + gamma) / ln(base)."""
    return 1.0 - (np.log(np.asarray(delta, dtype=float)) + np.euler_gamma) / np.log(base)


def toeplitz_projection(gram: np.ndarray) -> np.ndarray:
    """Chiếu vuông góc (chuẩn Frobenius) lên không gian ma trận Toeplitz."""
    length = gram.shape[0]
    delta = np.subtract.outer(np.arange(length), np.arange(length))
    out = np.empty_like(gram, dtype=float)
    for t in range(-(length - 1), length):
        on_diagonal = delta == t
        out[on_diagonal] = gram[on_diagonal].mean()
    return out


def relativity_score(gram: np.ndarray) -> float:
    """Tỉ lệ năng lượng của phần Toeplitz sau khi trừ trung bình chung, nằm trong [0, 1]."""
    centered = gram - gram.mean()
    return float(np.sum(toeplitz_projection(centered) ** 2) / np.sum(centered**2))
