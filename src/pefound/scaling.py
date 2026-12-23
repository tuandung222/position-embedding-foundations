"""Kéo dài ngữ cảnh cho RoPE: PI, NTK-aware, YaRN."""

from __future__ import annotations

import numpy as np

from pefound.absolute import geometric_frequencies


def turns(freqs: np.ndarray, train_length: int) -> np.ndarray:
    """Số vòng quay mỗi kênh thực hiện trong cửa sổ huấn luyện: L * theta / (2 pi)."""
    return train_length * freqs / (2 * np.pi)


def pi_frequencies(dim: int, scale: float, base: float = 10_000.0) -> np.ndarray:
    """Position Interpolation: chia mọi tần số cho ``scale`` (tương đương nén vị trí)."""
    return geometric_frequencies(dim, base) / scale


def ntk_frequencies(dim: int, scale: float, base: float = 10_000.0) -> np.ndarray:
    """NTK-aware: đổi base thành base * scale^(d / (d - 2))."""
    return geometric_frequencies(dim, base * scale ** (dim / (dim - 2)))


def yarn_frequencies(
    dim: int,
    scale: float,
    train_length: int,
    base: float = 10_000.0,
    alpha: float = 1.0,
    beta: float = 32.0,
) -> np.ndarray:
    """NTK-by-parts của YaRN: nội suy tuyến tính theo số vòng quay."""
    freqs = geometric_frequencies(dim, base)
    keep = np.clip((turns(freqs, train_length) - alpha) / (beta - alpha), 0.0, 1.0)
    return (1 - keep) * freqs / scale + keep * freqs


def yarn_embedding_scale(scale: float) -> float:
    """sqrt(1/t) = 0.1 ln(s) + 1, nhân vào cả q và k sau khi quay."""
    return 0.1 * np.log(scale) + 1.0 if scale > 1 else 1.0


def interpolation_error_bound(dim: int, base: float = 10_000.0) -> float:
    """Cận đúng cho sai số nội suy giữa hai vị trí nguyên kề nhau, với max|h_j| = 1.

    Bằng (1/8) * sum_j theta_j^2, xem Mệnh đề D4.2.
    """
    return float(np.sum(geometric_frequencies(dim, base) ** 2) / 8.0)
