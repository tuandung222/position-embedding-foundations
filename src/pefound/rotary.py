"""RoPE, xPos và RoPE nhiều chiều."""

from __future__ import annotations

import numpy as np


def rotation_matrix(angles: np.ndarray) -> np.ndarray:
    """Ma trận chéo khối gồm các phép quay 2x2 theo ``angles``."""
    dim = 2 * len(angles)
    out = np.zeros((dim, dim))
    for k, a in enumerate(angles):
        out[2 * k : 2 * k + 2, 2 * k : 2 * k + 2] = [
            [np.cos(a), -np.sin(a)],
            [np.sin(a), np.cos(a)],
        ]
    return out


def rope(x: np.ndarray, positions: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """RoPE xếp xen kẽ: cặp kênh (2k, 2k+1) quay góc positions * freqs[k]."""
    angles = np.asarray(positions, dtype=float)[:, None] * freqs
    c, s = np.cos(angles), np.sin(angles)
    even, odd = x[..., 0::2], x[..., 1::2]
    out = np.empty(np.broadcast_shapes(x.shape, (len(angles), x.shape[-1])))
    out[..., 0::2] = c * even - s * odd
    out[..., 1::2] = s * even + c * odd
    return out


def rope_half(x: np.ndarray, positions: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """RoPE xếp hai nửa: cặp kênh (k, k + d/2) quay góc positions * freqs[k]."""
    angles = np.asarray(positions, dtype=float)[:, None] * freqs
    c = np.concatenate([np.cos(angles)] * 2, axis=-1)
    s = np.concatenate([np.sin(angles)] * 2, axis=-1)
    half = x.shape[-1] // 2
    rotated = np.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return c * x + s * rotated


def interleaved_to_half(dim: int) -> np.ndarray:
    """Hoán vị ``perm`` sao cho ``x[..., perm]`` chuyển từ xếp xen kẽ sang xếp hai nửa."""
    return np.concatenate([np.arange(0, dim, 2), np.arange(1, dim, 2)])


def rope_logit(q: np.ndarray, k: np.ndarray, delta: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """Re sum_k q_k conj(k_k) exp(i * delta * freqs_k), đúng bằng <R(m)q, R(n)k>."""
    qc = q[0::2] + 1j * q[1::2]
    kc = k[0::2] + 1j * k[1::2]
    phase = np.exp(1j * np.asarray(delta, dtype=float)[..., None] * freqs)
    return np.real(phase @ (qc * np.conj(kc)))


def xpos_decay(dim: int, gamma: float = 0.4) -> np.ndarray:
    """zeta_k = (2k/dim + gamma) / (1 + gamma), nhỏ ở kênh tần số cao."""
    return (2.0 * np.arange(dim // 2) / dim + gamma) / (1.0 + gamma)


def xpos_logit(
    q: np.ndarray,
    k: np.ndarray,
    delta: np.ndarray,
    freqs: np.ndarray,
    zeta: np.ndarray,
    scale_base: float = 512.0,
) -> np.ndarray:
    qc = q[0::2] + 1j * q[1::2]
    kc = k[0::2] + 1j * k[1::2]
    d = np.asarray(delta, dtype=float)[..., None]
    return np.real((zeta ** (d / scale_base) * np.exp(1j * d * freqs)) @ (qc * np.conj(kc)))


def axial_frequencies(dim: int, base: float = 100.0) -> np.ndarray:
    """Vector tần số 2D của axial RoPE, shape (dim/2, 2): mỗi cặp kênh chỉ thấy một trục."""
    if dim % 4:
        raise ValueError("dim phải chia hết cho 4")
    axis = base ** (-np.arange(dim // 4) / (dim // 4))
    out = np.zeros((dim // 2, 2))
    out[0::2, 0] = axis
    out[1::2, 1] = axis
    return out


def rope_nd(x: np.ndarray, coords: np.ndarray, freq_vectors: np.ndarray) -> np.ndarray:
    """RoPE nhiều chiều: cặp kênh k quay góc <freq_vectors[k], coords>."""
    angles = coords @ freq_vectors.T
    out = np.empty(np.broadcast_shapes(x.shape, (len(angles), x.shape[-1])))
    out[..., 0::2] = np.cos(angles) * x[..., 0::2] - np.sin(angles) * x[..., 1::2]
    out[..., 1::2] = np.sin(angles) * x[..., 0::2] + np.cos(angles) * x[..., 1::2]
    return out
