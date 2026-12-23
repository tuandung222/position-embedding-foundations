"""Lời giải tham khảo cho ``katas/bai_lam.py``. Chỉ mở sau khi đã tự làm."""

from __future__ import annotations

import numpy as np


def kata_1_two_orders(net, tokens):
    swapped = tokens.copy()
    swapped[[0, 1]] = swapped[[1, 0]]
    return tokens, swapped


def kata_2_recover_shift(embeddings):
    solution = np.linalg.lstsq(embeddings[:-1], embeddings[1:], rcond=None)[0].T
    # Nếu embedding không sinh ra cả R^d thì bổ sung đẳng cấu trên phần bù trực giao.
    u, s, vt = np.linalg.svd(embeddings, full_matrices=True)
    null = vt[(s > 1e-9 * s[0]).sum() :]
    return solution + null.T @ null


def kata_3_relative_bilinear(freqs, target_delta):
    dim = 2 * len(freqs)
    out = np.zeros((dim, dim))
    for k, w in enumerate(freqs):
        c, s = np.cos(w * target_delta), np.sin(w * target_delta)
        out[2 * k : 2 * k + 2, 2 * k : 2 * k + 2] = [[c, -s], [s, c]]
    return out


def kata_4_rel_shift(scores):
    length = scores.shape[0]
    flat = np.pad(scores, ((0, 0), (0, 1))).reshape(-1)[: length * (2 * length - 1)]
    return flat.reshape(length, -1)[:, length - 1 :]


def kata_5_log_buckets(distance, exact, total, limit):
    distance = np.asarray(distance)
    ratio = np.log(np.maximum(distance, 1) / exact) / np.log(limit / exact)
    coarse = np.minimum(exact + np.floor(ratio * (total - exact)), total - 1)
    return np.where(distance < exact, distance, coarse).astype(int)


def kata_6_summable_bias(length):
    return -2.0 * np.log1p(np.arange(length))


def kata_7_rope(x, positions, freqs):
    angles = np.asarray(positions, dtype=float)[:, None] * freqs
    z = (x[:, 0::2] + 1j * x[:, 1::2]) * np.exp(1j * angles)
    return np.stack([z.real, z.imag], axis=-1).reshape(x.shape)


def kata_8_key_for_distance(query, target_delta, freqs):
    return kata_7_rope(query[None], np.array([target_delta]), freqs)[0]


def kata_9_extend_frequencies(freqs, train_length, scale):
    turns = train_length * freqs / (2 * np.pi)
    keep = np.clip((turns - 1) / 31, 0, 1)
    return freqs * (keep + (1 - keep) / scale)


def kata_10_diagonal_frequencies(dim):
    count = dim // 2
    radius = 100.0 ** (-np.arange(count) / count)
    angle = np.pi * (np.arange(count) + 0.5) / count
    return np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)
