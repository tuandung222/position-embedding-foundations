"""Vài hàm nhỏ cho phần ứng dụng: đọc config RoPE, pha loãng attention, khoảng tin cậy."""

from __future__ import annotations

import numpy as np

from pefound.absolute import geometric_frequencies
from pefound.scaling import turns


def rope_report(config: dict, target_length: int) -> dict:
    """Tóm tắt phần RoPE của một ``config.json`` khi định chạy ở ``target_length``.

    Đọc được cả hai kiểu ghi: ``rope_parameters`` và cặp ``rope_theta``/``rope_scaling``.
    """
    params = config.get("rope_parameters") or config.get("rope_scaling") or {}
    base = params.get("rope_theta") or config.get("rope_theta") or 10_000.0
    head_dim = config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]
    rotary_dim = int(head_dim * params.get("partial_rotary_factor", 1.0))
    original = params.get("original_max_position_embeddings") or config["max_position_embeddings"]
    r = turns(geometric_frequencies(rotary_dim, base), original)
    return {
        "rope_type": params.get("rope_type") or params.get("type") or "default",
        "base": base,
        "original_length": original,
        "scale_needed": max(1.0, target_length / original),
        "channels": len(r),
        "channels_at_risk": int((r < 1).sum()) if target_length > original else 0,
    }


def target_weight(gap: float, distractors: int) -> float:
    """Attention vào token đích khi nó hơn mỗi token nhiễu ``gap`` đơn vị logit."""
    return float(1 / (1 + distractors * np.exp(-gap)))


def wilson_interval(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Khoảng tin cậy Wilson cho một tỉ lệ đúng, mặc định 95%."""
    p = correct / total
    denom = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denom
    half = z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denom
    return float(center - half), float(center + half)
