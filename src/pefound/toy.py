"""Transformer thu nhỏ với trọng số ngẫu nhiên, dùng để kiểm tra tính đối xứng."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from pefound.attention import softmax

LogitFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass
class ToyTransformer:
    """Mỗi lớp gồm attention một đầu và MLP, đều có residual. Không có layer norm."""

    layers: list[dict[str, np.ndarray]]

    @classmethod
    def random(cls, rng: np.random.Generator, dim: int, depth: int) -> ToyTransformer:
        def block() -> dict[str, np.ndarray]:
            names = ("q", "k", "v", "a", "b")
            return {name: rng.normal(size=(dim, dim)) / np.sqrt(dim) for name in names}

        return cls([block() for _ in range(depth)])

    def __call__(
        self,
        x: np.ndarray,
        mask: np.ndarray | None = None,
        logit_fn: LogitFn | None = None,
    ) -> np.ndarray:
        """``logit_fn(q, k)`` cho phép thay công thức logit; mặc định là QK^T / sqrt(d)."""
        for w in self.layers:
            q, k = x @ w["q"], x @ w["k"]
            logits = logit_fn(q, k) if logit_fn else q @ k.T / np.sqrt(x.shape[1])
            if mask is not None:
                logits = np.where(mask, logits, -np.inf)
            x = x + softmax(logits) @ (x @ w["v"])
            x = x + np.tanh(x @ w["a"]) @ w["b"]
        return x
