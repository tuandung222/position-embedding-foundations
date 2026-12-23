"""Vẽ các hình trong bài giảng. Chạy: ``uv run python scripts/ve_hinh.py``."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from pefound.absolute import cosine_kernel, cosine_kernel_log, geometric_frequencies
from pefound.attention import softmax
from pefound.relative import kerple_log_bias, tail_mass
from pefound.rotary import axial_frequencies, rope, rope_logit, rope_nd
from pefound.scaling import ntk_frequencies, pi_frequencies, turns, yarn_frequencies

OUT = Path(__file__).resolve().parents[1] / "docs" / "assets"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)

plt.rcParams.update(
    {
        "svg.hashsalt": "pefound",
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#bbbbbb",
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
        "legend.frameon": False,
    }
)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def kernel() -> None:
    fig, ax = plt.subplots(figsize=(7, 3.6))
    t = np.unique(np.geomspace(1, 5000, 500).astype(int))
    even = np.cos(np.outer(t, np.linspace(1e-4, 1, 256))).mean(axis=1)
    ax.plot(t, cosine_kernel(t, 512), color=BLUE, label="tần số cấp số nhân (sinusoidal, d = 512)")
    ax.plot(t, even, color=ORANGE, label="tần số cách đều, cùng khoảng [1e-4, 1]")
    line = np.geomspace(3, 5000, 50)
    label = "xấp xỉ 1 - (ln Δ + γ) / ln 10000"
    ax.plot(line, cosine_kernel_log(line), color=MUTED, lw=1.5, ls=(0, (6, 4)), label=label)
    ax.set(xscale="log", xlabel="khoảng cách Δ (thang log)", ylabel="độ tương tự trung bình")
    ax.legend(loc="upper right")
    save(fig, "b1-kernel")


def summability() -> None:
    fig, ax = plt.subplots(figsize=(7, 3.6))
    lengths = np.unique(np.geomspace(300, 10**6, 40).astype(int))
    series = [
        ("bị chặn dưới (kiểu T5)", lambda t: np.where(t < 91, 0.0, -5.0), BLUE, 0.035),
        ("log, r₁ = 0.5", lambda t: kerple_log_bias(t, 0.5, 1.0), ORANGE, -0.035),
        ("log, r₁ = 1", lambda t: kerple_log_bias(t, 1.0, 1.0), AQUA, 0),
        ("tuyến tính, m = 1/64", lambda t: -t / 64, YELLOW, 0),
    ]
    for name, fn, color, nudge in series:
        y = [tail_mass(fn(np.arange(n)), 200) for n in lengths]
        ax.plot(lengths, y, color=color, label=name)
        ax.annotate(name, (lengths[-1], y[-1] + nudge), xytext=(6, 0), va="center",
                    textcoords="offset points", fontsize=9)  # fmt: skip
    ax.set(xscale="log", ylim=(0, 1.04), xlabel="độ dài ngữ cảnh L (thang log)")
    ax.set_ylabel("khối lượng attention ở Δ ≥ 200")
    save(fig, "c3-kha-tong")


def rope_decay() -> None:
    rng = np.random.default_rng(3)
    freqs = geometric_frequencies(128)
    q = rng.normal(size=128)
    q *= np.sqrt(128) / np.linalg.norm(q)
    t = np.arange(0, 1001)
    other = rng.normal(size=128)
    other *= np.sqrt(128) / np.linalg.norm(other)
    cases = [
        ("k = q", q),
        ("k ngẫu nhiên, độc lập với q", other),
        ("k = R(600) q", rope(q[None], np.array([600]), freqs)[0]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 2.9), sharey=True)
    for ax, (name, k) in zip(axes, cases, strict=True):
        ax.plot(t, rope_logit(q, k, t, freqs) / 128, color=BLUE, lw=1.3)
        ax.set_title(name)
        ax.set_xlabel("khoảng cách Δ")
    axes[0].set_ylabel("logit / |q||k|")
    fig.tight_layout()
    save(fig, "d2-suy-giam")


def context_extension() -> None:
    dim, s, train = 128, 8.0, 4096
    base = geometric_frequencies(dim)
    k = np.arange(dim // 2)
    r = turns(base, train)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(k, yarn_frequencies(dim, s, train) / base, color=BLUE, label="YaRN (theo số vòng)")
    ax.plot(k, ntk_frequencies(dim, s) / base, color=ORANGE, label="NTK-aware")
    ax.plot(k, pi_frequencies(dim, s) / base, color=AQUA, label="Position Interpolation")
    for value, text, side in ((32, "32 vòng", -1), (1, "1 vòng", 1)):
        x = np.interp(-np.log(value), -np.log(r), k)
        ax.axvline(x, color=MUTED, lw=1.5, ls=(0, (6, 4)))
        align = "right" if side < 0 else "left"
        ax.text(x + 0.7 * side, 0.3 if side < 0 else 0.6, text, color=MUTED, fontsize=9, ha=align)
    ax.set(xlabel="chỉ số cặp kênh k (trái: nhanh, phải: chậm)", ylim=(0, 1.05))
    ax.set_ylabel("tần số mới / tần số cũ")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=3, columnspacing=1.4)
    save(fig, "d4-keo-dai")


def axial_vs_mixed() -> None:
    dim, half = 128, 8
    axis = np.arange(-half, half + 1)
    grid = np.stack(np.meshgrid(axis, axis, indexing="ij"), -1).reshape(-1, 2)
    targets = np.array([[-4, -4], [4, 4]])
    angle = np.pi * np.arange(dim // 2) * (np.sqrt(5) - 1)  # hướng rải đều theo tỉ lệ vàng
    radius = np.linalg.norm(axial_frequencies(dim), axis=1)
    mixed = np.stack([radius * np.cos(angle), radius * np.sin(angle)], 1)
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6))
    q = np.ones(dim)
    for ax, vectors, name in (
        (axes[0], axial_frequencies(dim), "axial: mỗi kênh một trục"),
        (axes[1], mixed, "mixed: vector tần số hướng tùy ý"),
    ):
        k = rope_nd(q[None], targets, vectors).sum(axis=0)
        s = rope_nd(k[None], -grid, vectors) @ q
        a = softmax(0.25 * s).reshape(len(axis), -1).T  # hàng là trục y
        im = ax.imshow(a, cmap=SEQUENTIAL, origin="lower", extent=(-8.5, 8.5, -8.5, 8.5))
        ax.set(title=name, xlabel="Δ theo trục x", ylabel="Δ theo trục y")
        ax.set_xticks([-8, -4, 0, 4, 8])
        ax.set_yticks([-8, -4, 0, 4, 8])
        ax.grid(False)
        bar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        bar.outline.set_visible(False)
    fig.tight_layout()
    save(fig, "d5-axial-mixed")


if __name__ == "__main__":
    kernel()
    summability()
    rope_decay()
    context_extension()
    axial_vs_mixed()
    print("Đã vẽ:", ", ".join(sorted(p.name for p in OUT.glob("*.svg"))))
