"""Chấm kata bằng tính chất toán học. Mặc định chấm ``bai_lam.py``.

``PE_SOLUTIONS=1 uv run pytest katas`` chấm lời giải tham khảo, dùng để kiểm tra chính bộ test.
"""

import importlib
import os

import numpy as np
import pytest

from pefound.attention import causal_mask, self_attention

NAME = "katas.solutions.bai_mau" if os.environ.get("PE_SOLUTIONS") else "katas.bai_lam"
sol = importlib.import_module(NAME)
FREQS = 10_000.0 ** (-np.arange(8) / 8)


@pytest.fixture
def rng():
    return np.random.default_rng(7)


def run(fn, *args):
    try:
        return fn(*args)
    except NotImplementedError:
        pytest.skip("chưa làm")


def test_kata_1(rng):
    w = [rng.normal(size=(5, 5)) for _ in range(3)]

    def net(x):
        return self_attention(x, *w, mask=causal_mask(len(x)))

    tokens = rng.normal(size=(6, 5))
    a, b = run(sol.kata_1_two_orders, net, tokens)
    key = lambda z: z[np.lexsort(z.T)]  # noqa: E731
    np.testing.assert_allclose(key(a), key(tokens))
    np.testing.assert_allclose(key(b), key(tokens))
    assert np.abs(a - b).max() > 1e-6, "hai chuỗi phải khác nhau"
    np.testing.assert_allclose(net(a)[-1], net(b)[-1], atol=1e-10)


def test_kata_2(rng):
    q, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    e = [rng.normal(size=5)]
    for _ in range(20):
        e.append(q @ e[-1])
    e = np.array(e)
    out = run(sol.kata_2_recover_shift, e)
    np.testing.assert_allclose(out @ out.T, np.eye(5), atol=1e-7)
    np.testing.assert_allclose(e[:-1] @ out.T, e[1:], atol=1e-7)


@pytest.mark.parametrize("target", [0, 5, 42])
def test_kata_3(target):
    angle = np.arange(80)[:, None] * FREQS
    e = np.stack([np.cos(angle), np.sin(angle)], -1).reshape(80, -1)
    scores = e @ run(sol.kata_3_relative_bilinear, FREQS, target) @ e.T
    for t in range(-79, 80):
        assert np.ptp(np.diag(scores, t)) < 1e-9, "logit chưa thuần tương đối"
    assert int(np.argmax(scores[:, 0])) == target


def test_kata_4(rng):
    s = rng.normal(size=(7, 13))
    out = run(sol.kata_4_rel_shift, s)
    want = np.array([[s[m, n - m + 6] for n in range(7)] for m in range(7)])
    np.testing.assert_array_equal(out, want)


def test_kata_5():
    d = np.arange(0, 2000)
    b = run(sol.kata_5_log_buckets, d, 16, 32, 128)
    assert (b[:16] == d[:16]).all()
    assert (np.diff(b) >= 0).all() and b.max() == 31 and (b[128:] == 31).all()
    width = np.bincount(b)[16:31]
    assert width[-1] > 4 * width[0], "các bucket xa phải rộng dần theo cấp số nhân"


def test_kata_6():
    b = run(sol.kata_6_summable_bias, 1_000_000)
    for n in (10_000, 100_000, 1_000_000):
        w = np.exp(b[:n] - b[:n].max())
        assert w[1000:].sum() / w.sum() < 0.05
    slope = np.abs(b[[1000, 10_000, 100_000, 999_999]]) / np.array([1e3, 1e4, 1e5, 1e6])
    assert (np.diff(slope) < 0).all() and slope[-1] < 1e-3, "b(t)/t phải tiến về 0"


def test_kata_7(rng):
    x, y = rng.normal(size=(2, 1, 16))
    f = lambda z, p: run(sol.kata_7_rope, z, np.array([p]), FREQS)  # noqa: E731
    np.testing.assert_allclose(f(x, 0), x, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(f(x, 77)), np.linalg.norm(x))
    values = [(f(x, 9 + s) @ f(y, 4 + s).T).item() for s in (0, 13, 500)]
    np.testing.assert_allclose(values, values[0], atol=1e-9)
    assert abs(values[0] - (f(x, 40) @ f(y, 4).T).item()) > 1e-3, "logit phải phụ thuộc khoảng cách"
    np.testing.assert_allclose(f(f(x, 3), 4), f(x, 7), atol=1e-10)


@pytest.mark.parametrize("target", [0, 23, 1500])
def test_kata_8(rng, target):
    q = rng.normal(size=16)
    k = run(sol.kata_8_key_for_distance, q, target, FREQS)
    m = np.arange(3000)
    s = run(sol.kata_7_rope, np.tile(q, (3000, 1)), m, FREQS) @ k
    order = np.argsort(s)
    assert order[-1] == target and s[order[-1]] > s[order[-2]]


def test_kata_9():
    freqs = 10_000.0 ** (-np.arange(64) / 64)
    length, scale = 4096, 8.0
    new = run(sol.kata_9_extend_frequencies, freqs, length, scale)
    turns = length * freqs / (2 * np.pi)
    ratio = new / freqs
    np.testing.assert_allclose(ratio[turns > 32], 1)
    slow = turns < 1
    assert (new[slow] * scale * length <= freqs[slow] * length * (1 + 1e-9)).all()
    assert (np.diff(ratio) <= 1e-12).all()


def test_kata_10(rng):
    vec = run(sol.kata_10_diagonal_frequencies, 16)
    assert vec.shape == (8, 2)
    grid = np.stack(np.meshgrid(np.arange(6), np.arange(6), indexing="ij"), -1)
    h = rng.normal(size=8) + 1j * rng.normal(size=8)
    s = np.real(np.exp(1j * (grid @ vec.T)) @ h)
    assert np.abs(s - s[:1] - s[:, :1] + s[0, 0]).max() > 0.1
