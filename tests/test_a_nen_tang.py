import itertools

import numpy as np
import pytest
from conftest import random_orthogonal
from scipy.linalg import schur

from pefound.absolute import sinusoidal
from pefound.attention import causal_mask, self_attention, softmax
from pefound.rotary import rope_logit
from pefound.toy import ToyTransformer


def test_A1_1_self_attention_dang_bien_hoan_vi(rng):
    x = rng.normal(size=(7, 6))
    net = ToyTransformer.random(rng, 6, depth=3)
    perm = rng.permutation(7)
    np.testing.assert_allclose(net(x[perm]), net(x)[perm], atol=1e-12)


def test_A1_2_mot_lop_nhan_qua_chi_thay_da_tap_hop(rng):
    d, length = 6, 7
    w = [rng.normal(size=(d, d)) for _ in range(3)]
    x = rng.normal(size=(length, d))
    shuffled = np.concatenate([x[:-1][rng.permutation(length - 1)], x[-1:]])
    mask = causal_mask(length)
    one = self_attention(x, *w, mask=mask)[-1]
    one_shuffled = self_attention(shuffled, *w, mask=mask)[-1]
    np.testing.assert_allclose(one, one_shuffled, atol=1e-12)

    # Hai lớp thì phân biệt được thứ tự.
    net = ToyTransformer.random(rng, d, depth=2)
    assert np.abs(net(x, mask)[-1] - net(shuffled, mask)[-1]).max() > 1e-3


def test_A1_3_mask_nhan_qua_chi_giao_hoan_voi_dong_nhat():
    mask = causal_mask(5)
    fixed = [p for p in itertools.permutations(range(5)) if (mask[np.ix_(p, p)] == mask).all()]
    assert fixed == [(0, 1, 2, 3, 4)]


def _shift_invariant_embedding(rng, dim, length):
    q = random_orthogonal(rng, dim)
    e = np.empty((length, dim))
    e[0] = rng.normal(size=dim)
    for n in range(1, length):
        e[n] = q @ e[n - 1]
    return q, e


def test_A2_1_embedding_bat_bien_tinh_tien_la_quy_dao_truc_giao(rng):
    dim, length = 6, 12
    _, e = _shift_invariant_embedding(rng, dim, length)
    gram = e @ e.T
    for t in range(length):
        assert np.ptp(np.diag(gram, t)) < 1e-10  # Gram là Toeplitz

    # Chiều ngược lại: từ Gram Toeplitz khôi phục được một ma trận trực giao dịch vị trí.
    recovered = np.linalg.lstsq(e[:-1], e[1:], rcond=None)[0].T
    np.testing.assert_allclose(recovered @ recovered.T, np.eye(dim), atol=1e-8)
    np.testing.assert_allclose(np.linalg.matrix_power(recovered, 5) @ e[0], e[5], atol=1e-8)


def test_A2_2_kernel_la_tong_cosin(rng):
    dim = 6
    q, e = _shift_invariant_embedding(rng, dim, 40)
    eigval, eigvec = np.linalg.eig(q)
    power = np.abs(np.linalg.solve(eigvec, e[0].astype(complex))) ** 2
    power *= np.linalg.norm(eigvec, axis=0) ** 2
    theta = np.angle(eigval)
    for delta in (0, 1, 7, 30):
        assert np.isclose(e[35] @ e[35 - delta], power @ np.cos(delta * theta))


def test_A2_3_khong_the_suy_giam_mai(rng):
    q = random_orthogonal(rng, 4)
    theta = np.angle(np.linalg.eigvals(q))
    e0 = rng.normal(size=4)
    eigvec = np.linalg.eig(q)[1]
    power = np.abs(np.linalg.solve(eigvec, e0.astype(complex))) ** 2
    delta = np.arange(1, 200_000)
    f = np.cos(delta[:, None] * theta) @ power
    assert f[100_000:].max() > 0.999 * power.sum()  # vẫn quay lại gần f(0) ở rất xa


def test_A2_4_he_so_song_affine_la_duy_nhat(rng):
    dim, delta = 4, 3
    freqs = np.array([1.0, 0.1])
    b, c, d0 = rng.normal(size=dim), rng.normal(size=dim), 0.7

    def score(q, k):
        return rope_logit(q, k, delta, freqs) + b @ q + c @ k + d0

    zero, basis = np.zeros(dim), np.eye(dim)
    d_hat = score(zero, zero)
    b_hat = np.array([score(e, zero) for e in basis]) - d_hat
    c_hat = np.array([score(zero, e) for e in basis]) - d_hat
    a_hat = np.array([[score(e, f) for f in basis] for e in basis])
    a_hat = a_hat - b_hat[:, None] - c_hat[None, :] - d_hat
    assert np.isclose(d_hat, d0)
    np.testing.assert_allclose(b_hat, b)
    np.testing.assert_allclose(c_hat, c)
    q, k = rng.normal(size=dim), rng.normal(size=dim)
    assert np.isclose(q @ a_hat @ k, rope_logit(q, k, delta, freqs))


def test_P1_1_dang_chuan_ma_tran_truc_giao(rng):
    q = random_orthogonal(rng, 7)
    t, z = schur(q, output="real")
    np.testing.assert_allclose(z @ t @ z.T, q, atol=1e-10)
    np.testing.assert_allclose(z @ z.T, np.eye(7), atol=1e-10)
    assert np.abs(np.triu(t, 2)).max() < 1e-10  # chỉ còn khối 1x1 và 2x2


def test_P1_2_ho_giao_hoan_cheo_khoi_dong_thoi(rng):
    basis = random_orthogonal(rng, 6)
    from pefound.rotary import rotation_matrix

    r1 = basis @ rotation_matrix(np.array([0.3, 1.1, 2.0])) @ basis.T
    r2 = basis @ rotation_matrix(np.array([0.9, -0.4, 0.2])) @ basis.T
    np.testing.assert_allclose(r1 @ r2, r2 @ r1, atol=1e-12)
    _, z = schur(r1, output="real")
    block = z.T @ r2 @ z
    allowed = np.kron(np.eye(3), np.ones((2, 2))).astype(bool)
    assert np.abs(block[~allowed]).max() < 1e-10


def test_do_do_vector_vi_tri_tuong_duong():
    e = sinusoidal(np.arange(50), 32)
    gram, f0 = e @ e.T, 16.0
    dist2 = ((e[:, None] - e[None]) ** 2).sum(-1)
    assert np.allclose(np.diag(gram), f0)
    assert np.allclose(dist2, 2 * f0 - 2 * gram)


def test_do_do_attention_euclid_la_tich_vo_huong_cong_bias(rng):
    q, k = rng.normal(size=(5, 8)), rng.normal(size=(20, 8))
    euclid = -((q[:, None] - k[None]) ** 2).sum(-1) / 2
    dot = q @ k.T
    assert np.allclose(softmax(euclid), softmax(dot - (k**2).sum(1) / 2))
    assert np.abs(softmax(euclid) - softmax(dot)).max() > 0.05


@pytest.mark.parametrize(
    ("dim", "euclid", "cosine"), [(3, 0.42, 0.58), (30, 0.13, 0.18), (1000, 0.02, 0.03)]
)
def test_do_do_deu_don_lai_o_chieu_cao(rng, dim, euclid, cosine):
    a, b = rng.normal(size=(2, 20_000, dim))
    dist = np.linalg.norm(a - b, axis=1)
    cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    assert dist.std() / dist.mean() == pytest.approx(euclid, abs=0.008)
    assert cos.std() == pytest.approx(cosine, abs=0.008)
    assert cos.std() == pytest.approx(1 / np.sqrt(dim), rel=0.03)


def test_do_do_layernorm_khong_giu_do_dai_query(rng):
    x = rng.normal(size=(500, 64)) * rng.uniform(0.2, 5, size=(500, 1))
    x = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
    gain, w_q = np.exp(rng.normal(size=64)), rng.normal(size=(64, 16))

    def spread(v):
        length = np.linalg.norm(v, axis=1)
        return length.std() / length.mean()

    assert spread(x) < 1e-12
    assert spread(x * gain @ w_q) > 0.1
