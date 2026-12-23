import numpy as np

from pefound.absolute import (
    cosine_kernel,
    cosine_kernel_limit,
    cosine_kernel_log,
    geometric_frequencies,
    shift_matrix,
    sinusoidal,
    toeplitz_projection,
)
from pefound.attention import softmax


def test_B1_1_dich_vi_tri_la_anh_xa_tuyen_tinh():
    dim = 16
    p = np.arange(50)
    for t in (1, 7, 123):
        moved = sinusoidal(p, dim) @ shift_matrix(t, dim).T
        np.testing.assert_allclose(moved, sinusoidal(p + t, dim), atol=1e-12)
    m = shift_matrix(3, dim)
    np.testing.assert_allclose(m @ m.T, np.eye(dim), atol=1e-12)


def test_B1_2_kernel_lien_tuc_va_xap_xi_log():
    delta = np.array([3.0, 10.0, 100.0, 1000.0])
    limit = cosine_kernel_limit(delta)
    np.testing.assert_allclose(cosine_kernel(delta, 2**16), limit, atol=2e-3)
    # Xa hai đầu mút thì kernel tuyến tính theo ln(delta).
    np.testing.assert_allclose(limit[1:], cosine_kernel_log(delta[1:]), atol=0.01)


def test_B1_3_mat_do_log_deu_bat_bien_theo_ti_le():
    # Kernel ứng với mật độ 1/omega: K(c * delta) - K(delta) chỉ phụ thuộc c.
    delta = np.array([20.0, 60.0, 200.0])
    drop = cosine_kernel_limit(delta) - cosine_kernel_limit(5 * delta)
    np.testing.assert_allclose(drop, np.log(5) / np.log(10_000), atol=0.01)

    # Tần số cách đều thì không có tính chất này.
    linear = np.linspace(1e-4, 1, 4096)
    k = np.cos(np.outer(np.concatenate([delta, 5 * delta]), linear)).mean(axis=1)
    assert np.ptp(k[:3] - k[3:]) > 0.03


def test_B1_4_chi_ma_tran_giao_hoan_moi_giu_tinh_tuong_doi(rng):
    dim = 8
    e = sinusoidal(np.arange(60), dim)
    q = shift_matrix(1, dim)

    alpha, beta = rng.normal(size=(2, dim // 2))
    good = np.zeros((dim, dim))
    for k in range(dim // 2):
        good[2 * k : 2 * k + 2, 2 * k : 2 * k + 2] = [[alpha[k], -beta[k]], [beta[k], alpha[k]]]
    np.testing.assert_allclose(good @ q, q @ good, atol=1e-12)
    scores = e @ good @ e.T
    assert max(np.ptp(np.diag(scores, t)) for t in range(-59, 60)) < 1e-10

    bad = e @ rng.normal(size=(dim, dim)) @ e.T
    assert max(np.ptp(np.diag(bad, t)) for t in range(-59, 60)) > 0.5

    # Không gian giao hoán có đúng dim chiều trong dim^2 chiều.
    commutator = np.kron(q.T, np.eye(dim)) - np.kron(np.eye(dim), q)
    assert dim**2 - np.linalg.matrix_rank(commutator, tol=1e-9) == dim


def test_B1_5_don_anh_nhung_co_cap_gan_trung():
    pair = sinusoidal(np.arange(5000), 2)  # chỉ một cặp kênh, omega = 1
    gap = np.linalg.norm(pair[1:] - pair[0], axis=1)
    assert gap.min() > 0
    assert int(np.argmin(gap)) + 1 == 710  # vì 710 ~ 113 * 2 * pi
    assert gap.min() < 1e-4
    full = sinusoidal(np.array([0, 710]), 512)
    assert np.linalg.norm(full[1] - full[0]) > 10


def test_B2_1_vi_tri_chua_thay_khong_nhan_gradient(rng):
    max_len, seen, dim = 12, 8, 5
    table = rng.normal(size=(max_len, dim))
    x, w, target = rng.normal(size=(seen, dim)), rng.normal(size=(dim, dim)), rng.normal(size=dim)

    def loss(tab):
        h = x + tab[:seen]
        return np.sum((softmax(h @ w @ h.T) @ h - target) ** 2)

    eps, grad = 1e-6, np.zeros_like(table)
    for idx in np.ndindex(table.shape):
        bump = np.zeros_like(table)
        bump[idx] = eps
        grad[idx] = (loss(table + bump) - loss(table - bump)) / (2 * eps)
    assert np.all(grad[seen:] == 0)
    assert np.abs(grad[:seen]).min() > 0


def test_B2_2_trung_binh_duong_cheo_la_hinh_chieu(rng):
    gram = rng.normal(size=(9, 9))
    best = toeplitz_projection(gram)
    np.testing.assert_allclose(toeplitz_projection(best), best)
    for _ in range(20):
        other = toeplitz_projection(rng.normal(size=(9, 9)))
        assert np.isclose(np.sum((gram - best) * other), 0, atol=1e-10)
    e = sinusoidal(np.arange(9), 8)
    np.testing.assert_allclose(toeplitz_projection(e @ e.T), e @ e.T, atol=1e-12)


def test_buoc_song_dai_nhat_nho_hon_10000_x_2pi():
    longest = 2 * np.pi / geometric_frequencies(512)[-1]
    assert np.isclose(longest / (2 * np.pi), 9646.6, atol=0.1)
