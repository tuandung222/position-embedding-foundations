import numpy as np
from conftest import random_orthogonal
from scipy.linalg import expm

from pefound.absolute import geometric_frequencies
from pefound.relative import tail_mass
from pefound.rotary import (
    axial_frequencies,
    interleaved_to_half,
    rope,
    rope_half,
    rope_logit,
    rope_nd,
    rotation_matrix,
    xpos_decay,
    xpos_logit,
)
from pefound.scaling import (
    interpolation_error_bound,
    ntk_frequencies,
    pi_frequencies,
    turns,
    yarn_embedding_scale,
    yarn_frequencies,
)


def test_D1_1_ho_bien_doi_tuong_doi_la_luy_thua_cua_ma_tran_truc_giao(rng):
    freqs = geometric_frequencies(8)

    def r(m):
        return rotation_matrix(m * freqs)

    np.testing.assert_allclose(r(5).T @ r(5), np.eye(8), atol=1e-12)
    np.testing.assert_allclose(r(3) @ r(9), r(12), atol=1e-12)
    np.testing.assert_allclose(np.linalg.matrix_power(r(1), 11), r(11), atol=1e-12)

    # Cài đặt nhanh trùng với ma trận, và logit chỉ phụ thuộc m - n.
    x = rng.normal(size=(1, 8))
    np.testing.assert_allclose(rope(x, np.array([5]), freqs)[0], r(5) @ x[0], atol=1e-12)
    q, k = rng.normal(size=(2, 8))
    values = [
        rope(q[None], np.array([m]), freqs)[0] @ rope(k[None], np.array([m - 4]), freqs)[0]
        for m in (4, 50, 999)
    ]
    np.testing.assert_allclose(values, rope_logit(q, k, 4, freqs), atol=1e-10)


def test_D1_2_nghiem_tong_quat_la_luy_thua_cua_ma_tran_kha_nghich(rng):
    dim = 4
    m_mat = np.eye(dim) + 0.2 * rng.normal(size=(dim, dim))
    a0, b0 = rng.normal(size=(2, dim, dim))
    power = np.linalg.matrix_power

    def a_t(m):  # A(m)^T
        return a0.T @ power(m_mat, m)

    def b(n):
        return power(np.linalg.inv(m_mat), n) @ b0

    for shift in (0, 3, 6):
        np.testing.assert_allclose(a_t(5 + shift) @ b(2 + shift), a0.T @ power(m_mat, 3) @ b0)

    def g(delta):
        return a_t(max(delta, 0)) @ b(max(-delta, 0))

    h = {t: g(t) @ np.linalg.inv(g(0)) for t in range(-6, 7)}
    np.testing.assert_allclose(h[5], h[2] @ h[3], atol=1e-9)
    np.testing.assert_allclose(h[1], h[4] @ h[-3], atol=1e-9)


def test_D1_3_bi_chan_hai_chieu_thi_dong_dang_voi_truc_giao(rng):
    s = np.eye(4) + 0.3 * rng.normal(size=(4, 4))
    bounded = s @ random_orthogonal(rng, 4) @ np.linalg.inv(s)
    shear = np.array([[1.0, 1.0], [0.0, 1.0]])
    scaled = 0.99 * rotation_matrix(np.array([0.3]))

    def growth(m, steps=1000):
        inv = np.linalg.inv(m)
        return max(
            np.linalg.norm(np.linalg.matrix_power(m, steps), 2),
            np.linalg.norm(np.linalg.matrix_power(inv, steps), 2),
        )

    assert growth(bounded) < np.linalg.cond(s) + 1e-6
    assert growth(shear) > 900
    assert growth(scaled) > 1e4


def test_D1_4_hai_cach_xep_kenh_khac_nhau_mot_hoan_vi(rng):
    dim, length = 8, 10
    freqs, pos = geometric_frequencies(dim), np.arange(length)
    perm = interleaved_to_half(dim)
    q, k = rng.normal(size=(2, length, dim))
    inter = rope(q, pos, freqs) @ rope(k, pos, freqs).T
    half = rope_half(q[:, perm], pos, freqs) @ rope_half(k[:, perm], pos, freqs).T
    np.testing.assert_allclose(inter, half, atol=1e-12)
    wrong = rope_half(q, pos, freqs) @ rope_half(k, pos, freqs).T
    assert np.abs(inter - wrong).max() > 0.1  # quên hoán vị trọng số


def test_D2_1_khong_suy_giam_theo_phan_phoi(rng):
    dim, samples = 32, 40_000
    freqs = geometric_frequencies(dim)
    q, k = rng.normal(size=(2, samples, dim))
    for delta in (0, 10, 1000):
        s = np.sum(q * rope(k, np.full(samples, -delta), freqs), axis=1)
        assert abs(s.mean()) < 0.1
        assert abs(s.std() / np.sqrt(dim) - 1) < 0.02


def test_D2_2_dat_cuc_dai_tai_khoang_cach_bat_ky(rng):
    dim = 32
    freqs = geometric_frequencies(dim)
    q = rng.normal(size=dim)
    delta = np.arange(0, 5000)
    for target in (0, 17, 3000):
        k = rope(q[None], np.array([target]), freqs)[0]
        s = rope_logit(q, k, delta, freqs)
        assert int(np.argmax(s)) == target
        assert np.isclose(s[target], q @ q)


def test_D2_3_can_abel(rng):
    dim = 64
    freqs = geometric_frequencies(dim)
    for delta in (1, 30, 400):
        partial = np.cumsum(np.exp(1j * delta * freqs))
        for _ in range(50):
            q, k = rng.normal(size=(2, dim))
            h = (q[0::2] + 1j * q[1::2]) * np.conj(k[0::2] + 1j * k[1::2])
            jump = np.abs(np.diff(np.append(h, 0)))
            assert abs(rope_logit(q, k, delta, freqs)) <= jump.max() * np.abs(partial).sum()


def test_D3_1_logit_xpos_la_rope_nhan_he_so_suy_giam(rng):
    dim = 16
    freqs, zeta = geometric_frequencies(dim), xpos_decay(dim)
    q, k = rng.normal(size=(2, dim))
    m, n = 700, 200
    up = np.repeat(zeta ** (m / 512), 2)
    down = np.repeat(zeta ** (-n / 512), 2)
    direct = (up * rope(q[None], np.array([m]), freqs)[0]) @ (
        down * rope(k[None], np.array([n]), freqs)[0]
    )
    assert np.isclose(direct, xpos_logit(q, k, m - n, freqs, zeta))
    assert np.isclose(xpos_logit(q, k, 300, freqs, np.ones(8)), rope_logit(q, k, 300, freqs))


def test_D3_2_logit_ve_0_khong_lam_attention_ve_0(rng):
    dim = 16
    freqs, zeta = geometric_frequencies(dim), xpos_decay(dim)
    q = 0.5 * np.ones(dim)  # logit lớn nhất là 4, nên hiệu ứng lộ ra khi L >> e^4
    delta = np.arange(400_000)
    s = xpos_logit(q, q, delta, freqs, zeta)
    assert abs(s[-1]) < 1e-6
    assert tail_mass(s, 5_000) > 0.95
    assert tail_mass(s, 5_000) > tail_mass(s[:20_000], 5_000) > tail_mass(s[:6_000], 5_000)


def test_D4_1_kenh_quay_du_mot_vong_thi_phu_kin_duong_tron(rng):
    length = 512
    for theta in (1.0, 0.1, 2 * np.pi / length * 1.01):
        seen = np.sort(np.mod(np.arange(length) * theta, 2 * np.pi))
        gaps = np.diff(np.append(seen, seen[0] + 2 * np.pi))
        assert gaps.max() <= theta + 1e-9
    slow = 0.2 * 2 * np.pi / length
    assert np.arange(length).max() * slow < 0.2 * 2 * np.pi


def test_D4_2_can_noi_suy_dung_va_hang_so_trong_paper_PI():
    dim, base = 128, 10_000.0
    theta = geometric_frequencies(dim, base)
    mid = 100.5
    h = np.exp(-1j * mid * theta)  # |h_j| = 1, cùng pha tại điểm giữa

    def a(s):
        return float(np.real(np.sum(h * np.exp(1j * s * theta))))

    error = abs(a(mid) - 0.5 * (a(100) + a(101)))
    paper = dim / (32 * np.log(base))
    ours = interpolation_error_bound(dim, base)
    simple = (dim / (4 * np.log(base)) + 1) / 8
    assert paper < error <= ours <= simple
    assert np.isclose(error, 0.4939, atol=1e-3) and np.isclose(paper, 0.4343, atol=1e-3)


def test_D4_3_ntk_giu_kenh_nhanh_nhat_va_chia_dung_s_kenh_cham_nhat():
    dim, s = 128, 8.0
    ratio = ntk_frequencies(dim, s) / geometric_frequencies(dim)
    assert np.isclose(ratio[0], 1) and np.isclose(ratio[-1], 1 / s)
    k = np.arange(dim // 2)
    np.testing.assert_allclose(ratio, s ** (-2 * k / (dim - 2)))
    np.testing.assert_allclose(pi_frequencies(dim, s) / geometric_frequencies(dim), 1 / s)

    train = 4096
    yarn = yarn_frequencies(dim, s, train) / geometric_frequencies(dim)
    r = turns(geometric_frequencies(dim), train)
    np.testing.assert_allclose(yarn[r > 32], 1)
    np.testing.assert_allclose(yarn[r < 1], 1 / s)
    assert (np.diff(yarn) <= 1e-12).all()


def test_D4_4_them_token_nhieu_can_tang_khoang_cach_logit():
    gap, n = 5.0, 1000

    def p(g, count):
        return np.exp(g) / (np.exp(g) + count)

    for s in (2.0, 8.0, 32.0):
        assert np.isclose(p(gap + np.log(s), n * s), p(gap, n))
        assert p(gap, n * s) < p(gap, n)
    assert np.isclose(yarn_embedding_scale(8.0), 1.2079, atol=1e-4)


def test_D5_1_nhieu_chieu_la_vector_tan_so(rng):
    dim = 12
    vectors = rng.normal(size=(dim // 2, 2))
    q, k = rng.normal(size=(2, 1, dim))
    base = None
    for shift in ([0, 0], [3, -8], [100, 41]):
        pq, pk = np.array([[5, 2]]) + shift, np.array([[1, 7]]) + shift
        value = float((rope_nd(q, pq, vectors) @ rope_nd(k, pk, vectors).T)[0, 0])
        base = value if base is None else base
        assert np.isclose(value, base)


def _grid_logits(q, k, vectors, size):
    grid = np.stack(np.meshgrid(np.arange(size), np.arange(size), indexing="ij"), -1)
    keys = rope_nd(k[None], -grid.reshape(-1, 2), vectors)
    return (keys @ q).reshape(size, size)


def test_D5_2_axial_tach_bien_con_mixed_thi_khong(rng):
    dim, size = 16, 6
    q, k = rng.normal(size=(2, dim))

    def interaction(s):
        return np.abs(s - s[:1] - s[:, :1] + s[0, 0]).max()

    assert interaction(_grid_logits(q, k, axial_frequencies(dim), size)) < 1e-10
    assert interaction(_grid_logits(q, k, rng.normal(size=(dim // 2, 2)), size)) > 0.1


def test_D5_3_sinh_khong_giao_hoan_thi_khong_thuan_tuong_doi(rng):
    raw = rng.normal(size=(2, 4, 4))
    gen = raw - raw.transpose(0, 2, 1)

    def r(p):
        return expm(p[0] * gen[0] + p[1] * gen[1])

    p, n, shift = np.array([0.4, 0.1]), np.array([-0.2, 0.5]), np.array([0.7, -0.6])
    assert np.abs(r(p).T @ r(n) - r(p + shift).T @ r(n + shift)).max() > 0.05
    np.testing.assert_allclose(r(p).T @ r(p), np.eye(4), atol=1e-10)
