import numpy as np

from pefound.attention import causal_mask, distance_matrix, softmax
from pefound.relative import (
    alibi_slopes,
    is_conditionally_pd,
    kerple_log_bias,
    kerple_power_bias,
    rel_shift,
    shaw_index,
    t5_bucket,
    tail_mass,
)


def _shaw_layer(x, w_q, w_k, w_v, table_k, table_v, clip):
    length, dim = x.shape
    idx = shaw_index(length, clip)
    q, k, v = x @ w_q, x @ w_k, x @ w_v
    logits = (q @ k.T + np.einsum("md,mnd->mn", q, table_k[idx])) / np.sqrt(dim)
    a = softmax(np.where(causal_mask(length), logits, -np.inf))
    return a @ v + np.einsum("mn,mnd->md", a, table_v[idx])


def test_C1_1_logit_tuong_doi_khong_phu_thuoc_diem_bat_dau(rng):
    from pefound.absolute import geometric_frequencies, sinusoidal
    from pefound.rotary import rope
    from pefound.toy import ToyTransformer

    dim, length = 8, 6
    x = rng.normal(size=(length, dim))
    net = ToyTransformer.random(rng, dim, depth=3)
    freqs = geometric_frequencies(dim)

    def rope_net(start):
        pos = start + np.arange(length)
        return net(x, logit_fn=lambda q, k: rope(q, pos, freqs) @ rope(k, pos, freqs).T)

    np.testing.assert_allclose(rope_net(0), rope_net(1000), atol=1e-9)
    absolute = [net(x + sinusoidal(s + np.arange(length), dim)) for s in (0, 1000)]
    assert np.abs(absolute[0] - absolute[1]).max() > 0.1


def test_C1_2_ngoai_nguong_clip_mot_lop_khong_phan_biet_thu_tu(rng):
    dim, length, clip = 6, 12, 4
    w = [rng.normal(size=(dim, dim)) for _ in range(3)]
    table_k, table_v = rng.normal(size=(2, 2 * clip + 1, dim))
    x = rng.normal(size=(length, dim))
    far = length - clip  # các key có khoảng cách >= clip tới query cuối
    perm = np.concatenate([rng.permutation(far), np.arange(far, length)])
    a = _shaw_layer(x, *w, table_k, table_v, clip)[-1]
    b = _shaw_layer(x[perm], *w, table_k, table_v, clip)[-1]
    np.testing.assert_allclose(a, b, atol=1e-12)
    near = np.arange(length)
    near[[-2, -3]] = near[[-3, -2]]
    c = _shaw_layer(x[near], *w, table_k, table_v, clip)[-1]
    assert np.abs(a - c).max() > 1e-3


def test_C1_3_rel_shift_dung_voi_cong_thuc_chi_so(rng):
    length = 6
    scores = rng.normal(size=(length, 2 * length - 1))
    out = rel_shift(scores)
    for m in range(length):
        for n in range(length):
            assert out[m, n] == scores[m, n - m + length - 1]


def test_C2_1_bias_la_prior_nhan_vao_attention(rng):
    content, bias = rng.normal(size=(2, 9))
    prior = softmax(bias)
    posterior = prior * np.exp(content)
    np.testing.assert_allclose(softmax(content + bias), posterior / posterior.sum())


def test_C2_2_bucket_T5_co_do_rong_cap_so_nhan():
    d = np.arange(0, 400)
    bi = t5_bucket(-d)
    starts = [int(d[bi == b][0]) for b in range(16)]
    assert starts == [0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 23, 32, 46, 64, 91]
    assert t5_bucket(np.array([5]))[0] == 5 + 16
    uni = t5_bucket(-d, bidirectional=False)
    assert uni.max() == 31 and int(d[uni == 31][0]) == 113
    assert (t5_bucket(d, bidirectional=False) == 0).all()


def test_C3_1_tieu_chuan_kha_tong():
    far = 200
    lengths = (10**3, 10**4, 10**5, 10**6)

    def curve(fn):
        return [tail_mass(fn(np.arange(n)), far) for n in lengths]

    heavy = curve(lambda t: kerple_log_bias(t, 0.5, 1.0))  # tổng phân kỳ
    light = curve(lambda t: kerple_log_bias(t, 2.0, 1.0))  # tổng hội tụ
    t5_like = curve(lambda t: np.where(t < 91, 0.0, -5.0))  # bị chặn dưới
    assert heavy[-1] > 0.98 and heavy == sorted(heavy)
    assert t5_like[-1] > 0.98
    assert light[-1] < 0.01


def test_C3_2_alibi_la_cua_so_mem(rng):
    slope, amp, length = 1 / 16, 1.5, 2000
    t = np.arange(length)
    for far in (50, 100, 200):
        bound = np.exp(2 * amp - slope * far)
        for _ in range(20):
            content = rng.uniform(-amp, amp, size=length)
            assert tail_mass(content - slope * t, far) <= bound
        worst = np.where(t >= far, amp, -amp) - slope * t
        assert tail_mass(worst, far) <= bound
    np.testing.assert_allclose(alibi_slopes(8), 2.0 ** -np.arange(1, 9))
    assert np.isclose(alibi_slopes(16)[0], 2**-0.5)


def test_C3_3_khoang_cach_am_la_CPD(rng):
    x = np.sort(rng.uniform(0, 50, size=20))
    d = np.abs(x[:, None] - x[None])
    for p in (0.5, 1.0, 1.7, 2.0):
        assert is_conditionally_pd(kerple_power_bias(d, 1.0, p))
    assert is_conditionally_pd(kerple_log_bias(d, 1.0, 2.0))
    assert not is_conditionally_pd(kerple_power_bias(d, 1.0, 3.0))

    # Biểu diễn bằng hàm bậc thang: |x - y| = || 1[t < x] - 1[t < y] ||^2.
    grid = np.arange(0, 50, 1e-3)
    phi = (grid[None] < x[:3, None]).astype(float)
    norm = ((phi[0] - phi[2]) ** 2).sum() * 1e-3
    assert np.isclose(norm, abs(x[0] - x[2]), atol=2e-3)


def test_C3_4_bo_de_dich_can_tinh_chat():
    d = np.abs(distance_matrix(3)).astype(float)
    v = np.array([1.0, -2.0, 1.0])
    k = -(d**2)
    assert is_conditionally_pd(k)
    assert abs(np.linalg.det(k)) > 1  # khả nghịch mà vẫn không chặt
    assert v.sum() == 0 and v @ k @ v == 0
    for c in (1.0, 1e2, 1e4, 1e6):
        assert np.linalg.eigvalsh(c + k).min() < 0
        a = 3 / (9 * c - (d**2).sum()) if 9 * c > (d**2).sum() else 0.1
        u = v + a
        assert u @ (c + k) @ u < 0
    assert np.linalg.eigvalsh(2 - d).min() > 0  # p = 1 là CPD chặt nên dịch được


def test_P2_1_mu_cua_khoang_cach_la_PD(rng):
    phi = rng.normal(size=(12, 3))
    psi = ((phi[:, None] - phi[None]) ** 2).sum(-1)
    for s in (0.1, 1.0, 10.0):
        assert np.linalg.eigvalsh(np.exp(-s * psi)).min() > -1e-10
        assert is_conditionally_pd(np.exp(-s * psi) - 1)


def test_P2_2_luy_thua_va_logarit_la_CPD(rng):
    from scipy.integrate import quad

    phi = rng.normal(size=(12, 3))
    psi = ((phi[:, None] - phi[None]) ** 2).sum(-1)
    for a in (0.25, 0.5, 0.9, 1.0):
        assert is_conditionally_pd(-(psi**a))
    assert is_conditionally_pd(-np.log1p(3 * psi))
    for u in (0.3, 4.0):
        value = quad(lambda s, u=u: -np.expm1(-s * u) * np.exp(-s) / s, 0, np.inf)[0]
        assert np.isclose(value, np.log1p(u))
