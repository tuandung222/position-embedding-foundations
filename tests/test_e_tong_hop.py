import numpy as np

from pefound.attention import causal_mask, self_attention
from pefound.toy import ToyTransformer


def test_E1_1_chuoi_hang_khien_NoPE_mu_vi_tri(rng):
    dim, length = 8, 10
    net = ToyTransformer.random(rng, dim, depth=4)
    x = np.tile(rng.normal(size=dim), (length, 1))
    out = net(x, causal_mask(length))
    np.testing.assert_allclose(out, np.tile(out[0], (length, 1)), atol=1e-10)
    x[0] = rng.normal(size=dim)  # thay token đầu, giống như thêm BOS
    out = net(x, causal_mask(length))
    assert np.abs(out[2] - out[7]).max() > 1e-3


def test_E1_2_mot_lop_co_BOS_dem_duoc_vi_tri(rng):
    dim, length = 4, 50
    x = rng.normal(size=(length, dim))
    x[:, 0] = 0.0
    x[0, 0] = 1.0  # kênh 0 đánh dấu BOS
    zero, value = np.zeros((dim, dim)), np.zeros((dim, dim))
    value[0, 0] = 1.0
    out = self_attention(x, zero, zero, value, mask=causal_mask(length))
    np.testing.assert_allclose(1 / out[:, 0], np.arange(1, length + 1))


def test_E1_3_do_phan_giai_cua_1_tren_t_trong_fp16():
    t = np.arange(1, 5000)
    code = (1 / t).astype(np.float16)
    first = int(t[:-1][code[:-1] == code[1:]][0])
    assert 1000 < first < 2100
