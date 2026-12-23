"""Các con số và khẳng định được dùng trong phần dành cho Data Scientist."""

import numpy as np
import pytest

from pefound.absolute import geometric_frequencies
from pefound.attention import causal_mask, softmax
from pefound.practice import rope_report, target_weight, wilson_interval
from pefound.relative import alibi_slopes
from pefound.rotary import rope

QWEN = {
    "hidden_size": 3584,
    "num_attention_heads": 28,
    "max_position_embeddings": 32768,
    "rope_theta": 1_000_000.0,
}


def test_doc_config_qwen():
    assert rope_report(QWEN, 16_000)["channels_at_risk"] == 0
    report = rope_report(QWEN, 131_072)
    assert (report["scale_needed"], report["channels"], report["channels_at_risk"]) == (4, 64, 24)


def test_hai_kieu_config_cho_cung_ket_qua():
    old = QWEN | {
        "max_position_embeddings": 131_072,
        "rope_scaling": {"type": "yarn", "original_max_position_embeddings": 32768},
    }
    new = {k: v for k, v in old.items() if k not in ("rope_theta", "rope_scaling")} | {
        "rope_parameters": {
            "rope_type": "yarn",
            "rope_theta": 1_000_000.0,
            "original_max_position_embeddings": 32768,
        }
    }
    assert rope_report(old, 131_072) == rope_report(new, 131_072)
    assert rope_report(old, 131_072)["scale_needed"] == 4


@pytest.mark.parametrize(
    ("noise", "weight"), [(500, 0.978), (4_000, 0.846), (32_000, 0.408), (128_000, 0.147)]
)
def test_bang_pha_loang(noise, weight):
    assert target_weight(10, noise) == pytest.approx(weight, abs=5e-4)


def test_bu_pha_loang_bang_ln_ti_le():
    assert target_weight(10 + np.log(8), 32_000) == pytest.approx(target_weight(10, 4_000))


def test_khoang_wilson():
    for n, low, high in ((20, 0.58, 0.92), (50, 0.67, 0.89), (200, 0.74, 0.85)):
        assert wilson_interval(int(0.8 * n), n) == pytest.approx((low, high), abs=5e-3)


def test_alibi_giam_chin_trieu_lan():
    assert 8.5e6 < np.exp(4096 * alibi_slopes(8).min()) < 9.5e6


def test_dem_ben_trai_co_mask():
    """Có 7 cột đệm ở trước và mask che đúng: RoPE giữ nguyên attention, bảng học được thì không."""
    rng = np.random.default_rng(0)
    q, k = rng.normal(size=(2, 5, 16))
    pad_q, pad_k = (np.vstack([rng.normal(size=(7, 16)), x]) for x in (q, k))
    table, freqs = rng.normal(size=(64, 16)), geometric_frequencies(16)

    def attention(q, k, encode, pad):
        pos = np.arange(len(q))
        mask = causal_mask(len(q)) & (pos >= pad)
        logits = encode(q, pos) @ encode(k, pos).T / 4
        return softmax(np.where(mask, logits, -np.inf)[pad:])[:, pad:]

    def gap(encode):
        return np.abs(attention(q, k, encode, 0) - attention(pad_q, pad_k, encode, 7)).max()

    assert gap(lambda x, pos: rope(x, pos, freqs)) < 1e-12
    assert gap(lambda x, pos: x + table[pos]) > 0.05


def test_timestamp_va_don_vi_thoi_gian():
    assert np.spacing(np.float32(1.76e9)) == 128
    slowest = 2 * np.pi / geometric_frequencies(128)[-1]
    assert 15 < slowest / 3600 < 15.2
