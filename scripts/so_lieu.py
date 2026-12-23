"""In mọi con số được trích trong bài giảng. Chạy: ``uv run python scripts/so_lieu.py``."""

import numpy as np

from pefound.absolute import (
    cosine_kernel,
    cosine_kernel_limit,
    cosine_kernel_log,
    geometric_frequencies,
    sinusoidal,
)
from pefound.relative import alibi_slopes, kerple_log_bias, t5_bucket, tail_mass
from pefound.scaling import (
    interpolation_error_bound,
    ntk_frequencies,
    turns,
    yarn_embedding_scale,
    yarn_frequencies,
)


def section(title: str) -> None:
    print(f"\n== {title}")


section("B1 kernel: rời rạc d=512, giới hạn, xấp xỉ log")
for t in (1, 10, 100, 1000):
    values = [float(f(np.array([t]))[0]) for f in (cosine_kernel_limit, cosine_kernel_log)]
    print(t, round(float(cosine_kernel(np.array([t]), 512)[0]), 4), np.round(values, 4))

section("B1 cặp gần trùng 710")
two = sinusoidal(np.array([0, 710]), 2)
full = sinusoidal(np.array([0, 710]), 512)
print("d=2:", np.linalg.norm(two[1] - two[0]), " d=512:", np.linalg.norm(full[1] - full[0]))
print("bước sóng dài nhất d=512 / 2pi:", 1 / geometric_frequencies(512)[-1])

section("C2 bucket T5")
d = np.arange(0, 300)
for name, bi in (("hai chiều", True), ("một chiều", False)):
    b = t5_bucket(-d, bidirectional=bi)
    print(name, [int(d[b == i][0]) for i in range(b.max() + 1)])

section("C3 ALiBi: slope, nửa chu kỳ, khoảng cách trung bình")
for s in alibi_slopes(8):
    print(f"{s:.5f}  half-life={np.log(2) / s:7.1f}  mean={1 / np.expm1(s):7.2f}")
print("m=1/256, delta=4096 -> phạt", 4096 / 256)

section("C3 khối lượng ở khoảng cách >= 200 khi L tăng")
for n in (10**3, 10**4, 10**5, 10**6):
    t = np.arange(n)
    row = [tail_mass(kerple_log_bias(t, r, 1.0), 200) for r in (0.5, 1.0, 2.0)]
    row += [tail_mass(np.where(t < 91, 0.0, -5.0), 200), tail_mass(-t / 64, 200)]
    print(n, np.round(row, 4))

section("D2 số kênh chưa quay hết một vòng, d=128")
for base, length in ((1e4, 2048), (1e4, 4096), (5e5, 8192), (1e6, 32768)):
    r = turns(geometric_frequencies(128, base), length)
    print(
        int(base),
        length,
        "chưa hết vòng:",
        int((r < 1).sum()),
        "/ 64, trên 32 vòng:",
        (r > 32).sum(),
    )

section("D4 cận nội suy, d=128")
theta = geometric_frequencies(128)
print("sai số đạt được", np.sum(1 - np.cos(theta / 2)))
print("paper", 128 / (32 * np.log(1e4)), "đúng", interpolation_error_bound(128))
print("dạng gọn", (128 / (4 * np.log(1e4)) + 1) / 8)
print("tổng theta^2", np.sum(theta**2), "so với d/(4 ln c)", 128 / (4 * np.log(1e4)))

section("D4 tỉ lệ tần số mới / cũ, d=128, s=8, L=4096")
k = [0, 16, 32, 48, 63]
print("vòng", np.round(turns(theta, 4096)[k], 2))
print("NTK ", np.round((ntk_frequencies(128, 8) / theta)[k], 3))
print("YaRN", np.round((yarn_frequencies(128, 8, 4096) / theta)[k], 3))
print("base mới", 1e4 * 8 ** (128 / 126))
for s in (2, 4, 8, 16, 32):
    c = yarn_embedding_scale(s)
    print(
        s,
        "sqrt(1/t)=",
        round(c, 4),
        "1/t=",
        round(c * c, 4),
        "g ngầm định=",
        np.log(s) / (c * c - 1),
    )

section("E1 fp16")
t = np.arange(1, 5000)
code = (1 / t).astype(np.float16)
print("t đầu tiên mà 1/t và 1/(t+1) trùng nhau:", t[:-1][code[:-1] == code[1:]][0])
