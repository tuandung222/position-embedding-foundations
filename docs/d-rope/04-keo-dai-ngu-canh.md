# D4. Kéo dài ngữ cảnh: PI, NTK-aware, YaRN

!!! abstract "Mục tiêu bài học"
    - Quy mọi phương pháp về một câu hỏi: mỗi kênh gặp những pha nào chưa từng thấy lúc huấn luyện?
    - Suy ra được công thức base của NTK-aware từ hai điều kiện biên, thay vì nhớ số mũ $d/(d-2)$.
    - Chứng minh được cận sai số nội suy của Position Interpolation với hằng số đúng.
    - Tách bạch phần nào của YaRN có lý do toán học, phần nào là hằng số đo bằng thực nghiệm.

??? info "Ý chính cho người làm ứng dụng"
    - Khi vượt độ dài gốc, chỉ các kênh quay chậm gặp góc quay lạ. YaRN sửa chủ yếu các kênh đó, còn PI nén tất cả.
    - Chỉ bật kéo dài khi cần, rồi đo lại cả văn bản dài lẫn văn bản ngắn.
    - Hàm `rope_report` ở trang [Đọc config và chọn mô hình](../ung-dung/02-doc-config.md) đếm số kênh bị ảnh hưởng từ config.

!!! predict "Dự đoán trước khi đọc"
    Mô hình huấn luyện với $L=4096$, nay chạy ở $8L$ mà không huấn luyện lại.

    1. Kênh nhanh nhất ($\theta_0 = 1$) có gặp pha nào lạ không? Kênh chậm nhất thì sao?
    2. Nếu chia mọi vị trí cho 8, không kênh nào gặp pha lạ nữa. Vậy mất gì?

## 1. Pha đã thấy và pha chưa thấy

Logit chỉ phụ thuộc $\Delta$ qua các pha $\Delta\theta_k\bmod2\pi$. Lúc huấn luyện, $0\le\Delta<L$. Nhớ lại số vòng $r_k = L\theta_k/2\pi$.

!!! theorem "Mệnh đề D4.1 (phủ đường tròn)"
    Xét một kênh có tần số $\theta\in(0,2\pi)$ và tập pha đã thấy $\{\Delta\theta\bmod2\pi:0\le\Delta<L\}$.

    1. Nếu $r\ge1$, mọi điểm trên đường tròn cách một pha đã thấy không quá $\theta/2$.
    2. Nếu $r<1$, tập pha đã thấy nằm trong cung $[0,2\pi r)$, và các $\Delta\ge L$ đi vào phần cung còn lại.

??? proof "Chứng minh"
    Các pha $0,\theta,2\theta,\dots,(L-1)\theta$ cách đều $\theta$. Nếu $L\theta\ge2\pi$ thì chúng đi hết một vòng, và khoảng hở giữa hai pha liên tiếp, kể cả khoảng khép vòng, không quá $\theta$. Nếu $L\theta<2\pi$ thì pha lớn nhất là $(L-1)\theta<2\pi r$, và $\Delta = L$ cho pha $L\theta = 2\pi r$ nằm ngoài cung. $\blacksquare$

Đây là cơ sở để coi số vòng $r_k$, chứ không phải chỉ số $k$, là biến tự nhiên. Kênh có $r_k\ge1$ đã đi hết đường tròn nên kéo dài ngữ cảnh không tạo pha lạ. Kênh có $r_k<1$ bước vào vùng chưa từng được huấn luyện.

**Giới hạn của lập luận.** Mệnh đề nói về **từng kênh riêng lẻ**. Mô hình thấy bộ pha của mọi kênh cùng lúc, tức một điểm trên hình xuyến $d/2$ chiều. Tổ hợp pha ở $\Delta=20000$ có thể mới dù từng tọa độ đều quen. Vì vậy các phương pháp dưới đây cần kiểm chứng bằng thực nghiệm, không thể chỉ dựa vào lập luận này.

## 2. Position Interpolation

Chen et al. (2023) thay $m$ bằng $m/s$ với $s = L'/L$, tương đương chia mọi tần số cho $s$. Mọi pha nằm lại trong miền đã thấy. Hai cái giá:

1. $\Delta/s$ thường không nguyên, mà mô hình chỉ được huấn luyện ở $\Delta$ nguyên.
2. Hai token kề nhau nay chỉ cách nhau $\theta_0/s$ radian ở kênh nhanh nhất. Hành vi đã học cho $\Delta=1$ nay xảy ra ở $\Delta=s$.

Cái giá thứ nhất kiểm soát được. Đặt $a(x) = \mathrm{Re}\sum_jh_je^{ix\theta_j}$ là logit theo khoảng cách thực $x$, với $\theta_j = b^{-2j/d}$.

!!! theorem "Mệnh đề D4.2 (sai số nội suy)"
    Giữa hai số nguyên kề nhau, $a(x)$ lệch khỏi đoạn thẳng nối hai giá trị ở hai đầu không quá

    $$
    \frac{\max_j|h_j|}{8}\sum_{j=0}^{d/2-1}\theta_j^2\;\le\;\frac{\max_j|h_j|}{8}\Big(\frac{d}{4\ln b}+1\Big).
    $$

??? tip "Gợi ý"
    Sai số nội suy tuyến tính trên đoạn dài 1 không quá $\frac18\max|a''|$. Tổng $\sum\theta_j^2$ là cấp số nhân. Dùng $e^y\ge1+y$.

??? proof "Chứng minh"
    Sai số nội suy tuyến tính tại $x$ trong đoạn $[n,n+1]$ là $\frac12|a''(\xi)|(x-n)(n+1-x)\le\frac18\max|a''|$. Và $|a''(x)|\le\sum_j|h_j|\theta_j^2\le\max_j|h_j|\sum_j\theta_j^2$.

    Đặt $y = 4\ln b/d$. Khi đó $\sum_{j<d/2}\theta_j^2 = \sum_{j<d/2}e^{-yj}\le\dfrac1{1-e^{-y}}$. Từ $e^y\ge1+y$ có $1-e^{-y}\ge\dfrac{y}{1+y}$, nên tổng không quá $1+\dfrac1y = 1+\dfrac{d}{4\ln b}$. $\blacksquare$

Với $d=128$, $b=10^4$, cận là $0.50\max|h_j|$, trong khi logit có thể lớn tới $64\max|h_j|$: sai số nội suy dưới 1% biên độ tối đa. Kết luận của paper, rằng nội suy an toàn hơn ngoại suy rất nhiều, vẫn đứng vững. Riêng hằng số trong Định lý 2.1 của paper là $\frac{d}{32\ln b}\approx0.434$, và có thể dựng $h_j$ để sai số đạt $0.494$. Bài [E3](../e-tong-hop/03-doc-paper.md) phân tích bước chứng minh bị ngược dấu.

Cái giá thứ hai không có cận nào cứu được, và là lý do PI cần tinh chỉnh lại.

## 3. NTK-aware

Từ mục 1: kênh nhanh không cần sửa, kênh chậm cần chia cho $s$. PI chia tất cả, nên hy sinh vô ích độ phân giải của kênh nhanh. Cách đơn giản nhất để nội suy giữa hai thái cực là đổi base.

!!! theorem "Mệnh đề D4.3 (base của NTK-aware)"
    Có đúng một base $b'$ sao cho tần số nhanh nhất giữ nguyên và tần số chậm nhất bị chia đúng cho $s$:

    $$
    b' = b\,s^{d/(d-2)} .
    $$

    Khi đó kênh $k$ bị nhân với $s^{-2k/(d-2)}$.

??? proof "Chứng minh"
    $\theta_0 = b'^0 = 1$ với mọi base. Kênh cuối $k = d/2-1$ có $\theta = b'^{-(d-2)/d}$. Yêu cầu $b'^{-(d-2)/d} = b^{-(d-2)/d}/s$, suy ra $b' = b\,s^{d/(d-2)}$. Thay lại: $b'^{-2k/d} = b^{-2k/d}s^{-\frac{d}{d-2}\cdot\frac{2k}{d}} = \theta_ks^{-2k/(d-2)}$. $\blacksquare$

Số mũ kỳ lạ $d/(d-2)$ chỉ là hệ quả của việc kênh cuối có chỉ số $d/2-1$ chứ không phải $d/2$, cùng một chi tiết với bước sóng $9647\cdot2\pi$ ở bài B1.

Nhược điểm: phép nội suy theo **chỉ số** $k$, không theo số vòng $r_k$. Các kênh ở giữa bị chia ít hơn $s$ dù chưa quay hết một vòng, nên vẫn gặp pha lạ.

## 4. YaRN

Peng et al. (2023) nội suy theo đúng biến ở mục 1. Với hai ngưỡng $\alpha<\beta$:

$$
\theta_k' = (1-\gamma_k)\frac{\theta_k}{s}+\gamma_k\theta_k,\qquad
\gamma_k = \mathrm{clip}\Big(\frac{r_k-\alpha}{\beta-\alpha},0,1\Big).
$$

Paper khuyến nghị $\alpha=1$, $\beta=32$ cho LLaMA. Giá trị $\alpha=1$ khớp với Mệnh đề D4.1: dưới một vòng thì phải nội suy hoàn toàn. Giá trị $\beta=32$ là lựa chọn thực nghiệm.

![Tần số mới chia tần số cũ theo chỉ số kênh cho ba phương pháp, d = 128, s = 8, L = 4096](../assets/d4-keo-dai.svg)

| Kênh $k$ | số vòng $r_k$ | PI | NTK-aware | YaRN |
|---:|---:|---:|---:|---:|
| 0 | 652 | 0.125 | 1.000 | 1.000 |
| 16 | 65.2 | 0.125 | 0.590 | 1.000 |
| 32 | 6.5 | 0.125 | 0.348 | 0.281 |
| 48 | 0.65 | 0.125 | 0.205 | 0.125 |
| 63 | 0.08 | 0.125 | 0.125 | 0.125 |

Hàng $k=48$ cho thấy khác biệt với NTK-aware: kênh này mới quay 0.65 vòng, cần chia 8, nhưng NTK-aware chỉ chia khoảng 4.9.

### Nhiệt độ của attention

YaRN còn nhân $q$ và $k$ với $\sqrt{1/t} = 0.1\ln s+1$, tức nhân logit với $(0.1\ln s+1)^2$. Paper thu được công thức này bằng cách khớp số liệu trên các mô hình LLaMA. Mô hình đơn giản sau cho biết vì sao cần tăng logit, và vì sao có $\ln s$.

!!! theorem "Mệnh đề D4.4 (thêm token nhiễu)"
    Một token đích có logit cao hơn $N$ token nhiễu một khoảng $g$, các token nhiễu có logit bằng nhau. Attention vào đích là $p = \dfrac{e^g}{e^g+N}$. Khi $N$ tăng thành $sN$, muốn giữ nguyên $p$ phải tăng $g$ thêm đúng $\ln s$.

??? proof "Chứng minh"
    $p = 1/(1+Ne^{-g})$ chỉ phụ thuộc $Ne^{-g}$, và $sN\,e^{-(g+\ln s)} = Ne^{-g}$. $\blacksquare$

Nếu tăng bằng cách nhân mọi logit với $c$ thì $cg = g+\ln s$, tức $c = 1+\ln s/g$. So với $c = (1+0.1\ln s)^2$ của YaRN, khoảng cách logit ngầm định là $g\approx4.8$ khi $s=2$ và $g\approx4.3$ khi $s=32$, khá ổn định. Cách đọc này là của repo, không có trong paper: nó cho thấy hằng số 0.1 hợp lý với các đầu attention có khoảng cách logit cỡ 4 đến 5 nat, chứ không chứng minh được giá trị 0.1.

### Phiên bản động

Dynamic NTK dùng $s = \max(1,\ell/L)$ với $\ell$ là độ dài hiện tại, để không làm hỏng các chuỗi ngắn. Khi $s$ đổi, mọi góc quay đổi theo, nên key đã quay trong KV cache trở nên sai. Phải lưu key **trước khi quay**, rồi quay lại mỗi khi $s$ thay đổi.

## 5. Tổng kết theo số vòng

| | $r_k\ge\beta$ | $\alpha\le r_k<\beta$ | $r_k<\alpha$ |
|---|---|---|---|
| Không làm gì | tốt | tốt | gặp pha lạ |
| PI | mất độ phân giải gần | mất độ phân giải gần | tốt |
| NTK-aware | mất một phần độ phân giải | một phần | còn pha lạ, trừ kênh cuối |
| YaRN | tốt | chuyển tiếp | tốt |

## 6. Kiểm chứng bằng code

```python
import numpy as np
from pefound.absolute import geometric_frequencies
from pefound.scaling import ntk_frequencies, turns, yarn_frequencies

base = geometric_frequencies(128)
for name, new in (("NTK", ntk_frequencies(128, 8)), ("YaRN", yarn_frequencies(128, 8, 4096))):
    slow = turns(base, 4096) < 1
    print(
        name, "pha lớn nhất, tính bằng số lần pha đã thấy:", (8 * new / base)[slow].max().round(2)
    )
```

`test_D4_2_*` dựng đúng phản ví dụ vượt hằng số của paper PI.

## 7. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Ngoại suy hỏng vì vị trí lớn."** Hỏng vì các kênh chậm gặp pha lạ. Kênh nhanh không bị ảnh hưởng.
    - **"NTK-aware được chứng minh bằng lý thuyết NTK."** Tên gọi đến từ trực giác về việc mạng khó học tần số cao. Công thức base đến từ hai điều kiện biên ở Mệnh đề D4.3.
    - **"YaRN có cơ sở lý thuyết đầy đủ."** $\alpha=1$ có lý do rõ. $\beta=32$ và hệ số 0.1 là thực nghiệm.

## 8. Bài tập

1. **(Cơ bản)** Với $d=64$, $b=10^4$, $s=4$, tính base mới của NTK-aware và hệ số của kênh $k=16$.
2. **(Trung bình)** Với NTK-aware, tìm điều kiện trên $k$ để một kênh có $r_k<1$ không gặp pha lạ ở độ dài $sL$. Có kênh nào ngoài kênh cuối thỏa không?
3. **(Trung bình)** Cho attention có token đích $g=5$ và $N=4000$ token nhiễu. Tính $p$. Tăng ngữ cảnh 8 lần, $p$ còn bao nhiêu nếu không chỉnh nhiệt độ, và nếu dùng nhiệt độ của YaRN?
4. **(Khó)** Dựng $h_j$ để sai số ở Mệnh đề D4.2 xấp xỉ đạt cận. So sánh với test `test_D4_2_*`.
5. **(Khó)** Mệnh đề D4.1 xét từng kênh. Với hai kênh $\theta_0=1$ và $\theta_1=0.5$, tập cặp pha đã thấy có phủ hình xuyến khi $L\to\infty$ không? Với hai kênh có $\theta_0/\theta_1$ vô tỉ thì sao?

Kata đi kèm: `kata_9_extend_frequencies`. Lời giải: [Phần D](../loi-giai/d.md).
