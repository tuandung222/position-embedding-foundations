# B1. Sinusoidal

!!! abstract "Mục tiêu bài học"
    - Viết lại được công thức sinusoidal từ Định lý A2.2 cộng với một lựa chọn tần số.
    - Chứng minh được: tần số cấp số nhân cho độ tương tự giảm tuyến tính theo **logarit** của khoảng cách, và đó là cách phân bố duy nhất không ưu tiên thang độ dài nào.
    - Chỉ ra chính xác khi nào attention trên sinusoidal là thuần tương đối, và vì sao một ma trận $W_q W_k^\top$ bất kỳ hầu như không thỏa điều kiện đó.

??? info "Ý chính cho người làm ứng dụng"
    - Mỗi vị trí được mô tả bằng nhiều sóng nhanh chậm khác nhau. Sóng nhanh phân biệt chỗ gần, sóng chậm phân biệt chỗ xa.
    - Công thức nhận được vị trí là số thực, nên dùng được với thời điểm của sự kiện nếu chọn đúng đơn vị.
    - Tính được vector cho vị trí 10 000 chưa có nghĩa là mô hình đã học cách dùng nó.

!!! predict "Dự đoán trước khi đọc"
    1. Với $d=512$ và base 10000, $\langle e(p), e(p+10)\rangle$ còn khoảng bao nhiêu phần trăm so với $\langle e(p),e(p)\rangle$? Còn $\langle e(p), e(p+100)\rangle$?
    2. Kênh nhanh nhất có $\omega = 1$, chu kỳ $2\pi \approx 6.28$ token. Vậy riêng cặp kênh này có gán trùng vector cho hai vị trí khác nhau không?

## 1. Công thức

Vaswani et al. (2017) dùng $d$ kênh, chia thành $d/2$ cặp. Với $k = 0,\dots,d/2-1$:

$$
e(p)_{2k} = \sin(\omega_k p),\qquad e(p)_{2k+1} = \cos(\omega_k p),\qquad \omega_k = b^{-2k/d},\quad b = 10000.
$$

So với Định lý A2.2, đây là nghiệm có mọi biên độ bằng nhau và tần số xếp theo cấp số nhân. Suy ra ngay hai điều: $\lVert e(p)\rVert^2 = d/2$ với mọi $p$, và

$$
\langle e(p), e(p-\Delta)\rangle = \sum_{k=0}^{d/2-1}\cos(\omega_k\Delta).
$$

Chi tiết đáng để ý: paper mô tả bước sóng chạy từ $2\pi$ đến $10000\cdot 2\pi$. Với công thức trên, kênh cuối có $k = d/2-1$ nên bước sóng dài nhất là $2\pi\, b^{1-2/d}$. Khi $d = 512$, con số này là $9647\cdot 2\pi$. Đầu mút $10000 \cdot 2\pi$ chỉ đạt tới khi $d\to\infty$.

## 2. Dịch vị trí là một phép quay

!!! theorem "Mệnh đề B1.1"
    Với mỗi $t$ tồn tại ma trận trực giao $M(t)$ **không phụ thuộc $p$** sao cho $e(p+t) = M(t)\,e(p)$.

??? proof "Chứng minh"
    Từ công thức cộng góc, trên cặp kênh $k$:

    $$
    \begin{pmatrix}\sin\omega_k(p+t)\\ \cos\omega_k(p+t)\end{pmatrix}
    = \begin{pmatrix}\cos\omega_kt & \sin\omega_kt\\ -\sin\omega_kt & \cos\omega_kt\end{pmatrix}
    \begin{pmatrix}\sin\omega_kp\\ \cos\omega_kp\end{pmatrix}.
    $$

    $M(t)$ là ma trận chéo khối ghép từ các khối này. Mỗi khối là một phép quay nên $M(t)$ trực giao. $\blacksquare$

Đây là lý do paper gốc đưa ra: mô hình có thể dễ học cách chú ý theo vị trí tương đối, vì $e(p+t)$ là hàm tuyến tính của $e(p)$. Paper trình bày nó như một **giả thuyết**. Mục 5 kiểm tra xem giả thuyết đó đi được bao xa.

## 3. Hình dạng của kernel

Chuẩn hóa $K(\Delta) = \frac{2}{d}\sum_k\cos(\omega_k\Delta)$.

!!! theorem "Định lý B1.2 (kernel giảm theo logarit)"
    Khi $d\to\infty$,

    $$
    K(\Delta) \;\to\; \frac{\mathrm{Ci}(\Delta) - \mathrm{Ci}(\Delta/b)}{\ln b},\qquad \mathrm{Ci}(x) = -\int_x^\infty\frac{\cos t}{t}\,dt .
    $$

    Trong vùng $1\ll\Delta\ll b$, với $\gamma\approx0.577$ là hằng số Euler:

    $$
    K(\Delta)\;\approx\; 1-\frac{\ln\Delta+\gamma}{\ln b}.
    $$

??? tip "Gợi ý"
    Nhìn tổng như tổng Riemann theo $u = 2k/d\in[0,1)$, rồi đổi biến $\omega = b^{-u}$.

??? proof "Chứng minh"
    $K(\Delta)$ là tổng Riemann của $\int_0^1\cos(\Delta b^{-u})\,du$. Đổi biến $\omega = b^{-u}$, $du = -\frac{d\omega}{\omega\ln b}$:

    $$
    \int_0^1\cos(\Delta b^{-u})\,du = \frac1{\ln b}\int_{1/b}^1\frac{\cos(\Delta\omega)}{\omega}\,d\omega = \frac{1}{\ln b}\int_{\Delta/b}^{\Delta}\frac{\cos t}{t}\,dt = \frac{\mathrm{Ci}(\Delta)-\mathrm{Ci}(\Delta/b)}{\ln b}.
    $$

    Khi $x\to0$, $\mathrm{Ci}(x) = \gamma+\ln x+O(x^2)$. Khi $x\to\infty$, $\mathrm{Ci}(x) = O(1/x)$. Thay $\mathrm{Ci}(\Delta)\approx0$ và $\mathrm{Ci}(\Delta/b)\approx\gamma+\ln\Delta-\ln b$. $\blacksquare$

![Độ tương tự của sinusoidal giảm tuyến tính theo log khoảng cách, còn tần số cách đều thì rơi về 0 ngay sau vài token](../assets/b1-kernel.svg)

| $\Delta$ | $K(\Delta)$ với $d=512$ | giới hạn $d\to\infty$ | xấp xỉ log |
|---:|---:|---:|---:|
| 1 | 0.973 | 0.974 | (ngoài vùng) |
| 10 | 0.679 | 0.682 | 0.687 |
| 100 | 0.437 | 0.437 | 0.437 |
| 1000 | 0.176 | 0.188 | 0.187 |

Cách nhớ: với $b = 10^4$, **mỗi lần khoảng cách tăng 10 lần thì độ tương tự giảm 0.25**, vì $\ln 10/\ln10^4 = 1/4$. Từ 1 lên 10 token mất chừng đó, từ 100 lên 1000 token cũng mất chừng đó.

Kernel này vẫn tuân theo Hệ quả A2.3: nó không giảm về 0 mãi. Vùng logarit chỉ kéo dài đến cỡ $\Delta\sim b$, sau đó $K$ dao động và về lâu dài quay lại gần 1.

## 4. Vai trò của cấp số nhân

Vì sao không lấy tần số cách đều? Đường màu cam trong hình cho thấy hậu quả: chỉ sau vài token, độ tương tự rơi về quanh 0, và mọi khoảng cách lớn hơn trông như nhau. Cấp số nhân có một đặc trưng riêng.

!!! theorem "Mệnh đề B1.3 (mật độ duy nhất không có thang ưu tiên)"
    Gọi $g(\omega)$ là mật độ tần số trên $(0,\infty)$, liên tục. Nếu $g$ bất biến khi đổi đơn vị đo vị trí, tức $c\,g(c\omega) = g(\omega)$ với mọi $c>0$, thì $g(\omega) = g(1)/\omega$. Đó chính là mật độ đều theo $\ln\omega$, tức là cấp số nhân.

??? proof "Chứng minh"
    Lấy $\omega = 1$: $c\,g(c) = g(1)$, nên $g(c) = g(1)/c$ với mọi $c > 0$. Đặt $u = \ln\omega$, mật độ theo $u$ là $g(\omega)\,\frac{d\omega}{du} = \frac{g(1)}{\omega}\,\omega = g(1)$, là hằng số. $\blacksquare$

Đổi đơn vị vị trí (từ token sang câu, chẳng hạn) là nhân $\Delta$ với một hằng số, tương đương nhân mọi $\omega$ với hằng số đó. Khi chưa biết trước ngôn ngữ có cấu trúc ở thang nào (từ, câu, đoạn, chương), cấp số nhân là lựa chọn không thiên vị thang nào. Mật độ $1/\omega$ có tích phân phân kỳ trên $(0,\infty)$ nên phải cắt hai đầu; cắt ở $1$ và $1/b$. Vì vậy **base là tham số cắt**, xấp xỉ thang độ dài lớn nhất mà kernel còn phân biệt được.

## 5. Điều kiện để attention thuần tương đối

Embedding được cộng vào token rồi đi qua $W_q, W_k$. Phần chỉ liên quan tới vị trí trong logit là $e(m)^\top M e(n)$ với $M = W_qW_k^\top$. Định lý A2.1 nói về $M = I$. Với $M$ tổng quát:

!!! theorem "Định lý B1.4 (ma trận giữ tính tương đối)"
    Giả sử các $\omega_k\in(0,\pi)$ đôi một khác nhau, và viết $e(p)$ theo thứ tự (cos, sin) trong mỗi cặp. Khi đó $e(m)^\top Me(n)$ chỉ phụ thuộc $m-n$ khi và chỉ khi $M$ chéo khối $2\times2$ với các khối dạng

    $$
    \begin{pmatrix}\alpha_k & -\beta_k\\ \beta_k&\alpha_k\end{pmatrix}.
    $$

    Khi đó $e(m)^\top Me(n) = \sum_k\big[\alpha_k\cos(\omega_k\Delta)+\beta_k\sin(\omega_k\Delta)\big]$.

??? proof "Chứng minh"
    Gọi $Q$ là ma trận dịch một vị trí, gồm các khối $R(\omega_k)$. Yêu cầu tương đương $e(m+1)^\top Me(n+1) = e(m)^\top Me(n)$ với mọi $m,n$, tức $e(m)^\top(Q^\top MQ-M)e(n) = 0$.

    **Các $e(p)$ sinh ra $\mathbb{R}^d$.** Trong cơ sở phức, tọa độ của $e(p)$ tỉ lệ với $e^{\pm ip\omega_k}$. Có $d$ số $e^{\pm i\omega_k}$ đôi một khác nhau, nên ma trận ghép từ $e(0),\dots,e(d-1)$ là ma trận Vandermonde khả nghịch. Vậy điều kiện tương đương $Q^\top MQ = M$, hay $MQ = QM$.

    **Ma trận giao hoán với $Q$.** Khối $(k,l)$ của $M$ thỏa $R(\omega_k)M_{kl} = M_{kl}R(\omega_l)$. Nếu $k\ne l$, hai phép quay không có giá trị riêng chung nên phương trình Sylvester này chỉ có nghiệm $M_{kl} = 0$. Nếu $k = l$, $M_{kk}$ giao hoán với một phép quay góc $\omega_k\notin\pi\mathbb{Z}$, nên có dạng $\alpha I+\beta J$ với $J = R(\pi/2)$.

    Nhân ra: $e(m)^\top Me(n) = \sum_k \alpha_k\cos(\omega_k\Delta)+\beta_k\sin(\omega_k\Delta)$. $\blacksquare$

Không gian các $M$ hợp lệ có $d$ chiều, trong khi không gian mọi $M$ có $d^2$ chiều. Nói cách khác, sinusoidal **cho phép** attention tương đối nhưng không hề **ép buộc**. Mô hình phải tự học để $W_qW_k^\top$ rơi vào một không gian con chiếm tỉ lệ $1/d$ số chiều. Ngay cả khi học được trên các vị trí đã thấy, phần dư nhỏ không giao hoán vẫn phụ thuộc vị trí tuyệt đối, và phần đó không được kiểm soát ở những vị trí chưa từng gặp.

Hai hướng đi tự nhiên từ đây:

- Cài sẵn điều kiện "chỉ phụ thuộc $\Delta$" vào kiến trúc: phần C và D.
- Để ý rằng khối $\begin{pmatrix}\alpha&-\beta\\\beta&\alpha\end{pmatrix}$ là phép quay kèm co giãn, tức một số phức. RoPE sẽ dùng đúng cấu trúc này, nhưng áp dụng lên **nội dung** $q, k$.

## 6. Phân biệt các vị trí

!!! theorem "Mệnh đề B1.5"
    Ánh xạ $p\mapsto(\sin p,\cos p)$ đơn ánh trên $\mathbb{Z}$. Do đó riêng cặp kênh đầu tiên đã gán cho mỗi vị trí nguyên một vector khác nhau.

??? proof "Chứng minh"
    Nếu hai vị trí nguyên $p\neq r$ có cùng vector thì $p-r = 2\pi j$ với $j$ nguyên khác 0, suy ra $\pi = (p-r)/2j$ là số hữu tỉ. Mâu thuẫn. $\blacksquare$

Trên giấy, một cặp kênh là đủ. Trong thực tế thì không, vì "khác nhau" không có nghĩa là "phân biệt được". Do $710\approx113\cdot2\pi$ (chính là $\pi\approx355/113$), hai vector ở vị trí 0 và 710 chỉ cách nhau $6\cdot10^{-5}$ khi dùng một cặp kênh. Với đủ 512 kênh, khoảng cách đó là 19.4, so với chuẩn của mỗi vector là 16. Các kênh chậm không cần để **phân biệt về lý thuyết**, chúng cần để phân biệt **có biên độ an toàn**.

## 7. Kiểm chứng bằng code

```python
import numpy as np
from pefound.absolute import cosine_kernel, cosine_kernel_limit, sinusoidal

print(cosine_kernel(np.array([10, 100, 1000]), 512))  # 0.679 0.437 0.176
print(cosine_kernel_limit(np.array([10, 100, 1000])))  # 0.682 0.437 0.188

e = sinusoidal(np.arange(60), 8)
m = np.random.default_rng(0).normal(size=(8, 8))
scores = e @ m @ e.T
print(np.ptp(np.diag(scores, -5)))  # khác 0 rõ rệt: M ngẫu nhiên phá tính tương đối
```

Test tương ứng: `test_B1_1_*` đến `test_B1_5_*`.

## 8. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Sinusoidal là position embedding tuyệt đối nên không biểu diễn được vị trí tương đối."** Định lý B1.4 chỉ ra $d$ chiều tự do để làm việc đó.
    - **"Sinusoidal ngoại suy được vì công thức xác định với mọi $p$."** Công thức xác định không có nghĩa là $W_q, W_k$ xử lý đúng. Press et al. (2021) ghi nhận nó không ngoại suy tốt trong thực nghiệm.
    - **"Base 10000 là giới hạn độ dài chuỗi."** Vector vẫn khác nhau ở mọi vị trí. Base quyết định thang mà kernel còn giảm đều.

## 9. Bài tập

1. **(Cơ bản)** Tính $K(\Delta)$ gần đúng cho $b = 10^6$ tại $\Delta = 1000$. Mỗi lần $\Delta$ tăng 10 lần, kernel giảm bao nhiêu?
2. **(Trung bình)** Muốn attention đạt cực đại tại $\Delta = 5$ chỉ bằng phần vị trí. Chọn $\alpha_k,\beta_k$ trong Định lý B1.4.
3. **(Trung bình)** Trong một đầu attention, $M = W_qW_k^\top$ có hạng tối đa $d_k$. Với $d = 512$, $d_k = 64$, đầu đó dùng được tối đa bao nhiêu tần số nếu muốn thuần tương đối?
4. **(Khó)** Triển khai $(x_m+e(m))^\top M(x_n+e(n))$ thành bốn số hạng. Số hạng nào có thể thuần tương đối? Hai số hạng chéo phụ thuộc vào gì? So sánh với bảng ở bài A2.
5. **(Khó)** Chọn mật độ tần số $g(\omega)\propto\omega^{-a}$ trên $[1/b,1]$ với $0<a<1$. Kernel ở vùng giữa giảm theo quy luật nào?

Kata đi kèm: `kata_3_relative_bilinear`. Lời giải: [Phần B](../loi-giai/b.md).
