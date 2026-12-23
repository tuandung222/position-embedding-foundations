# D1. Suy ra RoPE từ yêu cầu

!!! abstract "Mục tiêu bài học"
    - Chứng minh được: nếu vị trí tác động lên query và key bằng ánh xạ tuyến tính và logit chỉ phụ thuộc $\Delta$, thì ánh xạ đó **phải** là phép quay theo từng cặp kênh. RoPE là lời giải duy nhất, sai khác cơ sở và tần số.
    - Biết nới lỏng giả thiết nào thì thu được xPos, và vì sao nới lỏng đó phải trả giá khi attention nhìn hai chiều.
    - Cài đặt được RoPE không dựng ma trận, và nhận ra lỗi hoán vị kênh khi chuyển trọng số giữa hai thư viện.

??? info "Ý chính cho người làm ứng dụng"
    - RoPE quay query và key theo vị trí, sao cho điểm khớp chỉ phụ thuộc khoảng cách.
    - Dịch toàn bộ vị trí, chẳng hạn do đệm bên trái, không làm đổi attention nếu phần đệm đã được che đúng.
    - Phần lớn mô hình ngôn ngữ mở gần đây dùng RoPE, nên hiểu `rope_theta` và `rope_scaling` là đủ cho nhiều việc. Xem [Đọc config và chọn mô hình](../ung-dung/02-doc-config.md).

!!! predict "Dự đoán trước khi đọc"
    1. RoPE nhân query với ma trận quay phụ thuộc vị trí **tuyệt đối** $m$. Vì sao kết quả lại chỉ phụ thuộc $m-n$?
    2. Ngoài phép quay, có họ ma trận $R(m)$ nào khác cho $\langle R(m)q,R(n)k\rangle$ chỉ phụ thuộc $m-n$ với mọi $q,k$ không?
    3. Value có được quay không? Nếu quay cả value thì sao?

## 1. Đặt bài toán

Bài B1 kết thúc ở một khó khăn: cộng $e(n)$ vào token rồi mới chiếu qua $W_q,W_k$ thì tính tương đối chỉ còn khi $W_qW_k^\top$ rơi vào một không gian con rất nhỏ. Su et al. (2021) đảo thứ tự: chiếu trước, rồi mới đưa vị trí vào $q$ và $k$.

Tìm họ ma trận $R(m)\in\mathbb{R}^{d\times d}$, $m\in\mathbb{Z}$, sao cho với **mọi** $q,k\in\mathbb{R}^d$:

$$
\langle R(m)q,\;R(n)k\rangle\ \text{ chỉ phụ thuộc } q,\ k,\ m-n .
\tag{*}
$$

Chuẩn hóa $R(0) = I$: ở vị trí 0 không làm gì cả.

## 2. Định lý duy nhất

!!! theorem "Định lý D1.1"
    Nếu $R(0) = I$ và (\*) đúng thì với mọi $m,n$: $R(m)$ trực giao và $R(m+n) = R(m)R(n)$. Do đó $R(m) = Q^m$ với $Q = R(1)$ trực giao, và trong một cơ sở trực chuẩn thích hợp

    $$
    R(m) = \mathrm{diag}\big(R(m\theta_1),\,R(m\theta_2),\dots\big),\qquad
    R(\alpha) = \begin{pmatrix}\cos\alpha&-\sin\alpha\\ \sin\alpha&\cos\alpha\end{pmatrix},
    $$

    cùng với một số tọa độ giữ nguyên hoặc đổi dấu theo $(-1)^m$.

??? tip "Gợi ý"
    (\*) đúng với mọi $q,k$ nên là đẳng thức ma trận: $R(m)^\top R(n) = G(m-n)$. Thử $m = n$. Sau đó thử $n = m+s$.

??? proof "Chứng minh"
    Vì (\*) đúng với mọi $q,k$, tồn tại hàm ma trận $G$ sao cho $R(m)^\top R(n) = G(m-n)$.

    **Trực giao.** Lấy $m=n$: $R(m)^\top R(m) = G(0) = R(0)^\top R(0) = I$.

    **Đồng cấu.** Lấy $n = m+s$: $R(m)^\top R(m+s) = G(-s) = R(0)^\top R(s) = R(s)$. Nhân trái với $R(m)$ và dùng tính trực giao: $R(m+s) = R(m)R(s)$.

    Suy ra $R(m) = R(1)^m$ với mọi $m\in\mathbb{Z}$. Áp dụng dạng chuẩn của ma trận trực giao ([Định lý P1.1](../phu-luc/01-dang-chuan.md)) cho $Q = R(1)$. $\blacksquare$

Chứng minh chỉ gồm hai phép thế, nhưng kết luận rất mạnh: trong lớp ánh xạ tuyến tính áp dụng như nhau cho $q$ và $k$, **RoPE là lựa chọn duy nhất**. Bài tập 5 cho thấy ngay cả giả thiết tuyến tính cũng có thể bỏ.

Cơ sở trực chuẩn $B$ trong định lý không cần quan tâm khi huấn luyện từ đầu: $R(m) = B\,\Lambda(m)B^\top$ nên $\langle R(m)q,R(n)k\rangle = \langle\Lambda(m)B^\top q,\Lambda(n)B^\top k\rangle$, và $B^\top W_q^\top$ cũng chỉ là một ma trận học được khác. Thứ còn lại để thiết kế là **các tần số $\theta_k$**. RoFormer lấy lại tần số của sinusoidal, $\theta_k = 10000^{-2k/d}$.

So sánh với bài A2 cho thấy hai định lý là một cặp:

| | Vị trí là | Yêu cầu | Kết quả |
|---|---|---|---|
| Định lý A2.1 | vector $e(m)$ | $\langle e(m),e(n)\rangle$ chỉ phụ thuộc $\Delta$ | $e(m) = Q^me(0)$ |
| Định lý D1.1 | toán tử $R(m)$ | $\langle R(m)q,R(n)k\rangle$ chỉ phụ thuộc $\Delta$ | $R(m) = Q^m$ |

Sinusoidal là quỹ đạo của **một** vector cố định dưới phép quay. RoPE áp dụng cùng phép quay đó lên **mọi** vector nội dung.

## 3. Dạng số phức

Gộp mỗi cặp kênh thành một số phức $\tilde q_k = q_{2k}+iq_{2k+1}$. Quay góc $m\theta_k$ là nhân với $e^{im\theta_k}$, và

$$
\langle R(m)q,R(n)k\rangle = \mathrm{Re}\sum_{k}\tilde q_k\overline{\tilde k_k}\,e^{i\Delta\theta_k}
= \sum_k|\tilde q_k||\tilde k_k|\cos(\Delta\theta_k+\varphi_k),
$$

với $\varphi_k = \arg(\tilde q_k\overline{\tilde k_k})$. Vị trí tuyệt đối triệt tiêu vì $e^{im\theta}\cdot\overline{e^{in\theta}} = e^{i(m-n)\theta}$. Đó là câu trả lời cho dự đoán thứ nhất.

Công thức cuối là cách đọc RoPE nên nhớ: **nội dung quyết định biên độ $|\tilde q_k||\tilde k_k|$ và pha $\varphi_k$, khoảng cách chỉ làm pha chạy đi**. Bài D2 khai thác nó để phân tích chuyện suy giảm.

Ba tính chất đọc được ngay:

1. $\lVert R(m)q\rVert = \lVert q\rVert$: vị trí không làm thay đổi độ lớn.
2. $\Delta=0$ cho lại đúng $q^\top k$.
3. Value không bị quay. Nếu quay cả value, đầu ra $\sum_n\alpha_{mn}R(n)v_n$ chứa vị trí tuyệt đối $n$, và Mệnh đề C1.1 không còn đúng.

## 4. Nới lỏng giả thiết

Định lý D1.1 dùng **cùng** một $R$ cho query và key. Cho phép hai họ khác nhau thì sao?

!!! theorem "Định lý D1.2 (nghiệm tổng quát)"
    Giả sử $A(m),B(n)$ khả nghịch và $\langle A(m)q,B(n)k\rangle$ chỉ phụ thuộc $q,k,m-n$. Khi đó tồn tại $M\in GL(d)$ sao cho, sau khi hấp thụ các ma trận hằng vào $W_q$ và $W_k$,

    $$
    \text{logit} = q^\top M^{\Delta}k .
    $$

    Ngược lại, mọi $M$ khả nghịch đều cho một nghiệm.

??? proof "Chứng minh"
    Đặt $A(m)^\top B(n) = G(m-n)$. Cho $n=0$: $A(m)^\top = G(m)B(0)^{-1}$. Cho $m=0$: $B(n) = A(0)^{-\top}G(-n)$. Nhân lại, dùng $G(0) = A(0)^\top B(0)$:

    $$
    G(m-n) = G(m)\,G(0)^{-1}\,G(-n).
    $$

    Đặt $H(t) = G(t)G(0)^{-1}$ thì $H(m-n) = H(m)H(-n)$ và $H(0)=I$: $H$ là đồng cấu từ $\mathbb{Z}$, nên $H(t) = M^t$ với $M = H(1)$. Vậy logit là $q^\top M^\Delta G(0)k$, và $G(0)k$ là key sau một phép chiếu khác.

    Chiều ngược lại: $A(m) = (M^m)^\top$, $B(n) = M^{-n}$. $\blacksquare$

$M$ có thể là phép quay kèm co giãn, $M = \zeta R(\theta)$: đó là **xPos** (bài [D3](03-xpos.md)). Cái giá của việc bỏ tính trực giao:

!!! theorem "Hệ quả D1.3 (bị chặn hai chiều)"
    $\sup_{\Delta\in\mathbb{Z}}\lVert M^\Delta\rVert<\infty$ khi và chỉ khi $M$ đồng dạng với một ma trận trực giao, tức là RoPE sau một phép đổi cơ sở.

??? proof "Chứng minh"
    Nếu $M = SQS^{-1}$ với $Q$ trực giao thì $\lVert M^\Delta\rVert\le\lVert S\rVert\lVert S^{-1}\rVert$.

    Ngược lại, giả sử bị chặn và xét dạng Jordan. Nếu có giá trị riêng $|\lambda|>1$ thì $\lVert M^\Delta\rVert\ge|\lambda|^\Delta\to\infty$ khi $\Delta\to+\infty$. Nếu $|\lambda|<1$ thì điều đó xảy ra khi $\Delta\to-\infty$. Nếu mọi $|\lambda|=1$ nhưng có khối Jordan cỡ $\ge2$ thì $\lVert M^\Delta\rVert$ tăng ít nhất tuyến tính. Vậy $M$ chéo hóa được trên $\mathbb{C}$ với mọi giá trị riêng có mô-đun 1. Vì $M$ thực, các giá trị riêng phức đi theo cặp liên hợp, ghép lại thành các khối quay, nên $M$ đồng dạng thực với một ma trận trực giao. $\blacksquare$

Với attention nhân quả ($\Delta\ge0$), $M$ co lại là chấp nhận được. Với attention hai chiều, logit phía tương lai sẽ phình theo cấp số mũ. Trong lớp nghiệm tổng quát, RoPE là trường hợp duy nhất an toàn cho cả hai chiều.

## 5. Cài đặt

Dạng ma trận tốn $O(d^2)$ cho mỗi vector. Vì $R(m)$ chéo khối, chỉ cần

$$
\begin{pmatrix}x_{2k}\\x_{2k+1}\end{pmatrix}\mapsto
\begin{pmatrix}\cos m\theta_k\,x_{2k}-\sin m\theta_k\,x_{2k+1}\\ \sin m\theta_k\,x_{2k}+\cos m\theta_k\,x_{2k+1}\end{pmatrix}.
$$

Có hai cách chọn cặp kênh trong các thư viện phổ biến: **xen kẽ** $(2k,2k+1)$ như công thức trên, và **hai nửa** $(k,k+d/2)$, thường nhận ra qua hàm `rotate_half`.

!!! theorem "Mệnh đề D1.4"
    Gọi $\Pi$ là hoán vị đưa kênh $2k\to k$, $2k+1\to k+d/2$. Khi đó $R_{\text{nửa}}(m) = \Pi R_{\text{xen kẽ}}(m)\Pi^\top$. Hai cách cho cùng logit nếu $q,k$ của cách hai nửa được hoán vị bằng $\Pi$, và nói chung cho logit khác nhau nếu không hoán vị.

??? proof "Chứng minh"
    $\Pi R_{\text{xen kẽ}}\Pi^\top$ là cùng phép quay viết trong cơ sở đánh số lại, và cặp $(2k,2k+1)$ trở thành $(k,k+d/2)$. Vì $\Pi$ trực giao: $\langle\Pi R(m)\Pi^\top\Pi q,\ \Pi R(n)\Pi^\top\Pi k\rangle = \langle R(m)q,R(n)k\rangle$. Nếu dùng nhầm $q$ thay cho $\Pi q$, các kênh bị ghép cặp sai và gán sai tần số. $\blacksquare$

Đây là nguồn lỗi thật khi chuyển checkpoint giữa hai quy ước: quên hoán vị các hàng của $W_q, W_k$ thì mô hình vẫn chạy, shape vẫn khớp, chỉ có chất lượng sụp đổ.

## 6. Kiểm chứng bằng code

```python
import numpy as np
from pefound.absolute import geometric_frequencies
from pefound.rotary import rope

rng = np.random.default_rng(0)
q, k, freqs = rng.normal(size=(1, 8)), rng.normal(size=(1, 8)), geometric_frequencies(8)
for m in (4, 50, 999):
    print((rope(q, np.array([m]), freqs) @ rope(k, np.array([m - 4]), freqs).T).item())
# ba giá trị trùng nhau: chỉ phụ thuộc khoảng cách 4
```

## 7. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"RoPE là position embedding tuyệt đối vì nó dùng $m$."** Phép biến đổi dùng $m$, logit chỉ chứa $\Delta$.
    - **"RoPE là một mẹo số phức."** Số phức chỉ là ký hiệu. Nội dung toán học là Định lý D1.1.
    - **"RoPE thay thế được ALiBi."** Trong khung song affine, RoPE chỉ có $A(\Delta)$. Với $q=0$ hoặc $k=0$ logit bằng 0 ở mọi khoảng cách, nên RoPE không tạo được ưu tiên khoảng cách độc lập với nội dung.

## 8. Bài tập

1. **(Cơ bản)** Viết lại chứng minh Định lý D1.1 mà không nhìn, trong tối đa 6 dòng.
2. **(Trung bình)** Bỏ chuẩn hóa $R(0) = I$, chỉ giả sử $R(0)$ khả nghịch. Kết luận thay đổi thế nào?
3. **(Trung bình)** Định lý chỉ xét $m\in\mathbb{Z}$. Với $m\in\mathbb{R}$ và $R$ liên tục, chứng minh $R(m) = e^{mA}$ với $A$ phản đối xứng. Tọa độ $(-1)^m$ còn tồn tại không?
4. **(Khó)** Yêu cầu (\*) đòi đúng với mọi $q,k$. Thay bằng: chỉ đúng khi $q = k$. Tìm một họ $R$ không trực giao thỏa điều kiện yếu này, hoặc chứng minh không có.
5. **(Khó)** Giả sử $R(m)$ là một ánh xạ **tùy ý** $\mathbb R^d\to\mathbb R^d$, không giả thiết tuyến tính, nhưng vẫn dùng chung cho $q$ và $k$, với $R(0)=\mathrm{id}$. Định lý D1.1 còn đúng không?

Kata đi kèm: `kata_7_rope`. Lời giải: [Phần D](../loi-giai/d.md).
