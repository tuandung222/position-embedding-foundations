# C3. ALiBi và KERPLE

!!! abstract "Mục tiêu bài học"
    - Phát biểu và chứng minh được **tiêu chuẩn khả tổng**: bias nào giữ được attention ở gần khi ngữ cảnh dài vô hạn.
    - Hiểu ALiBi như một cửa sổ mềm có độ rộng tính được, và nói rõ được "ngoại suy độ dài" của nó có nghĩa gì.
    - Biết kernel xác định dương có điều kiện (CPD) đóng góp gì cho KERPLE, và không đóng góp gì.

??? info "Ý chính cho người làm ứng dụng"
    - ALiBi hoạt động như một cửa sổ mềm: token càng xa càng ít ảnh hưởng.
    - Perplexity ổn định trên văn bản dài có thể chỉ do mô hình bỏ qua phần xa. Cần đo riêng khả năng tìm thông tin ở xa.
    - Phương pháp này hợp với tác vụ mà phần gần nhất quan trọng nhất.

!!! predict "Dự đoán trước khi đọc"
    1. So ba bias $-\Delta/64$, $-2\ln(1+\Delta)$ và $-\tfrac12\ln(1+\Delta)$. Cái nào giữ attention ở gần khi $L\to\infty$?
    2. ALiBi huấn luyện ở độ dài 1024 và chạy ở độ dài 4096 mà perplexity không tăng. Kết quả này có chứng tỏ mô hình đang dùng thông tin cách xa 3000 token không?

## 1. ALiBi

Press et al. (2021) bỏ hẳn position embedding và cộng vào logit một hình phạt tuyến tính, không học:

$$
s_{mn} = \frac{q_m^\top k_n}{\sqrt{d_k}}-\mu_h\,(m-n),\qquad n\le m,\qquad \mu_h = 2^{-8h/H},\; h = 1,\dots,H .
$$

Với 8 đầu, các độ dốc là $\frac12,\frac14,\dots,\frac1{256}$. Bias không bị chia cho $\sqrt{d_k}$.

Theo Mệnh đề C2.1, tiên nghiệm tương ứng là $\pi(\Delta)\propto e^{-\mu\Delta}$, một phân phối hình học. Từ đó tính được độ rộng của từng đầu:

| $\mu$ | nửa chu kỳ $\ln2/\mu$ | khoảng cách trung bình $1/(e^{\mu}-1)$ |
|---:|---:|---:|
| 1/2 | 1.4 | 1.5 |
| 1/16 | 11.1 | 15.5 |
| 1/64 | 44.4 | 63.5 |
| 1/256 | 177.4 | 255.5 |

Độ dốc xếp theo cấp số nhân nên độ rộng cũng vậy: mỗi đầu phụ trách một thang độ dài. Cùng một nguyên lý với tần số cấp số nhân ở Mệnh đề B1.3, nhưng áp dụng cho độ rộng cửa sổ.

## 2. Tiêu chuẩn khả tổng

Câu hỏi chung cho mọi bias $b(\Delta)$: khi $L\to\infty$, attention có trôi dần ra xa không? Giả sử logit nội dung bị chặn, $|a_{mn}|\le A$. Gọi $T_D(L)$ là khối lượng attention rơi vào $\Delta\ge D$ khi ngữ cảnh dài $L$.

!!! theorem "Định lý C3.1 (tiêu chuẩn khả tổng)"
    1. Nếu $\sum_{\Delta\ge0}e^{b(\Delta)}<\infty$ thì $T_D(L)\to0$ khi $D\to\infty$, **đều theo $L$**: có một cửa sổ hữu hạn chứa gần hết attention, bất kể ngữ cảnh dài bao nhiêu.
    2. Nếu $\sum_{\Delta\ge0}e^{b(\Delta)}=\infty$ thì với **mọi** $D$ cố định, $T_D(L)\to1$ khi $L\to\infty$: attention luôn trôi ra xa.

??? tip "Gợi ý"
    Mỗi trọng số chưa chuẩn hóa nằm giữa $e^{-A}e^{b(\Delta)}$ và $e^{A}e^{b(\Delta)}$. Chặn tử số và mẫu số.

??? proof "Chứng minh"
    Đặt $S_N = \sum_{\Delta<N}e^{b(\Delta)}$.

    **Phần 1.** Với $L>D$, tử số của $T_D(L)$ không quá $e^A\sum_{\Delta\ge D}e^{b(\Delta)}$, mẫu số không dưới $e^{-A}S_D$. Vậy

    $$
    T_D(L)\le e^{2A}\,\frac{\sum_{\Delta\ge D}e^{b(\Delta)}}{S_D}.
    $$

    Vế phải không chứa $L$. Khi $D\to\infty$, tử là đuôi của một chuỗi hội tụ nên về 0, còn $S_D$ tăng.

    **Phần 2.** Khối lượng ở gần là $1-T_D(L)\le\dfrac{e^AS_D}{e^{-A}S_L} = e^{2A}\dfrac{S_D}{S_L}$. Với $D$ cố định và $S_L\to\infty$, vế phải về 0. $\blacksquare$

Ranh giới nằm ở $b(\Delta)\approx-\ln\Delta$, vì $\sum1/\Delta$ phân kỳ nhưng $\sum1/\Delta^{r}$ hội tụ khi $r>1$.

| Bias | $e^{b(\Delta)}$ | Khả tổng |
|---|---|---|
| Không có bias (NoPE, sinusoidal, RoPE) | 1 | không |
| T5 | bị chặn dưới | không |
| KERPLE log: $-r_1\ln(1+r_2\Delta)$ | $(1+r_2\Delta)^{-r_1}$ | khi và chỉ khi $r_1>1$ |
| KERPLE lũy thừa: $-r_1\Delta^{r_2}$ | $e^{-r_1\Delta^{r_2}}$ | có |
| ALiBi | $e^{-\mu\Delta}$ | có |

![Khối lượng attention ở khoảng cách từ 200 trở lên theo độ dài ngữ cảnh, với bốn loại bias](../assets/c3-kha-tong.svg)

**Phạm vi áp dụng.** Định lý là phát biểu tiệm cận với hằng số $e^{2A}$. Nếu $A = 10$ thì $e^{2A}\approx5\cdot10^8$, nên ở độ dài thực tế, nội dung đủ mạnh có thể át hoàn toàn hiệu ứng này. RoPE không khả tổng nhưng vẫn hoạt động tốt ở ngữ cảnh dài khi mô hình học được logit nội dung đủ sắc. Định lý cho biết điều gì được **kiến trúc đảm bảo**, không cho biết điều gì mô hình học được.

## 3. Ý nghĩa của ngoại suy trong ALiBi

!!! theorem "Hệ quả C3.2 (ALiBi là cửa sổ mềm)"
    Với bias $-\mu\Delta$ và $|a_{mn}|\le A$: $\;T_D(L)\le e^{2A-\mu D}$ với mọi $L$.

??? proof "Chứng minh"
    Tử số không quá $e^A\sum_{\Delta=D}^{L-1}e^{-\mu\Delta} = e^{A-\mu D}\sum_{j=0}^{L-D-1}e^{-\mu j}$. Mẫu số không dưới $e^{-A}\sum_{j=0}^{L-1}e^{-\mu j}$, và tổng này không nhỏ hơn tổng ở tử. $\blacksquare$

Muốn chú ý đáng kể tới khoảng cách $D$, nội dung phải có "ngân sách" $2A\gtrsim\mu D$. Ngay ở đầu có độ dốc nhỏ nhất $\mu = 1/256$, token cách 4096 đã chịu hình phạt 16 nat, tức trọng số giảm khoảng chín triệu lần.

Điều này cho một cách đọc tỉnh táo về "train short, test long". Khi chạy ở độ dài gấp bốn, phần ngữ cảnh thêm vào gần như không ảnh hưởng tới logit. Mô hình không gặp tình huống lạ nên perplexity không xấu đi. Perplexity ổn định vì vậy **không** phải bằng chứng cho khả năng dùng thông tin ở xa. Hai năng lực đó cần đo riêng: perplexity theo độ dài, và một tác vụ buộc phải lấy thông tin ở khoảng cách cho trước.

## 4. KERPLE và kernel CPD

Chi et al. (2022) đặt câu hỏi: họ hàm nào của $|m-n|$ là lựa chọn tự nhiên cho bias? Câu trả lời của họ dùng kernel **xác định dương có điều kiện** (*conditionally positive definite*, CPD): $\tilde k$ đối xứng và

$$
\sum_{i,j}c_ic_j\,\tilde k(x_i,x_j)\ge0\quad\text{với mọi } c \text{ có } \sum_ic_i = 0 .
$$

!!! theorem "Định lý C3.3 (khoảng cách âm là CPD)"
    1. Với mọi ánh xạ $\phi$ vào một không gian Hilbert, $\tilde k(x,y) = -\lVert\phi(x)-\phi(y)\rVert^2$ là CPD.
    2. $-|x-y|$ có dạng đó, nên là CPD. Tức bias của ALiBi là CPD.
    3. $-r_1|x-y|^{r_2}$ với $0<r_2\le2$ và $-r_1\ln(1+r_2|x-y|)$ là CPD.

??? proof "Chứng minh phần 1 và 2"
    **Phần 1.** Khai triển $\lVert\phi_i-\phi_j\rVert^2 = \lVert\phi_i\rVert^2+\lVert\phi_j\rVert^2-2\langle\phi_i,\phi_j\rangle$. Khi $\sum c_i = 0$, hai số hạng đầu triệt tiêu: $\sum_{i,j}c_ic_j\lVert\phi_i\rVert^2 = \big(\sum_jc_j\big)\sum_ic_i\lVert\phi_i\rVert^2 = 0$. Còn lại

    $$
    \sum_{i,j}c_ic_j\tilde k(x_i,x_j) = 2\sum_{i,j}c_ic_j\langle\phi_i,\phi_j\rangle = 2\Big\lVert\sum_ic_i\phi_i\Big\rVert^2\ge0 .
    $$

    **Phần 2.** Gán cho $x\ge0$ hàm bậc thang $\phi_x(t) = \mathbb 1[0\le t<x]$ trong $L^2(\mathbb{R})$. Hai hàm $\phi_x,\phi_y$ khác nhau đúng trên đoạn giữa $x$ và $y$, nên $\lVert\phi_x-\phi_y\rVert^2 = |x-y|$. $\blacksquare$

Phần 3 cần thêm công cụ, xem [Phụ lục P2](../phu-luc/02-cpd.md).

CPD gần với xác định dương tới mức nào? Nếu có hằng số $c$ để $c+\tilde k$ xác định dương thì $c+\tilde k(m,n) = \langle\psi(m),\psi(n)\rangle$: bias trở thành tích vô hướng của các "vector vị trí ẩn", và $c$ biến mất qua softmax. Paper phát biểu điều này cho mọi kernel CPD. Phát biểu đó cần thêm một điều kiện.

!!! theorem "Mệnh đề C3.4 (dịch hằng số cần tính chặt)"
    Trên một tập điểm hữu hạn, nếu $v^\top\tilde Kv>0$ với mọi $v\ne0$ có $\sum v_i=0$, thì tồn tại $c$ để $c\,\mathbf1\mathbf1^\top+\tilde K$ xác định dương. Nếu chỉ có $\ge0$ thì kết luận **có thể sai**: với $\tilde k(x,y) = -(x-y)^2$ trên $\{0,1,2\}$, không có $c$ nào thỏa.

??? proof "Chứng minh"
    **Phần thuận.** Viết $u = v+\varepsilon\mathbf1$ với $\sum v_i=0$, gọi $\lambda>0$ là giá trị nhỏ nhất của $v^\top\tilde Kv/\lVert v\rVert^2$ trên không gian đó. Khi đó

    $$
    u^\top(c\mathbf1\mathbf1^\top+\tilde K)u\ge\lambda\lVert v\rVert^2-2|\varepsilon|\lVert v\rVert\lVert\tilde K\mathbf1\rVert+\varepsilon^2(cN^2+\mathbf1^\top\tilde K\mathbf1).
    $$

    Đây là dạng toàn phương theo $(\lVert v\rVert,|\varepsilon|)$, xác định dương khi $c$ đủ lớn để $\lambda(cN^2+\mathbf1^\top\tilde K\mathbf1)>\lVert\tilde K\mathbf1\rVert^2$.

    **Phản ví dụ.** Lấy $v = (1,-2,1)$. Có $\sum v_i=0$, $\tilde Kv = (-2,-2,-2)$, nên $v^\top\tilde Kv = 0$ và $\mathbf1^\top\tilde Kv = -6$. Với $u = v+\varepsilon\mathbf1$ và $\mathbf1^\top\tilde K\mathbf1 = -12$:

    $$
    u^\top(c\mathbf1\mathbf1^\top+\tilde K)u = 9c\varepsilon^2-12\varepsilon-12\varepsilon^2 .
    $$

    Với mọi $c$, biểu thức này âm khi $\varepsilon>0$ đủ nhỏ. $\blacksquare$

Trường hợp gây lỗi là mút $r_2 = 2$ của họ lũy thừa. Chi tiết về chỗ hổng trong chứng minh gốc có ở bài [E3](../e-tong-hop/03-doc-paper.md). Kết quả thực nghiệm của KERPLE không bị ảnh hưởng, vì thuật toán chỉ dùng $\tilde k$ và softmax không cần $c$.

**CPD không phải điều kiện cần của attention.** Softmax nhận bias bất kỳ; bias của T5 nói chung không CPD mà vẫn chạy tốt. Vai trò của CPD là thu hẹp không gian tìm kiếm về các hàm có diễn giải hình học, và nhờ đó tìm ra họ logarit, họ nằm đúng ở ranh giới của Định lý C3.1.

## 5. Kiểm chứng bằng code

```python
import numpy as np
from pefound.relative import kerple_log_bias, tail_mass

for L in (10**3, 10**5):
    t = np.arange(L)
    print(
        L,
        [
            round(tail_mass(b, 200), 3)
            for b in (-t / 64, kerple_log_bias(t, 2.0, 1.0), kerple_log_bias(t, 0.5, 1.0))
        ],
    )
# 1000   [0.044, 0.002, 0.565]
# 100000 [0.044, 0.003, 0.957]
```

`test_C3_4_*` kiểm tra phản ví dụ với $c$ tới $10^6$. Lưu ý trị riêng âm tiến dần về 0 khi $c$ tăng, nên cách "tăng gấp đôi $c$ cho tới khi hết trị riêng âm" với sai số dấu phẩy động sẽ dừng lại và cho kết luận sai.

## 6. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"ALiBi ngoại suy được nên hiểu văn bản dài hơn."** Nó ổn định ở độ dài lớn hơn vì phần xa gần như bị bỏ qua (Hệ quả C3.2).
    - **"Mọi bias giảm theo khoảng cách đều giữ attention ở gần."** Phải giảm nhanh hơn $-\ln\Delta$.
    - **"Bias phải là kernel hợp lệ."** Không có yêu cầu đó.

## 7. Bài tập

1. **(Cơ bản)** Tính khoảng cách trung bình của tiên nghiệm ALiBi với $\mu = 1/32$. Chứng minh công thức $1/(e^\mu-1)$.
2. **(Trung bình)** Bias $b(\Delta) = -\ln(1+\Delta)-2\ln\ln(e+\Delta)$ có khả tổng không? Dùng tiêu chuẩn tích phân.
3. **(Trung bình)** Thiết kế thí nghiệm phân biệt "perplexity ổn định khi dài" với "dùng được thông tin ở xa". Nêu biến độc lập, đại lượng đo, và kết quả ALiBi dự kiến theo Hệ quả C3.2.
4. **(Khó)** Chứng minh $c-|m-n|$ không xác định dương trên toàn bộ $\mathbb{Z}$ với bất kỳ $c$ nào. Vì sao điều này không mâu thuẫn với phần thuận của Mệnh đề C3.4?
5. **(Khó)** Trong khung song affine, ghép $d(\Delta) = -\mu\Delta$ của ALiBi với $A(\Delta) = R(\Delta)$ của RoPE. Tổ hợp này có tính chất gì mà từng thành phần không có?

Kata đi kèm: `kata_6_summable_bias`. Lời giải: [Phần C](../loi-giai/c.md).
