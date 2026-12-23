# C1. Shaw và Transformer-XL

!!! abstract "Mục tiêu bài học"
    - Đọc được Shaw et al. và Transformer-XL như hai cách điền vào khung song affine của bài A2.
    - Giải thích được hậu quả của phép cắt khoảng cách (*clipping*): những gì một lớp không còn phân biệt được.
    - Tự dẫn lại được mẹo dịch hàng (*relative shift*) bằng số học chỉ số, thay vì thuộc lòng đoạn code.

??? info "Ý chính cho người làm ứng dụng"
    - Mô hình học theo khoảng cách giữa hai token, nên một quy luật học ở đầu văn bản dùng lại được ở cuối.
    - Khi khoảng cách bị cắt ở 16, một lớp không phân biệt được token cách 20 bước với token cách 200 bước. Nội dung và các lớp sau phải bù phần này.

!!! predict "Dự đoán trước khi đọc"
    1. Transformer-XL xử lý văn bản theo từng đoạn và giữ lại hidden state của đoạn trước. Điều gì hỏng nếu nó vẫn dùng sinusoidal cộng vào embedding, mỗi đoạn đánh số lại từ 0?
    2. Shaw et al. cắt khoảng cách tại $k=16$. Một lớp như vậy có phân biệt được từ ở cách 20 token với từ ở cách 200 token không?

## 1. Shaw et al. (2018)

Ý tưởng: coi các token là đỉnh của một đồ thị đầy đủ, cạnh $(m,n)$ có nhãn là khoảng cách. Mỗi nhãn có hai vector học được, một cho key và một cho value:

$$
s_{mn} = \frac{q_m^\top\big(k_n+a^K_{mn}\big)}{\sqrt{d_k}},\qquad
z_m = \sum_n\alpha_{mn}\big(v_n+a^V_{mn}\big),
$$

$$
a^K_{mn} = w^K_{\mathrm{clip}(n-m,\,k)},\qquad \mathrm{clip}(x,k) = \max(-k,\min(k,x)).
$$

Có $2k+1$ nhãn. Trong khung song affine, số hạng mới là $b(\Delta)^\top q$ với $b(\Delta) = a^K_\Delta/\sqrt{d_k}$: **query** chọn khoảng cách nó muốn nhìn. Không có số hạng nào cho phép key tự quảng bá hay ưu tiên khoảng cách độc lập với nội dung.

Vector $a^V$ làm một việc mà các phương pháp chỉ sửa logit không làm được: nó đưa thông tin khoảng cách **vào đầu ra**. Nếu mọi token giống hệt nhau, attention chỉ sửa logit vẫn trả về cùng một vector ở mọi vị trí, còn $\sum_n\alpha_{mn}a^V_{mn}$ thì khác nhau giữa các vị trí gần đầu chuỗi.

### Hậu quả của phép cắt

!!! theorem "Mệnh đề C1.2"
    Trong một lớp attention nhân quả kiểu Shaw với ngưỡng cắt $k$, đầu ra tại $m$ không đổi khi hoán vị tùy ý các token có $\Delta\ge k$ với nhau.

??? proof "Chứng minh"
    Các token có $\Delta = m-n\ge k$ dùng chung $a^K_{-k}$ và $a^V_{-k}$. Đóng góp của mỗi token như vậy vào tử số và mẫu số của softmax chỉ phụ thuộc nội dung $x_n$. Tổng trên nhóm này không đổi khi đổi chỗ các số hạng, giống hệt Định lý A1.2. $\blacksquare$

Ngoài ngưỡng cắt, một lớp Shaw trở lại thành mô hình túi từ. Vậy câu trả lời cho dự đoán thứ hai là không phân biệt được, trong một lớp. Xếp nhiều lớp nới rộng phạm vi này theo cách tương tự trường nhìn của mạng tích chập. Đổi lại, phép cắt cho một dạng tổng quát hóa miễn phí: khoảng cách 5000 chưa từng thấy vẫn dùng tham số đã học của nhãn $-k$.

## 2. Transformer-XL (2019)

### Vấn đề của vị trí tuyệt đối khi có bộ nhớ

Transformer-XL nối hidden state của đoạn trước vào key và value của đoạn hiện tại. Nếu mỗi đoạn đánh số lại từ 0, token thứ 3 của đoạn trước và token thứ 3 của đoạn này mang cùng vector vị trí. Mô hình không thể biết cái nào gần hơn. Yêu cầu tối thiểu là kết quả không phụ thuộc mốc đánh số.

!!! theorem "Mệnh đề C1.1 (không phụ thuộc điểm bắt đầu)"
    Nếu ở mọi lớp, logit chỉ phụ thuộc nội dung và $\Delta$, và vị trí không được cộng vào embedding, thì đầu ra của cả mạng không đổi khi đánh số các vị trí từ $t$ thay vì từ 0.

??? proof "Chứng minh"
    Quy nạp theo số lớp. Đầu vào lớp đầu không chứa vị trí. Nếu đầu vào của một lớp không phụ thuộc $t$ thì logit $s(q_m,k_n;\Delta)$ cũng không, vì $\Delta = (m+t)-(n+t)$. Vậy attention, rồi MLP, cho đầu ra không phụ thuộc $t$. $\blacksquare$

Với sinusoidal cộng vào embedding, bước cơ sở của quy nạp đã sai. `test_C1_1_*` cho thấy đầu ra lệch hẳn khi dịch 1000 vị trí, còn RoPE thì giữ nguyên tới sai số làm tròn.

### Bốn số hạng

Khai triển logit khi vị trí tuyệt đối $U_m$ được cộng vào embedding $E_{x_m}$:

$$
\underbrace{E_{x_m}^\top W_q^\top W_kE_{x_n}}_{(a)}+\underbrace{E_{x_m}^\top W_q^\top W_kU_n}_{(b)}+\underbrace{U_m^\top W_q^\top W_kE_{x_n}}_{(c)}+\underbrace{U_m^\top W_q^\top W_kU_n}_{(d)}.
$$

Ba số hạng (b), (c), (d) chứa vị trí tuyệt đối. Transformer-XL thay từng cái bằng dạng chỉ phụ thuộc $\Delta$:

$$
\underbrace{E_{x_m}^\top W_q^\top W_{k,E}E_{x_n}}_{(a)}+\underbrace{E_{x_m}^\top W_q^\top W_{k,R}R_{\Delta}}_{(b)}+\underbrace{u^\top W_{k,E}E_{x_n}}_{(c)}+\underbrace{v^\top W_{k,R}R_{\Delta}}_{(d)}.
$$

- Ở (b) và (d), $U_n$ trở thành $R_\Delta$, là vector sinusoidal **không học** của khoảng cách.
- Ở (c) và (d), $W_qU_m$ là thứ duy nhất phụ thuộc vị trí query. Muốn logit chỉ phụ thuộc $\Delta$, nó phải trở thành hằng số. Hằng số đó là các vector học được $u$ và $v$.
- $W_{k,E}$ và $W_{k,R}$ tách riêng, vì "khớp nội dung" và "khớp khoảng cách" không có lý do gì phải dùng chung phép chiếu.

Kết quả lấp đầy cả bốn ô của khung song affine, chỉ thiếu khả năng thay đổi $A(\Delta)$. Shaw et al. là trường hợp chỉ giữ (a) và (b).

$R_\Delta$ là sinusoidal nên có giá trị cho mọi $\Delta$ và biến thiên trơn, nhờ vậy mô hình dùng được bộ nhớ dài hơn lúc huấn luyện. Ở đây sinusoidal mã hóa **khoảng cách**, không phải vị trí. Đó là chỗ khác căn bản so với bài B1, dù công thức giống nhau.

## 3. Tính hiệu quả

Số hạng (b) cần $q_m^\top r_\Delta$ với $r_\Delta = W_{k,R}R_\Delta$ cho mọi cặp $(m,n)$. Dựng tensor $r_{m-n}$ đầy đủ tốn $O(L^2d)$ bộ nhớ. Nhưng chỉ có $2L-1$ khoảng cách khác nhau, nên ta tính

$$
S[m,c] = q_m^\top r^{(c)},\qquad c = (n-m)+(L-1)\in\{0,\dots,2L-2\},
$$

chỉ tốn $O(L^2)$ bộ nhớ cho kết quả và $O(Ld)$ cho bảng $r$. Vấn đề còn lại: cột của $S$ được đánh theo khoảng cách, trong khi cần đánh theo $n$.

!!! theorem "Mệnh đề C1.3 (relative shift)"
    Thêm một cột đệm vào cuối $S$ để được shape $(L,2L)$, trải phẳng theo hàng, lấy $L(2L-1)$ phần tử đầu, xếp lại thành $(L,2L-1)$, rồi bỏ $L-1$ cột đầu. Kết quả là ma trận $T$ với $T[m,n] = S[m,\,n-m+L-1]$.

??? tip "Gợi ý"
    Viết chỉ số phẳng của $S[m,c]$ trong mảng có $2L$ cột, thay $c = n-m+L-1$, rồi chia cho $2L-1$.

??? proof "Chứng minh"
    Trong mảng $(L,2L)$, phần tử $S[m,c]$ có chỉ số phẳng $2Lm+c$. Thay $c = n-m+L-1$:

    $$
    2Lm+n-m+L-1 = (2L-1)\,m+(n+L-1).
    $$

    Với $0\le n\le L-1$ thì $L-1\le n+L-1\le2L-2$, tức nhỏ hơn $2L-1$. Vậy sau khi xếp lại với $2L-1$ cột, phần tử này nằm đúng ở hàng $m$, cột $n+L-1$. Bỏ $L-1$ cột đầu thì nó về cột $n$. Chỉ số phẳng lớn nhất cần dùng là $(2L-1)L-1$, nằm trong phần đã giữ lại. $\blacksquare$

Toàn bộ mẹo là một đẳng thức số học: thêm một cột rồi bớt một cột làm mỗi hàng trượt đi đúng một ô so với hàng trước.

## 4. Kiểm chứng bằng code

```python
import numpy as np
from pefound.relative import rel_shift

L = 4
S = np.tile(np.arange(-(L - 1), L), (L, 1))  # S[m, c] chính là khoảng cách n - m
print(rel_shift(S))
# [[ 0  1  2  3]
#  [-1  0  1  2]
#  [-2 -1  0  1]
#  [-3 -2 -1  0]]
```

## 5. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Transformer-XL dùng lại sinusoidal nên vẫn là vị trí tuyệt đối."** Đối số của sinusoidal là $\Delta$.
    - **"Vector $u,v$ là bias thông thường."** Chúng thay cho *vị trí của query* sau khi yêu cầu logit không phụ thuộc mốc đánh số.
    - **"Clip làm mất thông tin nên tệ."** Clip vừa làm mất độ phân giải ở xa, vừa đảm bảo không có khoảng cách nào rơi vào vùng tham số chưa được huấn luyện.

## 6. Bài tập

1. **(Cơ bản)** Đếm số tham số vị trí của Shaw et al. với $k=16$, $d_k=64$, 8 đầu, 6 lớp, không chia sẻ gì. So với bảng tuyệt đối $512\times512$.
2. **(Trung bình)** Viết phiên bản nhân quả của relative shift, khi $S$ có shape $(L,L)$ và cột $c$ ứng với $\Delta = L-1-c\ge0$. Đẳng thức chỉ số thay đổi thế nào?
3. **(Trung bình)** Với ngưỡng cắt $k$, có thể dùng hai lớp Shaw để token $m$ biết token nào nằm ở đúng khoảng cách $2k-2$ không? Mô tả một cách dựng.
4. **(Khó)** Chứng minh: nếu logit có dạng $q_m^\top k_n+g(m)^\top k_n+h(m,n)$ với $q_m, k_n$ tùy ý và toàn bộ biểu thức bất biến tịnh tiến, thì $g$ phải là hằng số. Đây là lý do $u$ xuất hiện.

Kata đi kèm: `kata_4_rel_shift`. Lời giải: [Phần C](../loi-giai/c.md).
