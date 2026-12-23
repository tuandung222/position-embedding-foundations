# A1. Đối xứng hoán vị của self-attention

!!! abstract "Mục tiêu bài học"
    - Chứng minh được self-attention không mask là một ánh xạ **đẳng biến hoán vị** (*permutation equivariant*), và chỉ ra chính xác bước nào trong chứng minh dùng tới softmax.
    - Phân biệt "đẳng biến" với "bất biến", và biết mỗi khái niệm gây hậu quả gì cho mô hình.
    - Giải thích được mask nhân quả phá đối xứng đến mức nào: một lớp vẫn chưa đọc được thứ tự, hai lớp thì đọc được.

??? info "Ý chính cho người làm ứng dụng"
    - Không có thông tin vị trí, encoder chỉ thấy một túi từ. Đổi thứ tự từ không làm đổi embedding trung bình của câu.
    - Dữ liệu vốn không có thứ tự thì nên bỏ position embedding.
    - Xáo trộn đầu vào rồi đo lại là cách đơn giản để biết mô hình có dùng thứ tự không. Xem [Dữ liệu ngoài văn bản](../ung-dung/04-du-lieu-khac.md).

!!! predict "Dự đoán trước khi đọc"
    Viết câu trả lời ra giấy, kèm mức tự tin từ 0 đến 100%.

    1. Bỏ hết position embedding khỏi một encoder kiểu BERT. Đưa vào "chó cắn người" và "người cắn chó". Vector của từ "cắn" ở lớp cuối có khác nhau giữa hai câu không?
    2. Cũng câu hỏi đó với một decoder nhân quả **một lớp**, xét vector tại token **cuối cùng** của câu "chó cắn người đau" và "người cắn chó đau".
    3. Nếu decoder có hai lớp thì sao?

## 1. Thiết lập

Một chuỗi $L$ token được biểu diễn bằng ma trận $X \in \mathbb{R}^{L\times d}$, hàng $m$ là $x_m^\top$. Một đầu attention tính

$$
\mathrm{SA}(X) = \mathrm{softmax}\!\left(\frac{XW_q W_k^\top X^\top}{\sqrt{d_k}}\right) X W_v ,
$$

trong đó softmax tác động lên từng hàng. Viết theo từng phần tử, với $q_m = W_q^\top x_m$, $k_n = W_k^\top x_n$, $v_n = W_v^\top x_n$:

$$
\mathrm{SA}(X)_m = \sum_n \alpha_{mn} v_n, \qquad
\alpha_{mn} = \frac{\exp(q_m^\top k_n/\sqrt{d_k})}{\sum_{j}\exp(q_m^\top k_j/\sqrt{d_k})}.
$$

Nhìn kỹ công thức: chỉ số $m, n$ chỉ dùng để **gọi tên** token. Không có chỗ nào giá trị số của $m$ hay $n$ tham gia phép tính. Phần còn lại của bài biến nhận xét này thành định lý.

## 2. Định lý đẳng biến

Hoán vị thứ tự token bằng ma trận hoán vị $P \in \{0,1\}^{L\times L}$: chuỗi mới là $PX$. Hai khái niệm cần tách bạch:

- $f$ **bất biến** nếu $f(PX) = f(X)$: đầu ra không đổi.
- $f$ **đẳng biến** nếu $f(PX) = Pf(X)$: đầu ra đổi chỗ theo đúng cách đầu vào đổi chỗ.

!!! theorem "Định lý A1.1 (đẳng biến hoán vị)"
    Với mọi ma trận hoán vị $P$ và mọi $W_q, W_k, W_v$: $\mathrm{SA}(PX) = P\,\mathrm{SA}(X)$. Hệ quả là mọi mạng ghép từ self-attention không mask, MLP theo từng token, layer norm theo từng token và kết nối tắt đều đẳng biến hoán vị.

??? tip "Gợi ý"
    Đặt $S = XW_qW_k^\top X^\top/\sqrt{d_k}$. Ma trận logit của $PX$ là gì? Softmax theo hàng làm gì khi ta đổi chỗ các hàng, và khi ta đổi chỗ các cột?

??? proof "Chứng minh"
    Logit của $PX$ là $(PX)W_qW_k^\top(PX)^\top/\sqrt{d_k} = P S P^\top$.

    Nhân trái với $P$ đổi chỗ các hàng. Softmax xử lý từng hàng độc lập nên $\mathrm{softmax}(PS) = P\,\mathrm{softmax}(S)$. Nhân phải với $P^\top$ đổi chỗ các phần tử trong mỗi hàng. Tử số $\exp(S_{mn})$ đi theo phần tử của nó, còn mẫu số $\sum_n \exp(S_{mn})$ là một tổng nên không phụ thuộc thứ tự. Vậy $\mathrm{softmax}(SP^\top) = \mathrm{softmax}(S)P^\top$.

    Ghép lại, và dùng $P^\top P = I$:

    $$
    \mathrm{SA}(PX) = P\,\mathrm{softmax}(S)\,P^\top \cdot P X W_v = P\,\mathrm{softmax}(S) X W_v = P\,\mathrm{SA}(X).
    $$

    MLP và layer norm áp dụng cùng một hàm $g$ lên từng hàng nên $g(PX) = Pg(X)$. Tổng và hợp của các ánh xạ đẳng biến là đẳng biến. $\blacksquare$

Chỗ duy nhất softmax có vai trò là tính đối xứng của mẫu số. Thay softmax bằng bất kỳ hàm chuẩn hóa nào đối xứng theo các phần tử của hàng (sparsemax, ReLU chia tổng), định lý vẫn đúng. Tính "mù thứ tự" vì vậy đến từ **cấu trúc tổng trên tập hợp**, và không thể sửa bằng cách đổi hàm kích hoạt.

### Hậu quả với encoder

Trong "chó cắn người" và "người cắn chó", token "cắn" giữ nguyên vị trí, hai token kia đổi chỗ. Theo định lý, vector đầu ra của "cắn" **giống hệt nhau** ở mọi lớp. Nếu mô hình lấy trung bình các token để phân loại câu, đầu ra còn bất biến hoàn toàn: $\frac1L\mathbf 1^\top P\,\mathrm{SA}(X) = \frac1L\mathbf 1^\top \mathrm{SA}(X)$. Mô hình thực chất là một hàm trên **đa tập hợp** (*multiset*) token.

Kết quả của Haviv et al. (2022) khớp với điều này: masked LM không có position embedding gần như không học được (perplexity 147.18 so với khoảng 4.06 khi có), trong khi LM nhân quả vẫn học tốt. Phần tiếp theo giải thích vì sao mask nhân quả tạo ra khác biệt.

## 3. Ảnh hưởng của mask nhân quả

Với mask nhân quả, query $m$ chỉ nhìn các key $n \le m$. Gọi $M$ là ma trận mask, $M_{mn} = 1$ khi $n \le m$. Chứng minh ở trên cần thêm điều kiện $PMP^\top = M$.

!!! theorem "Mệnh đề A1.3 (mask nhân quả không còn đối xứng)"
    Hoán vị duy nhất thỏa $PMP^\top = M$ là $P = I$.

??? proof "Chứng minh"
    $PMP^\top = M$ nghĩa là hoán vị $\pi$ tương ứng thỏa $n \le m \iff \pi(n) \le \pi(m)$, tức $\pi$ là một song ánh bảo toàn thứ tự trên $\{0,\dots,L-1\}$. Phần tử nhỏ nhất phải đi vào phần tử nhỏ nhất nên $\pi(0)=0$. Bỏ phần tử đó ra và lặp lại, ta được $\pi = \mathrm{id}$. $\blacksquare$

Mệnh đề này chỉ nói rằng chứng minh cũ **không còn áp dụng được**. Nó chưa nói mô hình đọc được thứ tự. Thực tế với một lớp thì vẫn chưa.

!!! theorem "Định lý A1.2 (một lớp nhân quả chỉ thấy đa tập hợp)"
    Với một lớp attention nhân quả không có thông tin vị trí, đầu ra tại vị trí $m$ chỉ phụ thuộc vào $x_m$ và **đa tập hợp** $\{x_0,\dots,x_m\}$. Đổi thứ tự các token đứng trước $m$ không làm đầu ra tại $m$ thay đổi.

??? proof "Chứng minh"
    Đầu ra tại $m$ là

    $$
    \frac{\sum_{n\le m} e^{q_m^\top k_n/\sqrt{d_k}}\, v_n}{\sum_{n\le m} e^{q_m^\top k_n/\sqrt{d_k}}}.
    $$

    Tử và mẫu đều là tổng trên $n \in \{0,\dots,m\}$ của một hàm chỉ phụ thuộc $x_n$ (khi $x_m$ cố định). Đổi thứ tự các số hạng không đổi tổng. $\blacksquare$

**Vì sao hai lớp lại khác.** Sau lớp một, token ở vị trí $n$ mang tóm tắt của tiền tố $\{x_0..x_n\}$. Đổi chỗ hai token đứng trước thì các tiền tố trung gian thay đổi, nên $h_n$ thay đổi, và lớp hai nhìn thấy sự khác biệt đó. Lấy "chó cắn người đau": tóm tắt tại "cắn" là $\{$chó, cắn$\}$. Với "người cắn chó đau", tóm tắt tại "cắn" là $\{$người, cắn$\}$. Token "đau" ở lớp hai đọc được sự khác biệt này.

Mask nhân quả vì thế là một nguồn thông tin vị trí **gián tiếp**, phải tốn chiều sâu mới lấy ra được. Bài [E1](../e-tong-hop/01-nope.md) phân tích nguồn này mạnh và yếu ở đâu.

## 4. Kiểm chứng bằng code

```python
import numpy as np
from pefound.attention import causal_mask, self_attention
from pefound.toy import ToyTransformer

rng = np.random.default_rng(0)
x = rng.normal(size=(5, 8))
swapped = x[[1, 0, 2, 3, 4]]  # đổi chỗ hai token đầu
w = [rng.normal(size=(8, 8)) for _ in range(3)]
mask = causal_mask(5)

one = self_attention(x, *w, mask=mask)[-1] - self_attention(swapped, *w, mask=mask)[-1]
net = ToyTransformer.random(rng, 8, depth=2)
two = net(x, mask)[-1] - net(swapped, mask)[-1]
print(np.abs(one).max(), np.abs(two).max())  # cỡ 1e-16 và cỡ 1e-1 trở lên
```

Các test tương ứng: `test_A1_1_*`, `test_A1_2_*`, `test_A1_3_*` trong `tests/test_a_nen_tang.py`.

## 5. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Self-attention bất biến với thứ tự."** Nó đẳng biến. Đầu ra vẫn đổi chỗ theo đầu vào. Chỉ khi gộp (lấy trung bình, lấy tổng) mới thành bất biến.
    - **"Multi-head giúp mô hình biết thứ tự."** Mỗi đầu đều đẳng biến, ghép các đầu lại vẫn đẳng biến.
    - **"Decoder nhân quả đã biết thứ tự nên không cần position embedding."** Đúng một phần: cần từ hai lớp, và năng lực đó có giới hạn cụ thể (bài E1).

## 6. Bài tập

1. **(Cơ bản)** Chứng minh rằng layer norm tính trên *cả chuỗi* (gộp $L\times d$ phần tử để lấy trung bình và phương sai) vẫn giữ tính đẳng biến. Batch norm theo từng vị trí thì sao?
2. **(Cơ bản)** Cross-attention có query từ $Y$ và key, value từ $X$. Phát biểu và chứng minh tính đối xứng của nó khi hoán vị $X$, khi hoán vị $Y$.
3. **(Trung bình)** Định lý A1.2 cố định vị trí $m$ và chỉ hoán vị các token *đứng trước*. Tìm hai chuỗi có cùng đa tập hợp token mà một lớp nhân quả cho đầu ra khác nhau ở token cuối.
4. **(Khó)** Thay mask nhân quả bằng mask cửa sổ trượt: $n \in [m-w, m]$. Đầu ra một lớp tại $m$ phụ thuộc vào gì? Xếp chồng $\ell$ lớp thì token $m$ có thể biết gì về thứ tự các token trong phạm vi $\ell w$?

Kata đi kèm: `kata_1_two_orders`. Lời giải: [Phần A](../loi-giai/a.md).
