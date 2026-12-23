# A2. Tính tương đối và không gian thiết kế

!!! abstract "Mục tiêu bài học"
    - Phát biểu được yêu cầu "chỉ phụ thuộc vị trí tương đối" dưới dạng toán học và nhận ra nó tương đương với ma trận Toeplitz.
    - Từ duy nhất yêu cầu đó, **suy ra** dạng sin/cos của position embedding, thay vì chấp nhận nó như một mẹo.
    - Hiểu vì sao embedding hữu hạn chiều không thể cho độ tương tự giảm mãi về 0.
    - Dùng khung song affine để đặt mọi phương pháp trong khóa học vào cùng một bảng.

??? info "Ý chính cho người làm ứng dụng"
    - Vị trí tương đối là một giả định: chỉ khoảng cách có ý nghĩa, còn đứng thứ mấy thì không.
    - Giả định này hợp với văn bản dài và chuỗi thời gian. Nó bỏ mất thông tin khi vị trí tuyệt đối quan trọng, chẳng hạn biểu mẫu cố định hoặc các cột của bảng.

!!! predict "Dự đoán trước khi đọc"
    1. Tìm một họ vector $e(0), e(1), e(2), \dots \in \mathbb{R}^d$ sao cho $\langle e(m), e(n)\rangle$ chỉ phụ thuộc $m-n$. Có bao nhiêu họ như vậy?
    2. Có thể chọn $e$ hữu hạn chiều để $\langle e(m), e(n)\rangle = e^{-|m-n|}$ với **mọi** số nguyên $m, n$ không?

## 1. Yêu cầu tương đối

Gọi $s(q, k; m, n)$ là logit giữa query có nội dung $q$ ở vị trí $m$ và key có nội dung $k$ ở vị trí $n$. Logit **thuần tương đối** (hay bất biến tịnh tiến) nếu

$$
s(q,k;\,m+t,\,n+t) = s(q,k;\,m,\,n)\qquad \forall t,
$$

tức là $s$ chỉ phụ thuộc $q$, $k$ và $\Delta = m - n$. Với $q,k$ cố định, ma trận $[s]_{mn}$ khi đó có giá trị bằng nhau trên mỗi đường chéo: đó là ma trận **Toeplitz**.

Lý do muốn có tính chất này: quan hệ "tính từ đứng ngay trước danh từ" không nên phải học lại cho từng vị trí tuyệt đối. Đây là một giả định về dữ liệu, không phải chân lý. Khi vị trí tuyệt đối có ý nghĩa (đầu văn bản, ô đầu tiên của bảng), giả định này bỏ mất thông tin.

## 2. Suy ra sin và cos từ yêu cầu

Xét cách đơn giản nhất: mỗi vị trí có một vector $e(n) \in \mathbb{R}^d$, và ta muốn tích vô hướng $\langle e(m), e(n)\rangle = f(m-n)$. Yêu cầu này mạnh hơn vẻ ngoài của nó.

!!! theorem "Định lý A2.1 (cấu trúc của embedding bất biến tịnh tiến)"
    Cho $e: \mathbb{Z}\to\mathbb{R}^d$ thỏa $\langle e(m), e(n)\rangle = f(m-n)$ với mọi $m, n$. Khi đó tồn tại ma trận trực giao $Q$ sao cho $e(n) = Q^n e(0)$ với mọi $n$.

??? tip "Gợi ý"
    Thử định nghĩa $T$ bằng $Te(n) = e(n+1)$ rồi mở rộng tuyến tính. Trở ngại là các $e(n)$ phụ thuộc tuyến tính, nên phải chứng minh $T$ được định nghĩa tốt. Tính $\big\lVert\sum_n c_n e(n+1)\big\rVert^2$.

??? proof "Chứng minh"
    Gọi $V = \mathrm{span}\{e(n)\}$. Với mọi tổ hợp hữu hạn:

    $$
    \Big\lVert \sum_n c_n e(n+1)\Big\rVert^2 = \sum_{n,n'} c_nc_{n'} f(n-n') = \Big\lVert \sum_n c_n e(n)\Big\rVert^2. \tag{1}
    $$

    Nếu hai tổ hợp cho cùng một vector thì hiệu của chúng có chuẩn 0, và theo (1) hiệu của hai ảnh cũng có chuẩn 0. Vậy $T\big(\sum c_ne(n)\big) := \sum c_n e(n+1)$ được định nghĩa tốt trên $V$, tuyến tính, và bảo toàn chuẩn. Bảo toàn chuẩn trên không gian hữu hạn chiều nên $T: V\to V$ là song ánh trực giao.

    Đặt $Q = T$ trên $V$ và $Q = I$ trên $V^\perp$. Khi đó $Q$ trực giao và $e(n+1) = Qe(n)$, suy ra $e(n) = Q^ne(0)$ với mọi $n\in\mathbb{Z}$. $\blacksquare$

Chứng minh chỉ dùng một ý: **khoảng cách và góc giữa các vector không đổi khi dịch vị trí, nên phép dịch là một phép quay (hoặc phản xạ)**. Bước tiếp theo là hỏi phép trực giao trông như thế nào.

!!! theorem "Định lý A2.2 (dạng sin/cos)"
    Với $e$ như trên, tồn tại một cơ sở trực chuẩn trong đó các tọa độ của $e(n)$ gồm các cặp

    $$
    \big(a_k\cos(n\theta_k+\varphi_k),\; a_k\sin(n\theta_k+\varphi_k)\big),
    $$

    cùng với một số tọa độ hằng $c$ và tọa độ đổi dấu $c'(-1)^n$. Suy ra

    $$
    f(\Delta) = c_0^2 + c_1^2(-1)^\Delta + \sum_k a_k^2\cos(\Delta\theta_k).
    $$

??? proof "Chứng minh"
    Theo [Định lý P1.1](../phu-luc/01-dang-chuan.md), mọi ma trận trực giao thực viết được là $Q = B\,\mathrm{diag}(R(\theta_1),\dots,R(\theta_r),\pm1,\dots,\pm1)\,B^\top$ với $B$ trực giao và $R(\theta)$ là phép quay phẳng. Trong cơ sở $B$, $Q^n$ gồm các khối $R(n\theta_k)$ và các số $(\pm1)^n$. Viết phần của $e(0)$ trong khối $k$ là $a_k(\cos\varphi_k, \sin\varphi_k)$ thì phần của $e(n)$ là $a_k(\cos(n\theta_k+\varphi_k), \sin(n\theta_k+\varphi_k))$. Lấy tích vô hướng và dùng $\cos\alpha\cos\beta+\sin\alpha\sin\beta = \cos(\alpha-\beta)$, ta được công thức của $f$. $\blacksquare$

Vậy sin/cos là **hệ quả bắt buộc** của ba điều: cộng một vector vào mỗi vị trí, hữu hạn chiều, và tích vô hướng chỉ phụ thuộc khoảng cách. Phần còn được tự do chọn là các tần số $\theta_k$, biên độ $a_k$ và cơ sở. Bài [B1](../b-tuyet-doi/01-sinusoidal.md) nghiên cứu lựa chọn tần số của Vaswani et al.

## 3. Giới hạn của hữu hạn chiều

!!! theorem "Hệ quả A2.3 (không thể suy giảm mãi)"
    Nếu $e \ne 0$ thỏa giả thiết của Định lý A2.1 thì $f(\Delta)\not\to 0$ khi $\Delta\to\infty$. Mạnh hơn: với mọi $\varepsilon > 0$ có vô số $\Delta$ thỏa $f(\Delta) > f(0) - \varepsilon$.

??? tip "Gợi ý"
    Tập các ma trận trực giao $O(d)$ là compact. Dãy $Q, Q^2, Q^3,\dots$ phải có dãy con hội tụ.

??? proof "Chứng minh"
    $O(d)$ compact nên có dãy con $Q^{n_1}, Q^{n_2},\dots$ hội tụ, do đó $\lVert Q^{n_j}-Q^{n_i}\rVert \to 0$ khi $i,j\to\infty$. Vì $Q^{n_i}$ trực giao, $\lVert Q^{n_j-n_i} - I\rVert = \lVert Q^{n_j}-Q^{n_i}\rVert$. Chọn được $\Delta = n_j-n_i$ lớn tùy ý sao cho $Q^\Delta$ gần $I$ tùy ý, và khi đó $f(\Delta) = \langle Q^\Delta e(0), e(0)\rangle \to \lVert e(0)\rVert^2 = f(0) > 0$. $\blacksquare$

Trả lời câu dự đoán thứ hai: **không**. $e^{-|\Delta|}$ là kernel xác định dương, nhưng để biểu diễn nó trên toàn bộ $\mathbb{Z}$ cần vô hạn chiều. Trên một đoạn độ dài $L \le d$ thì làm được, vì ma trận Gram $L\times L$ xác định dương nào cũng phân tích được thành $EE^\top$.

Hệ quả thiết kế: nếu muốn attention **thật sự** suy giảm theo khoảng cách ở mọi độ dài, không thể lấy điều đó từ tích vô hướng của embedding hữu hạn chiều. Phải cộng thẳng một bias vào logit, như T5, ALiBi và KERPLE làm ở phần C.

## 4. Khung song affine

Có ba chỗ để đưa vị trí vào một lớp attention:

1. **Cộng vào embedding đầu vào**: $x_n \leftarrow x_n + e(n)$ (sinusoidal, học được).
2. **Cộng vào logit**: $s = q^\top k + b(\Delta)$ (T5, ALiBi, KERPLE), hoặc $s = q^\top k + q^\top a(\Delta)$ (Shaw).
3. **Biến đổi query và key**: $s = (R_mq)^\top(R_nk)$ (RoPE, xPos).

Với $m, n$ cố định, các công thức loại 2 và 3 đều **affine theo $q$ và affine theo $k$**. Lớp hàm đó có một dạng chung.

!!! theorem "Mệnh đề A2.4 (dạng chuẩn song affine)"
    Mọi logit affine theo $q$, affine theo $k$ và bất biến tịnh tiến viết được **duy nhất** dưới dạng

    $$
    s(q,k;\Delta) = q^\top A(\Delta)\,k \;+\; b(\Delta)^\top q \;+\; c(\Delta)^\top k \;+\; d(\Delta).
    $$

??? proof "Chứng minh"
    Cố định $m,n$. Đặt $d = s(0,0)$, $b^\top q = s(q,0)-d$, $c^\top k = s(0,k)-d$. Phần còn lại $s(q,k)-b^\top q-c^\top k-d$ tuyến tính theo từng biến và bằng 0 khi một biến bằng 0, nên có dạng $q^\top Ak$. Các hệ số được xác định bởi giá trị của $s$ nên là duy nhất. Vì $s$ chỉ phụ thuộc $m, n$ qua $\Delta$, các hệ số cũng vậy. $\blacksquare$

Bốn số hạng có ý nghĩa riêng:

| Số hạng | Đọc là | Ví dụ |
|---|---|---|
| $q^\top A(\Delta) k$ | nội dung khớp nội dung, có thể đổi theo khoảng cách | "đại từ tìm danh từ" |
| $b(\Delta)^\top q$ | query tự chọn khoảng cách muốn nhìn | "tính từ nhìn token kế tiếp" |
| $c(\Delta)^\top k$ | key tự quảng bá, bất kể ai hỏi | "dấu chấm câu luôn đáng chú ý" |
| $d(\Delta)$ | ưu tiên khoảng cách, bất kể nội dung | "gần thì quan trọng hơn" |

Và đây là vị trí của các phương pháp sẽ học:

| Phương pháp | $A(\Delta)$ | $b(\Delta)$ | $c(\Delta)$ | $d(\Delta)$ | Bài |
|---|---|---|---|---|---|
| Shaw et al. | $I$ | $a_\Delta$ (bảng, có clip) | 0 | 0 | C1 |
| Transformer-XL | $I$ | $W_{k,R}R_\Delta$ | $u$ | $v^\top W_{k,R}R_\Delta$ | C1 |
| T5 | $I$ | 0 | 0 | bảng theo bucket | C2 |
| ALiBi | $I$ | 0 | 0 | $-m\lvert\Delta\rvert$ | C3 |
| KERPLE | $I$ | 0 | 0 | $-r_1\log(1+r_2\lvert\Delta\rvert)$ hoặc $-r_1\lvert\Delta\rvert^{r_2}$ | C3 |
| RoPE | phép quay $R(\Delta)$ | 0 | 0 | 0 | D1 |
| xPos | quay và co giãn | 0 | 0 | 0 | D3 |

Bảng này cho thấy RoPE và họ bias nằm ở **hai góc khác nhau** của không gian thiết kế: RoPE chỉ chỉnh $A$, bias chỉ chỉnh $d$. Mỗi bên làm được những điều bên kia không làm được trong một lớp, và chúng có thể dùng cùng nhau. Sinusoidal không nằm trong bảng vì sau khi qua $W_q, W_k$ nó thường **không** thuần tương đối; bài B1 chỉ ra chính xác khi nào thì có.

## 5. Cosine, tích vô hướng và Euclid

Bài này đo độ khớp bằng tích vô hướng. Khoảng cách Euclid có cho kết quả khác không? Câu trả lời khác nhau giữa vector vị trí và cặp query, key.

**Vector vị trí: ba cách đo tương đương.** Khi $\langle e(m),e(n)\rangle = f(m-n)$, mọi $e(n)$ có cùng độ dài $\sqrt{f(0)}$ (Bài tập 1), nên

$$
\lVert e(m)-e(n)\rVert^2 = 2f(0)-2f(m-n), \qquad \cos\big(e(m),e(n)\big) = \frac{f(m-n)}{f(0)} .
$$

Biết một đại lượng là suy ra được hai đại lượng còn lại.

**Query và key: ba cách đo khác nhau.** Độ dài của $q$ và $k$ không bị ràng buộc. Khai triển bình phương:

$$
-\tfrac12\lVert q-k\rVert^2 = q^\top k-\tfrac12\lVert q\rVert^2-\tfrac12\lVert k\rVert^2 .
$$

Số hạng $\lVert q\rVert^2$ giống nhau trên cả hàng nên biến mất qua softmax. Số hạng $\lVert k\rVert^2$ ở lại và trừ điểm các key dài. Vậy attention theo Euclid là attention theo tích vô hướng cộng một bias phụ thuộc độ dài của key. Nó nằm ngoài khung song affine vì có số hạng bậc hai theo $k$. Còn cosine bỏ hẳn độ dài của cả $q$ lẫn $k$, nên query không thể tự làm attention sắc hơn bằng cách dài ra.

Ba lý do hay được nêu để chọn cosine hoặc tích vô hướng cần nói lại cho đúng:

- **"Euclid không tính nhanh được bằng phép nhân ma trận."** Theo khai triển trên, chỉ cần $QK^\top$ và hai vector độ dài. Chi phí thêm rất nhỏ.
- **"Cosine tránh được hiện tượng các khoảng cách dồn lại ở chiều cao."** Cosine giữa hai vector chuẩn ngẫu nhiên cũng dồn về 0, với độ lệch chuẩn $1/\sqrt d$. Trên vector đã chuẩn hóa, cosine và Euclid cho cùng thứ hạng. Lợi ích của cosine là bỏ qua độ dài, có ích khi độ dài là nhiễu.
- **"Có LayerNorm thì tích vô hướng chính là cosine."** LayerNorm đưa các vector về cùng độ dài trước khi nhân hệ số học được. Sau hệ số đó và $W_q, W_k$, độ dài của $q$ và $k$ lại khác nhau.

| $d$ | Euclid: độ lệch chuẩn chia trung bình | Cosine: độ lệch chuẩn |
|---:|---:|---:|
| 3 | 0.42 | 0.58 |
| 30 | 0.13 | 0.18 |
| 1000 | 0.02 | 0.03 |

Bảng đo trên 20 000 cặp vector độc lập lấy từ $\mathcal N(0,I)$.

Cũng cần phân biệt $\cos(\Delta\theta_k)$ trong Định lý A2.2 với độ tương tự cosine. Cái đầu đến từ góc quay của một cặp kênh. Độ tương tự cosine giữa hai vector vị trí là trung bình có trọng số của các $\cos(\Delta\theta_k)$ đó, cùng phần hằng và phần đổi dấu nếu có, vì mỗi cặp kênh quay một góc riêng.

## 6. Kiểm chứng bằng code

`test_A2_1_*` dựng embedding từ một ma trận trực giao ngẫu nhiên, xác nhận Gram là Toeplitz, rồi đi ngược lại: chỉ từ bảng embedding khôi phục được $Q$. `test_A2_3_*` quét $\Delta$ đến 200 000 và thấy $f$ quay lại trên 99.9% giá trị $f(0)$. Các test `test_do_do_*` kiểm tra mục 5: đẳng thức khoảng cách, attention theo Euclid, số liệu trong bảng và độ dài của query sau LayerNorm.

## 7. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Chọn sin/cos vì nó mượt và bị chặn."** Rất nhiều hàm mượt và bị chặn. Lý do mạnh hơn là Định lý A2.2: không còn lựa chọn nào khác nếu muốn tích vô hướng chỉ phụ thuộc khoảng cách.
    - **"Vị trí tương đối luôn tốt hơn tuyệt đối."** Đây là giả định về dữ liệu. Tác vụ cần biết "token thứ nhất" sẽ thiệt nếu mô hình thuần tương đối và không có mốc nào khác.
    - **"Toeplitz nghĩa là suy giảm theo khoảng cách."** Toeplitz chỉ nói giá trị phụ thuộc $\Delta$, không nói phụ thuộc thế nào.

## 8. Bài tập

1. **(Cơ bản)** Chứng minh $\lVert e(n)\rVert$ là hằng số theo $n$ nếu $\langle e(m),e(n)\rangle = f(m-n)$. Suy ra $|f(\Delta)| \le f(0)$.
2. **(Cơ bản)** Với $d = 1$, liệt kê mọi embedding bất biến tịnh tiến.
3. **(Trung bình)** Định lý A2.1 cần đẳng thức với *mọi* $m,n\in\mathbb{Z}$. Cho $L\le d$, chỉ ra một họ $e(0..L-1)$ có $f(\Delta) = \mathbb 1[\Delta=0]$, và giải thích vì sao nó không mâu thuẫn với Hệ quả A2.3.
4. **(Trung bình)** Đặt Shaw et al. và RoPE cạnh nhau trong khung song affine. Với $q$ và $k$ ngẫu nhiên độc lập có trung bình 0, số hạng vị trí nào vẫn ảnh hưởng tới logit khi $k = 0$?
5. **(Khó)** Giả sử chỉ cần $\langle e(m), e(n)\rangle = f(m-n)$ với $0\le m,n<L$ và $L > d$. Định lý A2.1 còn đúng không? Chỉ ra bước nào của chứng minh cần sửa.

Kata đi kèm: `kata_2_recover_shift`. Lời giải: [Phần A](../loi-giai/a.md).
