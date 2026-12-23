# B2. Embedding học được

!!! abstract "Mục tiêu bài học"
    - Giải thích được vì sao bảng embedding học được mạnh hơn sinusoidal về khả năng biểu diễn nhưng yếu hơn về khả năng tổng quát hóa ra ngoài độ dài đã thấy.
    - Đo được một bảng embedding bất kỳ "tương đối" đến mức nào bằng phép chiếu lên không gian Toeplitz.

??? info "Ý chính cho người làm ứng dụng"
    - Vị trí chưa xuất hiện khi huấn luyện không được học gì, và mô hình không cảnh báo.
    - Trước khi triển khai BERT hay ViT, hãy so độ dài hoặc độ phân giải của dữ liệu thật với dữ liệu huấn luyện.
    - Danh sách kiểm tra có ở trang [Lỗi thường gặp](../ung-dung/05-loi-thuong-gap.md).

!!! predict "Dự đoán trước khi đọc"
    1. Huấn luyện một mô hình kiểu GPT-2 với bảng 1024 vị trí, nhưng mọi chuỗi huấn luyện chỉ dài 512. Vector ở vị trí 700 sẽ thế nào sau khi huấn luyện xong?
    2. Không hề ép buộc, liệu bảng học được có tự trở nên gần Toeplitz không? Điều gì trong dữ liệu quyết định việc này?

## 1. Mô hình

Bảng $E\in\mathbb{R}^{L_{\max}\times d}$ là tham số tự do, $x_n\leftarrow x_n+E_n$. BERT, GPT-2 và ViT gốc dùng cách này.

Về biểu diễn, đây là trường hợp tổng quát nhất của cách "cộng một vector vào mỗi vị trí": với $L\le L_{\max}$, sinusoidal chỉ là một điểm trong không gian tham số. Mọi ràng buộc của bài A2 đều biến mất, kể cả tính tương đối. Vaswani et al. (2017) so sánh hai cách trên dịch máy và thu được kết quả gần như nhau (25.7 so với 25.8 BLEU trên tập phát triển).

Khả năng biểu diễn bằng hoặc hơn, chất lượng ngang nhau trong khoảng độ dài đã thấy. Khác biệt nằm ở ngoài khoảng đó.

## 2. Vị trí chưa thấy

!!! theorem "Mệnh đề B2.1"
    Nếu mọi chuỗi huấn luyện có độ dài $\le L$ thì $\partial\mathcal{L}/\partial E_n = 0$ với mọi $n\ge L$ tại mọi bước huấn luyện.

??? proof "Chứng minh"
    Hàm mất mát trên một chuỗi độ dài $\ell\le L$ chỉ được tính từ $E_0,\dots,E_{\ell-1}$. Nó là hàm hằng theo $E_n$ với $n\ge L$ nên đạo hàm bằng 0. $\blacksquare$

Chứng minh một dòng, hậu quả lớn. $E_{700}$ trong câu dự đoán đầu tiên giữ nguyên giá trị khởi tạo ngẫu nhiên. Nếu có weight decay thì nó co dần về 0. Cả hai trường hợp đều **không mang thông tin** gì về vị trí 700. Mô hình không báo lỗi khi nhận một chuỗi dài 700: nó nhận một vector nhiễu và tiếp tục tính.

Vấn đề còn xuất hiện ở dạng nhẹ hơn ngay bên trong $L_{\max}$. Số lần $E_n$ được cập nhật tỉ lệ với xác suất một chuỗi có độ dài lớn hơn $n$. Dữ liệu có độ dài lệch về phía ngắn thì các vị trí cuối học kém hơn các vị trí đầu, dù vẫn có gradient.

Đối chiếu với các phương pháp khác: sinusoidal có công thức cho mọi $n$ nhưng $W_qW_k^\top$ chưa được kiểm tra ở đó (bài B1). Bias tương đối có clip hoặc bucket thì mọi khoảng cách lớn dùng chung tham số đã học (bài C1, C2).

## 3. Đo mức độ tương đối

Bảng $E$ học tự do. Muốn biết nó có tự học ra cấu trúc tương đối không, xét ma trận Gram $G = EE^\top$ và so nó với ma trận Toeplitz gần nhất.

!!! theorem "Định lý B2.2 (hình chiếu Toeplitz)"
    Trong các ma trận Toeplitz $T$, ma trận tối thiểu hóa $\lVert G-T\rVert_F$ là ma trận $\Pi(G)$ thu được bằng cách thay mỗi phần tử của $G$ bởi **trung bình đường chéo** chứa nó. Ngoài ra $\lVert G\rVert_F^2 = \lVert\Pi(G)\rVert_F^2+\lVert G-\Pi(G)\rVert_F^2$.

??? proof "Chứng minh"
    Gọi $B_t$ là ma trận có giá trị 1 trên đường chéo $m-n=t$ và 0 ở nơi khác. Các $B_t$ có giá đỡ rời nhau nên trực giao theo tích vô hướng Frobenius, và chúng sinh ra không gian Toeplitz. Hình chiếu vuông góc là

    $$
    \Pi(G) = \sum_t\frac{\langle G,B_t\rangle}{\langle B_t,B_t\rangle}B_t,
    $$

    trong đó hệ số chính là tổng các phần tử trên đường chéo $t$ chia cho số phần tử của nó. Hình chiếu vuông góc là điểm gần nhất, và đẳng thức cuối là định lý Pythagoras. $\blacksquare$

Từ đó định nghĩa một điểm số trong $[0,1]$ (sau khi trừ trung bình chung $\bar G$ để hằng số không làm điểm cao giả):

$$
\rho(E) = \frac{\lVert\Pi(G-\bar G)\rVert_F^2}{\lVert G-\bar G\rVert_F^2}.
$$

Sinusoidal có $\rho = 1$. Với một bảng ngẫu nhiên độc lập, phần lớn $\rho$ đến từ đường chéo chính, vì vậy cần tính thêm phiên bản bỏ đường chéo $\Delta = 0$ trước khi kết luận.

Cần cẩn thận khi diễn giải. $\rho$ cao cho thấy **các vector vị trí** có cấu trúc tương đối. Attention còn phụ thuộc $W_qW_k^\top$ (Định lý B1.4), nên $\rho = 1$ vẫn không đảm bảo logit thuần tương đối.

## 4. Nội suy khi đổi độ dài

Cách chữa phổ biến khi cần nhiều vị trí hơn là nội suy bảng: ViT được huấn luyện ở độ phân giải thấp rồi tinh chỉnh ở độ phân giải cao thường nội suy 2D bảng embedding của patch. Phép này giả định $E_n$ là hàm trơn theo $n$, điều không được đảm bảo, và nó đổi thang khoảng cách: hai patch từng cách nhau 1 đơn vị nay cách nhau $1/s$ đơn vị. Vì vậy thường phải tinh chỉnh lại. Bài [D4](../d-rope/04-keo-dai-ngu-canh.md) gặp lại đúng ý tưởng này, ở dạng phân tích được chính xác, dưới tên Position Interpolation.

## 5. Kiểm chứng bằng code

`test_B2_1_*` tính gradient bằng sai phân hữu hạn và xác nhận các hàng chưa thấy có gradient đúng bằng 0. `test_B2_2_*` kiểm tra phần dư vuông góc với mọi ma trận Toeplitz.

```python
import numpy as np
from pefound.absolute import relativity_score, sinusoidal

rng = np.random.default_rng(0)
s, r = sinusoidal(np.arange(64), 64), rng.normal(size=(64, 64))
print(relativity_score(s @ s.T), relativity_score(r @ r.T))
```

## 6. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Embedding học được linh hoạt hơn nên tốt hơn."** Linh hoạt hơn về biểu diễn. Phần linh hoạt đó cũng là phần không có gì ràng buộc ở vị trí chưa thấy.
    - **"Mô hình sẽ báo lỗi khi vượt độ dài."** Chỉ báo lỗi khi vượt $L_{\max}$ của bảng. Vượt độ dài *đã huấn luyện* mà chưa vượt bảng thì lỗi hoàn toàn im lặng.

## 7. Bài tập

1. **(Cơ bản)** Dữ liệu có độ dài phân bố hình học với trung bình 200. Tỉ lệ chuỗi chạm tới vị trí 1000 là bao nhiêu? So số lần cập nhật của $E_{1000}$ và $E_{10}$.
2. **(Trung bình)** Chứng minh bảng học được với $L_{\max}\le d$ có thể biểu diễn **mọi** ma trận Gram xác định dương $L_{\max}\times L_{\max}$, kể cả $e^{-|m-n|}$. Kết quả này liên hệ thế nào với Hệ quả A2.3?
3. **(Trung bình)** Mỗi chuỗi huấn luyện được gán một điểm bắt đầu ngẫu nhiên $o\in[0,L_{\max}-L]$ và dùng các vị trí $o,\dots,o+L-1$. Việc này sửa được vấn đề nào ở mục 2, và khuyến khích cấu trúc gì trong $E$?
4. **(Mở)** Tải bảng `wpe` của GPT-2, tính $\rho$ có và không có đường chéo chính, theo từng dải $\Delta$. Ghi dự đoán trước khi chạy.

Lời giải: [Phần B](../loi-giai/b.md).
