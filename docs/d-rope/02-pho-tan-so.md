# D2. Phổ tần số và chuyện suy giảm

!!! abstract "Mục tiêu bài học"
    - Bác bỏ được phát biểu "RoPE làm attention suy giảm theo khoảng cách" bằng hai định lý ngắn, và chỉ ra phần đúng của nó.
    - Đọc đúng cận Abel trong RoFormer: nó chặn đại lượng nào, và không nói gì về đại lượng nào.
    - Tính được bao nhiêu kênh "chưa quay hết một vòng" trong cửa sổ huấn luyện, con số làm nền cho bài D4.

??? info "Ý chính cho người làm ứng dụng"
    - RoPE không tự làm mô hình ưu tiên token gần. Mô hình có thể học để nhìn vào token ở khoảng cách bất kỳ.
    - Tăng `rope_theta` dành nhiều kênh hơn cho nội dung và khoảng cách xa, đổi lại còn ít kênh hơn cho vị trí ở gần.
    - Đây là tham số cố định theo lúc huấn luyện. Tự đổi nó khi suy luận mà không kiểm tra thường làm hỏng mô hình.

!!! predict "Dự đoán trước khi đọc"
    1. Lấy $q,k$ ngẫu nhiên từ phân phối chuẩn. Độ lệch chuẩn của logit RoPE ở $\Delta=1000$ so với ở $\Delta=0$: nhỏ hơn, bằng, hay lớn hơn?
    2. Một đầu attention RoPE có thể ưu tiên **đúng** token cách 600 vị trí, hơn mọi token gần hơn, không?

## 1. Hai định lý về suy giảm

!!! theorem "Định lý D2.1 (không suy giảm theo phân phối)"
    Nếu $q$ độc lập với $k$ và phân phối của $k$ bất biến với phép quay (chẳng hạn $\mathcal N(0,\sigma^2I)$), thì phân phối của logit $\langle R(m)q,R(n)k\rangle$ **như nhau với mọi** $\Delta$. Khi $k\sim\mathcal N(0,I)$, kỳ vọng là 0 và phương sai là $\mathbb E\lVert q\rVert^2$.

??? proof "Chứng minh"
    Logit bằng $q^\top R(m)^\top R(n)k = q^\top k'$ với $k' = R(n-m)k$. Vì $R(n-m)$ trực giao và độc lập với $k$, $k'$ có cùng phân phối với $k$ và vẫn độc lập với $q$. Vậy $q^\top k'$ có cùng phân phối với $q^\top k$. Với $k\sim\mathcal N(0,I)$ và $q$ cố định, $q^\top k\sim\mathcal N(0,\lVert q\rVert^2)$. $\blacksquare$

!!! theorem "Mệnh đề D2.2 (đạt cực đại ở khoảng cách bất kỳ)"
    Cho $q$ có thành phần khác 0 ở kênh $\theta_0 = 1$, và khoảng cách đích $\Delta_0$ bất kỳ. Với $k = R(\Delta_0)q$, logit theo $\Delta$ đạt cực đại **duy nhất** trên $\mathbb Z$ tại $\Delta_0$, với giá trị $\lVert q\rVert^2$.

??? proof "Chứng minh"
    Logit là $q^\top R(-\Delta)R(\Delta_0)q = q^\top R(\Delta_0-\Delta)q = \sum_k|\tilde q_k|^2\cos\big((\Delta_0-\Delta)\theta_k\big)\le\lVert q\rVert^2$. Dấu bằng đòi hỏi $\cos(\Delta_0-\Delta) = 1$ ở kênh $\theta_0=1$, tức $\Delta_0-\Delta\in2\pi\mathbb Z$. Vì $\Delta_0-\Delta$ nguyên và $\pi$ vô tỉ, chỉ có $\Delta = \Delta_0$. $\blacksquare$

Barbero et al. (2024) chứng minh các kết quả cùng nội dung và cho rằng sự suy giảm khó có thể là lý do chính khiến RoPE hữu ích.

![Logit RoPE theo khoảng cách trong ba trường hợp: k bằng q thì giảm, k ngẫu nhiên thì không có xu hướng, k bằng q quay 600 bước thì đạt đỉnh ở 600](../assets/d2-suy-giam.svg)

## 2. Phần đúng của phát biểu suy giảm

Khi $k = q$, mọi pha $\varphi_k = 0$ và logit là $\sum_k|\tilde q_k|^2\cos(\Delta\theta_k)$. Nếu biên độ đều nhau, đây chính là kernel sinusoidal của Định lý B1.2, giảm theo $\ln\Delta$. Vậy phát biểu chính xác là:

> RoPE làm giảm độ khớp theo khoảng cách **đối với các cặp $q,k$ đã thẳng hàng ở $\Delta=0$**.

Vì $W_q, W_k$ được học, mô hình tự quyết định pha $\varphi_k$, tức tự quyết định khoảng cách nào được ưu tiên. Suy giảm là một hành vi biểu diễn được, không phải một ràng buộc của kiến trúc.

### Cận Abel trong RoFormer

RoFormer có một mục về "long-term decay". Với $h_k = \tilde q_k\overline{\tilde k_k}$, $h_{d/2}:=0$ và $S_j(\Delta) = \sum_{k<j}e^{i\Delta\theta_k}$:

!!! theorem "Mệnh đề D2.3 (cận Abel)"
    $$
    |\text{logit}(\Delta)|\le\Big(\max_k|h_{k+1}-h_k|\Big)\sum_{k=0}^{d/2-1}|S_{k+1}(\Delta)| .
    $$

??? proof "Chứng minh"
    $e^{i\Delta\theta_k} = S_{k+1}-S_k$. Tổng từng phần (Abel) với $S_0=0$, $h_{d/2}=0$ cho

    $$
    \sum_kh_k(S_{k+1}-S_k) = -\sum_kS_{k+1}(h_{k+1}-h_k).
    $$

    Lấy mô-đun, dùng bất đẳng thức tam giác, và nhớ rằng phần thực không vượt mô-đun. $\blacksquare$

Bất đẳng thức đúng. Hình minh họa trong paper vẽ trung bình của $|S_j|$ theo $\Delta$, và đại lượng đó giảm. Ba điều cần thấy khi đọc:

- Đại lượng giảm là một **cận trên**, không phải logit. Cận trên giảm không kéo theo đại lượng bị chặn giảm.
- Thừa số $\max|h_{k+1}-h_k|$ phụ thuộc $q,k$. Với $k = R(\Delta_0)q$, thừa số này lớn, cận trở nên lỏng, và logit vẫn đạt $\lVert q\rVert^2$ ở $\Delta_0$.
- Cận chỉ dùng được theo nghĩa đã định khi $h_k$ biến thiên chậm theo $k$, một giả thiết về nội dung mà không có gì đảm bảo.

## 3. Vai trò của từng dải tần số

Kênh $k$ quay $\theta_k$ radian mỗi token. Trong cửa sổ huấn luyện dài $L$, nó quay

$$
r_k = \frac{L\theta_k}{2\pi}\ \text{ vòng}.
$$

- **Kênh nhanh** ($r_k\gg1$) đổi pha mạnh giữa hai token kề nhau. $\theta_0=1$ tương ứng $57.3^\circ$ mỗi token. Chúng phân biệt được $\Delta=1$ với $\Delta=2$, nhưng xét riêng thì gần như lặp lại sau vài token.
- **Kênh chậm** ($r_k<1$) gần như đứng yên trong toàn cửa sổ. Logit qua các kênh này xấp xỉ $q^\top k$ thuần nội dung. Barbero et al. cho thấy Gemma 7B dùng nhiều nhất chính các kênh tần số thấp, và đọc chúng như kênh mang ngữ nghĩa.

Số kênh chưa quay hết một vòng với $d=128$ (64 cặp kênh):

| base | $L$ | $r_k<1$ | $r_k>32$ |
|---:|---:|---:|---:|
| 10 000 | 2048 | 23 | 17 |
| 10 000 | 4096 | 18 | 21 |
| 500 000 | 8192 | 29 | 19 |
| 1 000 000 | 32768 | 24 | 24 |

Tăng base làm nhiều kênh chậm lại, tức dành nhiều kênh hơn cho nội dung và kéo dài vùng $\ln\Delta$ của kernel. Đổi lại còn ít kênh hơn để phân biệt vị trí ở gần. Không có base đúng cho mọi trường hợp; có một sự phân bổ ngân sách kênh.

## 4. Hồi quy

Hệ quả A2.3 áp dụng nguyên vẹn: với mọi $\varepsilon$ có $\Delta$ lớn tùy ý để $R(\Delta)$ gần $I$. RoPE không đảm bảo hai khoảng cách khác nhau luôn trông khác nhau trên toàn $\mathbb Z$. Trong thực tế điều này không gây vấn đề, vì kênh chậm nhất có chu kỳ $2\pi b^{1-2/d}$, lớn hơn cửa sổ ngữ cảnh, và nó phân biệt được mọi $\Delta$ trong nửa chu kỳ đầu.

## 5. Kiểm chứng bằng code

`test_D2_1_*` lấy 40 000 cặp ngẫu nhiên và so độ lệch chuẩn ở $\Delta = 0,10,1000$. `test_D2_2_*` dựng key cho $\Delta_0 = 3000$ và kiểm tra $\arg\max$ trên 5000 khoảng cách.

```python
import numpy as np
from pefound.absolute import geometric_frequencies
from pefound.rotary import rope, rope_logit

freqs = geometric_frequencies(128)
q = np.random.default_rng(0).normal(size=128)
k = rope(q[None], np.array([600]), freqs)[0]
print(np.argmax(rope_logit(q, k, np.arange(5000), freqs)))  # 600
```

## 6. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"RoPE suy giảm theo khoảng cách nên ưu tiên token gần."** Xem Định lý D2.1 và Mệnh đề D2.2.
    - **"Kênh tần số thấp vô dụng vì không phân biệt được vị trí."** Chính vì vậy chúng giữ được nội dung ổn định theo khoảng cách.
    - **"Base càng lớn càng tốt cho ngữ cảnh dài."** Base lớn lấy bớt kênh của phần vị trí gần.

## 7. Bài tập

1. **(Cơ bản)** Suy ra công thức số kênh có $r_k<1$ theo $b,L,d$. Kiểm tra với dòng thứ hai của bảng.
2. **(Trung bình)** Định lý D2.1 cần $k$ bất biến với phép quay. Cho một phân phối của $k$ có trung bình khác 0 để kỳ vọng logit phụ thuộc $\Delta$. Mô hình thật có thể dùng cách này để tạo ưu tiên khoảng cách không?
3. **(Trung bình)** Chọn $q$ chỉ có biên độ ở các kênh $r_k<1$. Tìm cận dưới của logit khi $k = q$ và $\Delta<L/4$.
4. **(Khó)** Đầu "nhìn token ngay trước" cần logit ở $\Delta=1$ vượt mọi $\Delta\neq1$ ít nhất $g$. Với $k = R(1)q$, dải tần nào đóng góp nhiều nhất vào khoảng cách giữa $\Delta=1$ và $\Delta=0,2$? Giải thích vì sao đầu kiểu này phải dùng kênh nhanh.

Kata đi kèm: `kata_8_key_for_distance`. Lời giải: [Phần D](../loi-giai/d.md).
