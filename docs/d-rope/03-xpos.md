# D3. xPos

!!! abstract "Mục tiêu bài học"
    - Nhận ra xPos là nghiệm $M = \zeta R(\theta)$ trong Định lý D1.2.
    - Phân biệt được hai thứ thường bị gộp làm một: **logit** suy giảm về 0 và **attention** suy giảm về 0.

??? info "Ý chính cho người làm ứng dụng"
    - xPos thêm hệ số giảm theo khoảng cách vào RoPE, và được thiết kế cho mô hình đọc từ trái sang phải.
    - Điểm khớp giảm về 0 không có nghĩa là token xa bị loại. Rất nhiều token xa cộng lại vẫn chiếm phần lớn trọng số.

!!! predict "Dự đoán trước khi đọc"
    xPos nhân logit với một hệ số giảm theo cấp số mũ của khoảng cách. ALiBi trừ khỏi logit một lượng tăng tuyến tính theo khoảng cách. Khi $L\to\infty$, hai cách có cùng khiến token xa mất hết ảnh hưởng không?

## 1. Mô hình

Sun et al. (2022) nhân query ở vị trí $m$ với $\zeta_k^{m}$ và key ở vị trí $n$ với $\zeta_k^{-n}$ trên cặp kênh $k$, sau khi quay:

$$
\zeta_k = \frac{2k/d+\gamma}{1+\gamma}\in(0,1).
$$

Kênh nhanh ($k$ nhỏ) có $\zeta_k$ nhỏ nên suy giảm mạnh, kênh chậm gần như giữ nguyên. Trong cài đặt torchscale của nhóm tác giả, $\gamma=0.4$ và số mũ được chia cho 512, tức hệ số thật là $\zeta_k^{\Delta/512}$.

!!! theorem "Mệnh đề D3.1"
    $$
    \text{logit}(\Delta) = \sum_k\zeta_k^{\Delta}\,|\tilde q_k||\tilde k_k|\cos(\Delta\theta_k+\varphi_k).
    $$

    Đây là trường hợp $M = \mathrm{diag}\big(\zeta_kR(-\theta_k)\big)$ của Định lý D1.2.

??? proof "Chứng minh"
    Hệ số ở query và key nhân với nhau: $\zeta_k^m\zeta_k^{-n} = \zeta_k^{\Delta}$. Phần quay cho $e^{i\Delta\theta_k}$ như bài D1. Dấu trừ trong $R(-\theta_k)$ là do $\langle R(m)q,R(n)k\rangle = q^\top R(n-m)k = q^\top R(-\theta)^{\Delta}k$. $\blacksquare$

**Lý do suy giảm kênh nhanh.** Ở khoảng cách lớn, pha $\Delta\theta_k$ của kênh nhanh quay rất nhiều vòng, nên $\cos(\Delta\theta_k+\varphi_k)$ dao động như nhiễu. xPos tắt dần phần nhiễu này và giữ lại phần biến thiên chậm.

**Giới hạn một chiều.** Theo Hệ quả D1.3, $\zeta<1$ khiến $\zeta^\Delta\to\infty$ khi $\Delta\to-\infty$. xPos hợp với attention nhân quả. Paper cũng nói rõ họ tập trung vào mô hình ngôn ngữ nhân quả, và trường hợp hai chiều cần xử lý thêm.

## 2. Logit về 0 khác attention về 0

!!! theorem "Mệnh đề D3.2"
    Với $q$ và chuỗi key bị chặn, logit xPos thỏa $s(\Delta)\to0$ khi $\Delta\to\infty$. Do đó với mọi $D$ cố định, khối lượng attention $T_D(L)\to1$ khi $L\to\infty$.

??? proof "Chứng minh"
    $|s(\Delta)|\le\max_k\zeta_k^{\Delta}\cdot\lVert q\rVert\sup\lVert k\rVert\to0$ vì mọi $\zeta_k<1$. Trọng số chưa chuẩn hóa $e^{s(\Delta)}\to1$, nên $\sum_\Delta e^{s(\Delta)}$ phân kỳ. Áp dụng phần 2 của Định lý C3.1, với logit nội dung bị chặn và $b=0$. $\blacksquare$

Softmax biến logit 0 thành trọng số $e^0 = 1$, không phải thành 0. xPos đưa token xa về trạng thái **trung tính**: đóng góp đều, không phân biệt nội dung. ALiBi đưa chúng về trạng thái **bị loại**: trọng số $e^{-\mu\Delta}$.

| | logit khi $\Delta\to\infty$ | trọng số chưa chuẩn hóa | khả tổng |
|---|---|---|---|
| RoPE | dao động, bị chặn | bị chặn dưới bởi hằng số dương | không |
| xPos | $\to0$ | $\to1$ | không |
| ALiBi | $\to-\infty$ | $\to0$ | có |

**Khi nào giới hạn này có ý nghĩa thực tế.** Token gần có logit lớn nhất $s_{\max}$ thì có trọng số $e^{s_{\max}}$, nên cần cỡ $e^{s_{\max}}$ token xa mới lấn át được. Với $s_{\max}=4$ đó là khoảng 55 token xa cho mỗi token gần như vậy. Với $s_{\max}=36$ thì không ngữ cảnh nào trên thực tế đủ dài. Đọc định lý tiệm cận phải luôn đi kèm phép ước lượng này. Bản đầu của test cho mệnh đề này trong repo đã sai đúng ở chỗ đó: logit chọn quá lớn nên không thấy hiệu ứng ở 400 000 token.

## 3. Kiểm chứng bằng code

`test_D3_1_*` so công thức với cách nhân trực tiếp vào $q$ và $k$. `test_D3_2_*` dùng $s_{\max}=4$ và thấy khối lượng ở $\Delta\ge5000$ vượt 95% khi $L=400\,000$.

## 4. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"xPos là RoPE cộng ALiBi."** xPos nhân, ALiBi cộng. Hai phép này ở hai ô khác nhau của khung song affine: $A(\Delta)$ và $d(\Delta)$.
    - **"Logit nhỏ nghĩa là không được chú ý."** Attention chỉ phụ thuộc **chênh lệch** logit trong cùng một hàng.

## 5. Bài tập

1. **(Cơ bản)** Với $\gamma=0.4$, $d=64$, số mũ chia 512, tính hệ số suy giảm của kênh nhanh nhất và chậm nhất ở $\Delta=2048$.
2. **(Trung bình)** Giả sử mọi logit nội dung đều âm. xPos làm trọng số của token xa tăng hay giảm so với RoPE? Rút ra nhận xét về việc gọi xPos là "suy giảm".
3. **(Khó)** Đề xuất một nghiệm của Định lý D1.2 với $M$ chứa khối Jordan $\begin{pmatrix}1&1\\0&1\end{pmatrix}$. Logit phụ thuộc $\Delta$ thế nào? Liên hệ với số hạng $d(\Delta)$ của ALiBi.

Lời giải: [Phần D](../loi-giai/d.md).
