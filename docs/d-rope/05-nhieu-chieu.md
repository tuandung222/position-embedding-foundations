# D5. RoPE nhiều chiều

!!! abstract "Mục tiêu bài học"
    - Mở rộng Định lý D1.1 cho vị trí nhiều chiều và thấy rằng nghiệm tổng quát là **mỗi cặp kênh một vector tần số**.
    - Chứng minh được giới hạn của axial RoPE: bản đồ attention luôn tách biến theo trục.
    - Hiểu vì sao các phép quay không giao hoán (LieRE) đánh đổi tính tương đối lấy khả năng biểu diễn.

??? info "Ý chính cho người làm ứng dụng"
    - Ảnh cần hai tọa độ, video cần thêm thời gian. Trải thành một chiều sẽ làm mất quan hệ giữa các ô gần nhau.
    - Cách chia kênh theo trục đơn giản và phổ biến, nhưng khó mô tả quan hệ chéo trong một đầu attention.
    - Khi đổi độ phân giải lúc triển khai, hãy đánh giá lại trên đúng độ phân giải đó.

!!! predict "Dự đoán trước khi đọc"
    1. Ảnh có vị trí $(x,y)$. Axial RoPE dùng nửa số kênh cho $x$, nửa còn lại cho $y$. Có viết được một đầu attention nhìn **đúng hai** ô $(+4,+4)$ và $(-4,-4)$ không?
    2. Phép quay trong không gian 3 chiều trở lên nói chung không giao hoán. Điều đó tốt hay xấu cho position embedding?

## 1. Định lý tổng quát

Vị trí nay là $p\in\mathbb Z^N$ ($N=2$ cho ảnh, $N=3$ cho video). Yêu cầu giữ nguyên: $\langle R(p)q,R(r)k\rangle$ chỉ phụ thuộc $q,k$ và $p-r$, với $R(0)=I$.

!!! theorem "Định lý D5.1"
    Trong một cơ sở trực chuẩn thích hợp, $R(p)$ gồm các khối quay phẳng, khối $k$ quay góc $\langle\omega_k,p\rangle$ với một **vector tần số** $\omega_k\in\mathbb R^N$, cùng với một số tọa độ nhân với $\pm1$. Ngược lại, mọi lựa chọn $\{\omega_k\}$ đều thỏa yêu cầu.

??? proof "Chứng minh"
    Hai phép thế trong chứng minh D1.1 không dùng tới số chiều của vị trí, nên vẫn cho $R(p)$ trực giao và $R(p+r) = R(p)R(r)$.

    Đặt $Q_i = R(\epsilon_i)$ với $\epsilon_i$ là vector đơn vị thứ $i$. Phép cộng trong $\mathbb Z^N$ giao hoán nên $Q_iQ_j = R(\epsilon_i+\epsilon_j) = Q_jQ_i$. Họ ma trận trực giao giao hoán đưa được **đồng thời** về dạng chéo khối ([Định lý P1.2](../phu-luc/01-dang-chuan.md)). Trong khối $k$, $Q_i$ quay góc $\omega_{k,i}$, nên $R(p) = \prod_iQ_i^{p_i}$ quay góc $\sum_ip_i\omega_{k,i}$.

    Chiều ngược lại: $\langle\omega_k,p\rangle-\langle\omega_k,r\rangle = \langle\omega_k,p-r\rangle$. $\blacksquare$

Logit có dạng

$$
s(\Delta) = \sum_k|\tilde q_k||\tilde k_k|\cos\big(\langle\omega_k,\Delta\rangle+\varphi_k\big),
$$

tổng các **sóng phẳng**, mỗi kênh một hướng và một bước sóng. Thiết kế RoPE nhiều chiều là chọn một đám mây điểm $\{\omega_k\}$ trong $\mathbb R^N$.

## 2. Axial và mixed

**Axial RoPE** đặt mọi $\omega_k$ lên các trục: một nửa có dạng $(\theta,0)$, nửa kia $(0,\theta)$. Heo et al. (2024) dùng base 100 cho dạng này vì tọa độ ảnh nhỏ hơn nhiều so với độ dài văn bản.

!!! theorem "Mệnh đề D5.2 (axial tách biến)"
    Với axial RoPE 2D, $s(\Delta_x,\Delta_y) = f(\Delta_x)+g(\Delta_y)$. Do đó:

    1. $s(a,b)+s(a',b') = s(a,b')+s(a',b)$ với mọi $a,a',b,b'$.
    2. Khi mọi ô có cùng nội dung $k$, attention trên lưới chữ nhật là tích $\alpha_x(\Delta_x)\,\alpha_y(\Delta_y)$.

??? proof "Chứng minh"
    Kênh có $\omega_k = (\theta,0)$ chỉ đóng góp hàm của $\Delta_x$, kênh có $\omega_k = (0,\theta)$ chỉ đóng góp hàm của $\Delta_y$. Đẳng thức 1 suy ra bằng cách thay vào. Với 2, $e^{f+g} = e^fe^g$, và mẫu số $\sum_{x,y}e^{f(x)+g(y)} = \sum_xe^{f(x)}\sum_ye^{g(y)}$. $\blacksquare$

Trả lời dự đoán thứ nhất: **không**. Nếu hai ô $(4,4)$ và $(-4,-4)$ có logit $h$ thì tổng logit ở $(4,-4)$ và $(-4,4)$ cũng là $2h$, nên ít nhất một trong hai ô đó có logit không dưới $h$.

![Cùng một mục tiêu là hai ô (4,4) và (-4,-4): axial sinh thêm hai đỉnh ở (4,-4) và (-4,4), còn mixed thì không](../assets/d5-axial-mixed.svg)

**RoPE-Mixed** của Heo et al. để $\omega_k = (\theta_k^x,\theta_k^y)$ là tham số học được. Theo Định lý D5.1, đó là nghiệm tổng quát, còn axial là trường hợp riêng khi một thành phần bằng 0.

Mệnh đề D5.2 nói về một đầu attention với nội dung key đồng nhất. Với nội dung khác nhau giữa các ô, hoặc nhiều đầu và nhiều lớp, mô hình axial vẫn biểu diễn được các mẫu chéo. Đây là một ràng buộc cục bộ, không phải bất khả thi toàn cục.

## 3. M-RoPE

Qwen2-VL (Wang et al., 2024) gán cho mỗi token ba chỉ số $(t,h,w)$ và chia kênh thành ba nhóm, mỗi nhóm quay theo một chỉ số. Trong ngôn ngữ của Định lý D5.1: $\omega_k$ nằm trên ba trục của $\mathbb R^3$, tức axial 3D.

- **Văn bản** có $t=h=w=n$. Khi đó góc quay của kênh nào cũng là $\theta_kn$, nên M-RoPE trùng khớp với RoPE 1D. Đây là điều kiện tương thích ngược quan trọng khi khởi tạo từ một mô hình ngôn ngữ.
- **Ảnh** có $t$ không đổi, $h,w$ theo hàng và cột. **Video** tăng $t$ theo khung hình.
- Đoạn tiếp theo bắt đầu từ chỉ số lớn nhất của đoạn trước cộng 1. Một ảnh $24\times24$ có 576 token nhưng chỉ đẩy chỉ số lên khoảng 24, nhờ đó vị trí văn bản phía sau tăng chậm hơn.

Mệnh đề D5.2 áp dụng cho ảnh trong M-RoPE. Ngoài ra, cách chia kênh vào ba nhóm quyết định mỗi trục nhận dải tần nào (bài tập 3).

## 4. Phép quay không giao hoán

LieRE (Ostmeier et al., 2024) dùng $R(p) = \exp\big(\sum_ip_iA_i\big)$ với $A_i$ phản đối xứng, học được. Mỗi $R(p)$ trực giao. Tính tương đối thì phụ thuộc vào các $A_i$.

!!! theorem "Mệnh đề D5.3"
    $R(p) = \exp(\sum_ip_iA_i)$, $p\in\mathbb R^N$, cho logit thuần tương đối khi và chỉ khi $A_iA_j = A_jA_i$ với mọi $i,j$.

??? proof "Chứng minh"
    Nếu các $A_i$ giao hoán thì $\exp(X+Y) = \exp(X)\exp(Y)$ với $X,Y$ là tổ hợp của chúng, nên $R(p)^\top R(r) = R(r-p)$.

    Ngược lại, nếu thuần tương đối thì như ở Định lý D5.1, $R(p+r) = R(p)R(r) = R(r)R(p)$. Lấy $p = t\epsilon_i$, $r = u\epsilon_j$: $e^{tA_i}e^{uA_j} = e^{uA_j}e^{tA_i}$ với mọi $t,u$. Đạo hàm theo $t$ rồi theo $u$ tại 0 cho $A_iA_j = A_jA_i$. $\blacksquare$

Vậy trong lớp này, "thuần tương đối" và "khối lớn hơn $2\times2$ thực sự" loại trừ nhau. Nhóm tác giả LieRE biết điều đó: paper dùng đẳng thức chính xác cho khối $2\times2$, dùng quan hệ gần đúng cho khối lớn, và nghiên cứu sự đánh đổi. Câu hỏi "giao hoán tốt hay xấu" vì vậy là câu hỏi thực nghiệm: tính tương đối là một thiên kiến quy nạp, có thể đáng hoặc không đáng đổi lấy khả năng biểu diễn.

## 5. Kiểm chứng bằng code

`test_D5_2_*` đo phần tương tác $s(a,b)-s(0,b)-s(a,0)+s(0,0)$: bằng 0 tới sai số làm tròn với axial, khác 0 rõ rệt với mixed. `test_D5_3_*` lấy hai ma trận phản đối xứng ngẫu nhiên và cho thấy logit đổi khi dịch cả hai vị trí.

## 6. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Axial RoPE là cách tự nhiên duy nhất cho ảnh."** Nó là trường hợp đặc biệt nhất: mọi vector tần số nằm trên trục.
    - **"M-RoPE dùng công thức mới."** Công thức là RoPE. Cái mới là cách gán chỉ số cho từng loại token.
    - **"Nhóm quay càng lớn càng tốt."** Mệnh đề D5.3 cho biết cái giá.

## 7. Bài tập

1. **(Cơ bản)** Kiểm tra rằng axial 2D với $x=y=n$ không trùng RoPE 1D có cùng số kênh. Điều kiện nào trong M-RoPE làm cho hai cái trùng nhau?
2. **(Trung bình)** Chọn $\{\omega_k\}$ để kernel $\sum_k\cos\langle\omega_k,\Delta\rangle$ xấp xỉ **đẳng hướng**, tức chỉ phụ thuộc $\lVert\Delta\rVert$. Cần bao nhiêu hướng cho mỗi độ lớn?
3. **(Trung bình)** Có 64 cặp kênh với tần số giảm dần. So sánh hai cách chia cho ba trục: (i) ba khối liên tiếp, (ii) xen kẽ theo $k\bmod3$. Trục nào thiệt ở cách (i), và thiệt cái gì?
4. **(Khó)** Chứng minh Mệnh đề D5.2 cho $N$ trục, và đếm số bậc tự do của một bản đồ attention đồng nhất nội dung trên lưới $n^N$ với axial so với trường hợp tổng quát.

Kata đi kèm: `kata_10_diagonal_frequencies`. Lời giải: [Phần D](../loi-giai/d.md).
