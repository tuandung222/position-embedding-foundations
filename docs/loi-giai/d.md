# Lời giải phần D

## Bài D1

??? success "1. Chứng minh ngắn"
    (\*) với mọi $q,k$ nghĩa là $R(m)^\top R(n) = G(m-n)$. Cho $m=n$: $R(m)^\top R(m) = G(0) = R(0)^\top R(0) = I$. Cho $n=m+s$: $R(m)^\top R(m+s) = G(-s) = R(0)^\top R(s) = R(s)$, nên $R(m+s) = R(m)R(s)$. Vậy $R(m) = R(1)^m$ với $R(1)$ trực giao, đưa về khối quay bằng P1.1.

??? success "2. Bỏ chuẩn hóa ở vị trí 0"
    Đặt $C=R(0)$ và $R'(m) = R(m)C^{-1}$. Thay $q\to C^{-1}q$, $k\to C^{-1}k$ thấy $R'$ thỏa (\*) và $R'(0)=I$. Vậy $R(m) = Q^mC$. $C$ được hấp thụ vào $W_q$ và $W_k$, không có gì mới.

??? success "3. Vị trí thực"
    $R:\mathbb R\to O(d)$ là đồng cấu liên tục, tức nhóm một tham số, nên $R(m) = e^{mA}$. Đạo hàm $R(m)^\top R(m)=I$ tại 0: $A^\top+A=0$.

    $\det R(m)$ liên tục, nhận giá trị $\pm1$ và bằng 1 tại 0, nên luôn bằng 1. Một tọa độ $(-1)^m$ đứng riêng không tồn tại nữa, vì $(-1)^m$ không mở rộng liên tục được trong $\mathbb R$. Hai tọa độ như vậy ghép lại thành phép quay với $\theta=\pi$ thì được.

??? success "4. Chỉ đúng khi q = k"
    Không có họ không trực giao. Cho $m=n$: $\lVert R(m)q\rVert^2$ không phụ thuộc $m$, nên bằng $\lVert R(0)q\rVert^2 = \lVert q\rVert^2$ với mọi $q$. Ma trận bảo toàn chuẩn là ma trận trực giao.

    Điều kiện yếu này chỉ ràng buộc phần **đối xứng** của $R(m)^\top R(n)$, nên không suy ra ngay được tính đồng cấu như trong Định lý D1.1.

??? success "5. Ánh xạ phi tuyến"
    Vẫn đúng. Cho $m=n$: $\langle R(m)q,R(m)k\rangle = \langle R(0)q,R(0)k\rangle = \langle q,k\rangle$ với mọi $q,k$. Ánh xạ bảo toàn **tích vô hướng** tự động tuyến tính: khai triển

    $$
    \lVert R(aq+bk)-aR(q)-bR(k)\rVert^2
    $$

    thành các tích vô hướng, thay mỗi tích bằng tích của nghịch ảnh, được $\lVert(aq+bk)-aq-bk\rVert^2=0$. Sau đó dùng Định lý D1.1. Tính tuyến tính của RoPE là hệ quả, không phải giả thiết.

## Bài D2

??? success "1. Số kênh chưa hết một vòng"
    $r_k<1\iff b^{-2k/d}<2\pi/L\iff k>\dfrac d2\cdot\dfrac{\ln(L/2\pi)}{\ln b}$. Với $b=10^4$, $L=4096$, $d=128$: $k>64\cdot6.48/9.21 = 45.03$, tức $k=46,\dots,63$, có **18** kênh.

??? success "2. Trung bình khác 0"
    Nếu $\mathbb E[q]=\nu$, $\mathbb E[k]=\kappa$ và $q,k$ độc lập thì $\mathbb E[\text{logit}] = \nu^\top R(-\Delta)\kappa = \sum_k|\tilde\nu_k||\tilde\kappa_k|\cos(\Delta\theta_k+\varphi_k)$, phụ thuộc $\Delta$. Mô hình thật làm được điều này: chỉ cần các vector đầu vào có một thành phần chung và $W_q,W_k$ đọc thành phần đó. Đây là cách RoPE **mô phỏng** số hạng $d(\Delta)$ bằng một tổng cosin. Do Hệ quả A2.3, mô phỏng này không giảm mãi được.

??? success "3. Chỉ dùng kênh chậm"
    Với $\Delta<L/4$: $\Delta\theta_k = 2\pi r_k\Delta/L<\frac\pi2r_k\le\frac\pi2r_{\max}<\frac\pi2$. Cosin giảm trên đoạn này nên logit $\ge\lVert q\rVert^2\cos(\frac\pi2r_{\max})>0$. Khi $r_{\max}$ nhỏ, logit gần như không phụ thuộc khoảng cách: kênh chậm mang nội dung.

??? success "4. Đầu nhìn token ngay trước"
    Với $k=R(1)q$, hiệu logit giữa $\Delta=1$ và $\Delta\in\{0,2\}$ là $\sum_k|\tilde q_k|^2(1-\cos\theta_k)$. Với $\theta_0=1$, mỗi đơn vị năng lượng đóng góp $0.46$. Với $\theta=0.01$, chỉ $5\cdot10^{-5}$. Vì $1-\cos\theta\approx\theta^2/2$, kênh chậm gần như vô dụng cho việc này, và khoảng cách $g$ cố định đòi hỏi phần lớn năng lượng nằm ở kênh nhanh.

## Bài D3

??? success "1. Hệ số suy giảm"
    $\zeta_0 = 0.4/1.4 = 0.286$ và số mũ $2048/512=4$: $0.0067$. Kênh chậm nhất: $\zeta_{31} = (62/64+0.4)/1.4 = 0.978$, lũy thừa 4: $0.914$.

??? success "2. Logit âm"
    Nhân một số âm với hệ số nhỏ hơn 1 làm nó **tăng** về 0, nên trọng số của token xa **tăng** so với RoPE. xPos làm giảm **ảnh hưởng của nội dung** theo khoảng cách, không làm giảm attention theo khoảng cách.

??? success "3. Khối Jordan"
    $M = \begin{pmatrix}1&1\\0&1\end{pmatrix}$ cho $M^\Delta = \begin{pmatrix}1&\Delta\\0&1\end{pmatrix}$, logit là $q_1k_1+q_2k_2+\Delta\,q_1k_2$. Nếu mô hình giữ $q_1=-\mu$ và $k_2=1$ là hằng số thì xuất hiện số hạng $-\mu\Delta$: **chính là ALiBi**. Vậy bias tuyến tính cũng nằm trong lớp nghiệm của Định lý D1.2. Nó tăng không bị chặn, đúng như Hệ quả D1.3 dự đoán.

## Bài D4

??? success "1. NTK-aware với d = 64, s = 4"
    $b' = 10^4\cdot4^{64/62}\approx41\,829$. Kênh 16: $4^{-32/62}\approx0.489$.

??? success "2. Kênh nào của NTK-aware an toàn"
    Pha lớn nhất ở độ dài $sL$ là $2\pi r_k\,s^{1-2k/(d-2)}$. Muốn không vượt $2\pi r_k$ cần $2k/(d-2)\ge1$, tức $k\ge d/2-1$. **Chỉ có kênh cuối.** Với $d=128$, $s=8$, $L=4096$, kênh tệ nhất trong nhóm $r_k<1$ đi tới 1.75 lần pha đã thấy.

??? success "3. Token đích giữa nhiễu"
    $p = e^5/(e^5+4000) = 3.6\%$. Với 32 000 token nhiễu: $0.46\%$. Dùng nhiệt độ YaRN, $g$ thành $5\cdot1.459 = 7.30$ và $p = 4.4\%$, khôi phục được mức ban đầu.

??? success "4. Đạt gần cận"
    Sai số tại trung điểm là $\big|\mathrm{Re}\sum_jh_je^{is^*\theta_j}(1-\cos\frac{\theta_j}2)\big|$. Lấy $h_j = e^{-is^*\theta_j}$ để mọi số hạng cùng dấu: $\sum_j(1-\cos\frac{\theta_j}2)$. Vì $1-\cos x = \frac{x^2}2-O(x^4)$, giá trị này là $\frac18\sum\theta_j^2$ trừ một lượng nhỏ: $0.4939$ so với $0.4998$.

??? success "5. Hai kênh cùng lúc"
    Với $(1,0.5)$: các điểm $(\Delta,\Delta/2)\bmod2\pi$ luôn nằm trên đường cong khép kín $x=2y$. Không phủ hình xuyến, dù từng tọa độ phủ kín đường tròn.

    $\theta_0/\theta_1$ vô tỉ **chưa đủ**. Lấy $\theta_0=1$, $\theta_1=2\pi-1$: tỉ số vô tỉ, nhưng $\Delta\theta_1\equiv-\Delta\theta_0$, nên các điểm nằm trên đường $x=-y$. Điều kiện đúng (định lý Kronecker) là $\theta_0,\theta_1,2\pi$ độc lập tuyến tính trên $\mathbb Q$.

## Bài D5

??? success "1. Axial với x = y = n"
    Axial dùng $d/4$ tần số, mỗi tần số xuất hiện **hai lần**, một cho mỗi trục. RoPE 1D có $d/2$ tần số khác nhau. Hai kernel khác nhau. M-RoPE giữ nguyên danh sách tần số 1D rồi **chia kênh** cho các trục, không tạo danh sách mới cho từng trục. Nhờ đó khi mọi chỉ số bằng nhau thì trùng với RoPE 1D.

??? success "2. Kernel đẳng hướng"
    Với độ lớn $\rho$, lấy $J$ hướng cách đều trên nửa đường tròn. Trung bình $\frac1J\sum_j\cos(\rho\lVert\Delta\rVert\cos(\psi_j-\phi))$ tiến về hàm Bessel $J_0(\rho\lVert\Delta\rVert)$, chỉ phụ thuộc $\lVert\Delta\rVert$. Theo khai triển Jacobi–Anger, sai số bậc đầu là $2J_{2J}(\rho\lVert\Delta\rVert)$ nhân với một cosin theo hướng, không đáng kể khi $\rho\lVert\Delta\rVert$ nhỏ hơn $2J$ rõ rệt. Vậy **kênh nhanh cần nhiều hướng hơn kênh chậm**. Axial chỉ có $J=2$.

??? success "3. Chia kênh cho ba trục"
    Khối liên tiếp: trục đầu nhận toàn kênh nhanh, trục cuối toàn kênh chậm. Trục đầu thiếu kênh ổn định ở khoảng cách lớn, trục cuối không phân biệt được hai vị trí kề nhau. Xen kẽ cho mỗi trục đủ dải tần. Cả hai cách đều trùng RoPE 1D khi ba chỉ số bằng nhau, nên tính tương thích với văn bản không giúp phân biệt chúng.

??? success "4. N trục"
    Mỗi kênh chỉ thấy một trục nên $s(\Delta) = \sum_if_i(\Delta_i)$ và attention là tích $\prod_i\alpha_i(\Delta_i)$. Số bậc tự do: mỗi $\alpha_i$ có $n-1$, tổng $N(n-1)$. Trường hợp tổng quát: $n^N-1$. Với $n=24$, $N=2$: 46 so với 575.
