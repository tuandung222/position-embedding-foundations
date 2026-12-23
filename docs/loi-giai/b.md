# Lời giải phần B

## Bài B1

??? success "1. Base một triệu"
    $K(1000)\approx1-\dfrac{\ln1000+0.577}{\ln10^6} = 1-\dfrac{7.485}{13.816}\approx0.458$. Mỗi lần $\Delta$ tăng 10 lần, kernel giảm $\ln10/\ln10^6 = 1/6\approx0.167$.

??? success "2. Cực đại tại khoảng cách 5"
    Chọn $\alpha_k = \cos5\omega_k$, $\beta_k = \sin5\omega_k$. Khi đó $\alpha_k\cos\omega_k\Delta+\beta_k\sin\omega_k\Delta = \cos\omega_k(\Delta-5)$, mọi kênh đạt cực đại cùng lúc tại $\Delta=5$. Ma trận khối chính là $R(5\omega_k)$: một phép dịch 5 vị trí.

??? success "3. Số tần số tối đa"
    Mỗi khối $\alpha I+\beta J$ khác 0 có hạng 2, vì định thức là $\alpha^2+\beta^2>0$. Hạng của $M$ là tổng hạng các khối, không quá 64, nên có tối đa **32** trong số 256 tần số.

??? success "4. Bốn số hạng"
    $x_m^\top Mx_n+x_m^\top Me(n)+e(m)^\top Mx_n+e(m)^\top Me(n)$.

    Số hạng cuối thuần tương đối khi $M$ thỏa B1.4. Hai số hạng chéo chứa $e(n)$ hoặc $e(m)$ **tuyệt đối**. Với $x$ cố định, $x^\top Me(n)$ là một tổng sóng theo $n$, chỉ hết phụ thuộc $n$ khi $x^\top M=0$. So với bảng A2: ô $b(\Delta)$ cần hàm của $\Delta$ nhưng ở đây nhận hàm của $n$. Transformer-XL sửa đúng hai số hạng này.

??? success "5. Mật độ lũy thừa"
    Kernel chuẩn hóa là $\approx(1-a)\int_{1/b}^1\omega^{-a}\cos(\Delta\omega)\,d\omega$. Đổi biến $t=\Delta\omega$:

    $$
    (1-a)\,\Delta^{a-1}\int_{\Delta/b}^{\Delta}t^{-a}\cos t\,dt\;\approx\;(1-a)\,\Gamma(1-a)\sin\!\Big(\frac{\pi a}2\Big)\,\Delta^{-(1-a)} .
    $$

    Kernel giảm theo **lũy thừa** $\Delta^{-(1-a)}$, cộng với các số hạng hiệu chỉnh do cắt hai đầu. Khi $a\to1$, lũy thừa tiến về 0 và quy luật chuyển thành logarit, khớp với Định lý B1.2.

## Bài B2

??? success "1. Vị trí 1000 với độ dài trung bình 200"
    Với phân phối hình học, $P(\text{dài hơn }n) = (1-1/200)^n$. Tại $n=1000$: khoảng $0.67\%$. Tại $n=10$: khoảng $95\%$. Tỉ lệ số lần cập nhật khoảng **143 lần**.

??? success "2. Biểu diễn mọi ma trận Gram"
    $G$ xác định dương cỡ $L_{\max}$ thì $G = G^{1/2}G^{1/2}$. Lấy $E = [G^{1/2}\;\;0]\in\mathbb R^{L_{\max}\times d}$, cần $d\ge L_{\max}$. Không mâu thuẫn với A2.3 vì ở đây chỉ có hữu hạn vị trí. Hữu hạn chiều chỉ cản trở khi yêu cầu đúng trên toàn $\mathbb Z$, hoặc khi $L_{\max}>d$ và $G$ có hạng lớn hơn $d$.

??? success "3. Điểm bắt đầu ngẫu nhiên"
    Sửa được sự mất cân bằng số lần cập nhật giữa các vị trí, dù hai đầu bảng vẫn được chọn ít hơn phần giữa. Cùng một nội dung với cùng đáp án xuất hiện ở nhiều điểm bắt đầu, nên mô hình được khuyến khích cho kết quả không phụ thuộc $o$, tức hướng về cấu trúc tương đối. Đây là khuyến khích qua dữ liệu, không phải đảm bảo của kiến trúc.

??? success "4. Bảng wpe của GPT-2"
    Bài mở, không có đáp số ở đây. Các điểm cần có trong báo cáo: dự đoán ghi trước, $\rho$ có và không có đường chéo chính, so sánh với bảng ngẫu nhiên cùng phân phối chuẩn của các hàng, và tách riêng vài vị trí đầu bảng vì chúng thường khác biệt với phần còn lại.
