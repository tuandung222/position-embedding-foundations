# Lời giải phần A

## Bài A1

??? success "1. Layer norm trên cả chuỗi, batch norm theo vị trí"
    Trung bình $\mu$ và phương sai $\sigma^2$ của $L\times d$ phần tử là tổng trên mọi hàng nên không đổi khi hoán vị hàng. Vậy $f(PX) = (PX-\mu)/\sigma = Pf(X)$: vẫn đẳng biến.

    Batch norm **theo từng vị trí** có thống kê và tham số riêng cho hàng $m$. Hàng $m$ của $PX$ được chuẩn hóa bằng thống kê của vị trí $m$, không phải của token đi vào đó. Nó phá đẳng biến, và vô tình trở thành một dạng thông tin vị trí tuyệt đối.

??? success "2. Cross-attention"
    $\mathrm{CA}(Y,X) = \mathrm{softmax}(YW_qW_k^\top X^\top)XW_v$. Hoán vị $X$: $\mathrm{softmax}(SP^\top)PXW_v = \mathrm{softmax}(S)XW_v$, tức **bất biến**. Hoán vị $Y$: **đẳng biến**. Hệ quả: decoder không nhận được thứ tự của encoder qua cross-attention, trừ khi thứ tự đã được mã hóa sẵn trong nội dung của $X$.

??? success "3. Cùng đa tập hợp, khác đầu ra"
    $(a,b)$ và $(b,a)$ với $a\ne b$. Đa tập hợp giống nhau, token cuối khác nhau nên **query** khác nhau. Định lý A1.2 cố định $x_m$, đây chính là giả thiết bị vi phạm.

??? success "4. Mask cửa sổ trượt"
    Một lớp: đầu ra tại $m$ phụ thuộc $x_m$ và đa tập hợp $\{x_{m-w},\dots,x_m\}$, chứng minh như A1.2.

    Nhiều lớp: $h_j$ ở lớp một chứa thông tin về cửa sổ $W_j$ kết thúc tại $j$. Lớp hai tại $m$ nhìn thấy đa tập hợp các cặp (nội dung $x_j$, tóm tắt $W_j$). Khi các token đôi một khác nhau, hai cửa sổ liên tiếp chỉ hơn kém nhau một token vào và một token ra, nên có thể xâu chuỗi chúng để khôi phục thứ tự. Sau $\ell$ lớp, phạm vi là $\ell w$. Thứ tự **không** luôn khôi phục được: với chuỗi hằng, mọi cửa sổ đầy giống hệt nhau, và mọi vị trí xa đầu chuỗi hơn $\ell w$ có cùng đầu ra.

## Bài A2

??? success "1. Chuẩn là hằng số"
    $\lVert e(n)\rVert^2 = f(n-n) = f(0)$. Theo Cauchy–Schwarz, $|f(m-n)|\le\lVert e(m)\rVert\lVert e(n)\rVert = f(0)$.

??? success "2. Trường hợp d = 1"
    $O(1) = \{1,-1\}$ nên $e(n) = c$ hoặc $e(n) = c(-1)^n$. Một chiều chỉ mã hóa được hằng số hoặc tính chẵn lẻ. Sin/cos cần ít nhất hai chiều.

??? success "3. Embedding trực chuẩn"
    Lấy $e(0),\dots,e(L-1)$ là $L$ vector trực chuẩn, có được vì $L\le d$. Khi đó $f(\Delta) = \mathbb1[\Delta=0]$ **trên đoạn đang xét**. Phép dịch tương ứng có thể chọn là hoán vị vòng quanh, $Q^L = I$ trên không gian con đó, và nếu kéo dài ra $\mathbb Z$ thì $f(L) = f(0)$. Hệ quả A2.3 nói về $\Delta\to\infty$, nên không có mâu thuẫn.

??? success "4. Khi k = 0"
    Shaw: còn lại $q^\top a_\Delta/\sqrt{d_k}$, vẫn phụ thuộc khoảng cách. RoPE: $q^\top R(\cdot)\,0 = 0$ ở mọi khoảng cách. Vị trí trong RoPE chỉ điều chỉnh sự khớp nội dung, không tồn tại độc lập với nó.

??? success "5. Đoạn hữu hạn dài hơn d"
    Định lý vẫn đúng cho $0\le n<L$. Bước cần sửa là "$T:V\to V$". Trên đoạn hữu hạn, $T$ đi từ $V_1 = \mathrm{span}\{e(0..L-2)\}$ sang $V_2 = \mathrm{span}\{e(1..L-1)\}$, hai không gian có thể khác nhau. Đẳng thức (1) vẫn cho $T$ là đẳng cự nên $\dim V_1=\dim V_2$, và mở rộng được thành ma trận trực giao trên $\mathbb R^d$ bằng một đẳng cự bất kỳ $V_1^\perp\to V_2^\perp$. $Q$ không còn duy nhất nếu $V_1\ne\mathbb R^d$. Điều kiện $L>d$ thật ra không cần tới.
