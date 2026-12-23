# Lời giải phần E

## Bài E1

??? success "1. Bỏ chuẩn hóa của softmax"
    Không còn đúng. Tại vị trí $m$, tổng là $(m+1)e^{s}W_v^\top h$, tỉ lệ với số token trong tiền tố, nên các vị trí khác nhau ngay từ lớp một. Chính phép chuẩn hóa làm mất thông tin đếm.

??? success "2. Không có BOS"
    Nếu token đầu tiên $x_0$ có một hướng $w$ với $w^\top x_0=1$ và $w^\top x_n=0$ với mọi token sau, dùng $w$ thay cho kênh BOS. Điều kiện này phụ thuộc **nội dung**: nếu token đầu tiên xuất hiện lại thì bộ đếm sai. BOS giải quyết việc đó vì nó chỉ xuất hiện một lần theo quy ước.

??? success "3. Khoảng cách tới token a gần nhất"
    Lớp một: ghi $u_n=1/(n+1)$ tại mỗi vị trí nhờ BOS, và MLP chuyển thành ước lượng của $n$. Lớp hai: query tìm key có nội dung "a", với logit tăng theo ước lượng của $n$ để chọn lần gần nhất, rồi đọc về $n_a$. MLP cuối tính $m-n_a$.

    Sai số $\varepsilon$ ở lớp một thành $(n+1)^2\varepsilon$ ở ước lượng vị trí (Mệnh đề E1.3). $\Delta$ nhỏ là hiệu của hai số lớn, nên sai số tương đối của $\Delta$ rất lớn khi $n$ lớn. Phương pháp tương đối tránh được hoàn toàn vấn đề này.

??? success "4. Không thể luôn nhìn token ngay trước"
    Xét $(a,b,c)$ và $(b,a,c)$ với $a\ne b$. Theo A1.2, đầu ra tại $c$ như nhau, và cụ thể trọng số gán cho **token $a$** như nhau trong hai chuỗi. Đầu nhìn token ngay trước phải cho $a$ trọng số gần 0 ở chuỗi thứ nhất và gần 1 ở chuỗi thứ hai. Mâu thuẫn.

## Bài E2

??? success "1. Bốn tình huống"
    Không có đáp án duy nhất. Lập luận cần có:

    - **(a) Truy hồi cách 100 000 token.** Loại ALiBi với độ dốc chuẩn: phạt $100000/256\approx390$ nat. RoPE với base lớn hợp lý, vì không có hình phạt theo khoảng cách. Phải tính số kênh $r_k<1$ ở độ dài đó.
    - **(b) Encoder câu ngắn.** Hầu như phương pháp nào cũng được. Loại xPos (D1.3) và không dùng position embedding (A1.1).
    - **(c) Ảnh, độ phân giải thay đổi.** RoPE 2D, cân nhắc mixed nếu cần mẫu chéo (D5.2). Bảng học được cần nội suy (B2).
    - **(d) Âm thanh trực tuyến, 2 giây gần nhất.** Bias khả tổng rất hợp: ALiBi với $\mu$ chọn theo số khung trong 2 giây, kèm cửa sổ cứng để giới hạn bộ nhớ.

??? success "2. Đủ bốn ô và khả tổng"
    Ví dụ: $s = q^\top R(n-m)k+q^\top W R_\Delta+u^\top k-\mu\Delta$. Phần nội dung bị chặn khi $\lVert q\rVert,\lVert k\rVert$ bị chặn, và $-\mu\Delta$ bảo đảm khả tổng theo C3.1. Tham số vị trí mỗi đầu: $W$ có $d_k\times d$, $u$ có $d_k$, $\mu$ có 1.

??? success "3. Hai lớp bù cho một lớp"
    Ví dụ với T5, ô "query tự chọn $\Delta_0$". Lớp một dùng một đầu có bias đạt đỉnh tại một bucket chính xác, $\Delta=3$ chẳng hạn, chép nội dung của token cách 3 vị trí vào không gian con thứ nhất. Đầu khác làm tương tự với $\Delta=5$. MLP hoặc lớp hai dùng nội dung của query để chọn đọc không gian con nào. Giới hạn: chỉ chọn được trong số các khoảng cách đã có đầu phụ trách.

## Bài E3

??? success "1. Ngưỡng của phản ví dụ"
    $d=2048$. Ở $d=1024$, sai số là $3.500$ so với cận $3.474$. Ở $d=2048$: $6.938$ so với $6.949$.

    Lý do: tổng Riemann trái của một hàm giảm lớn hơn tích phân, $\sum\theta_j^2\approx\frac{d}{4\ln c}+\frac12$, nên sai số vượt cận của paper một lượng **không đổi**, khoảng $\frac1{16}$. Trong khi đó số hạng bậc bốn của cosin làm giảm sai số một lượng **tỉ lệ với $d$**, khoảng $\frac{d}{3072\ln c}$. Hai lượng bằng nhau ở $d$ cỡ 1700. Đầu attention thực tế có $d$ khoảng 64 đến 128, thuộc vùng cận không đúng.

??? success "2 và 3"
    Bài mở. Với bài 2, gợi ý chỗ đáng soi: Định lý C3.1 giả sử nội dung bị chặn đều, Mệnh đề D4.1 chỉ xét từng kênh, Mệnh đề D4.4 giả sử mọi token nhiễu có logit bằng nhau.
