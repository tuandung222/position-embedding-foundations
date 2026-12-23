# Lời giải phần C

## Bài C1

??? success "1. Đếm tham số"
    Mỗi đầu mỗi lớp: $2(2\cdot16+1)\cdot64 = 4224$ (bảng key và bảng value). Nhân $8\cdot6 = 48$: **202 752**. Bảng tuyệt đối: $512\cdot512 = 262\,144$. Cùng cỡ, nhưng bảng của Shaw không phụ thuộc độ dài tối đa.

??? success "2. Relative shift nhân quả"
    $\Delta = m-n = L-1-c$ nên $c = n-m+L-1$. Đệm một cột vào **đầu** để có shape $(L,L+1)$. $S[m,c]$ có chỉ số phẳng $(L+1)m+c+1 = Lm+n+L = L(m+1)+n$. Xếp lại thành $(L+1,L)$ thì phần tử nằm ở hàng $m+1$, cột $n$. Bỏ hàng đầu tiên là xong. Các ô có $n>m$ chứa giá trị rác và bị mask che đi.

??? success "3. Hai lớp với ngưỡng cắt k"
    Nhãn $\Delta = k-1$ còn riêng biệt, vì chỉ các $\Delta\ge k$ mới bị gộp. Lớp một: mỗi token $j$ chú ý vào $j-(k-1)$ và chép nội dung token đó vào một không gian con. Lớp hai: token $m$ chú ý vào $m-(k-1)$ và đọc không gian con đó, nơi chứa nội dung của token $m-2(k-1) = m-(2k-2)$.

??? success "4. Vì sao u là hằng số"
    Bất biến tịnh tiến: $g(m)^\top k+h(m,n) = g(m+t)^\top k+h(m+t,n+t)$ với mọi $k$, sau khi bỏ $q^\top k$ ở hai vế. Cho $k=0$: $h$ bất biến tịnh tiến. Còn lại $(g(m)-g(m+t))^\top k=0$ với mọi $k$, nên $g(m) = g(m+t)$ với mọi $t$. Vậy $g\equiv u$.

## Bài C2

??? success "1. Bucket của 50"
    Encoder: $8+\lfloor8\ln(6.25)/\ln16\rfloor = 8+\lfloor5.29\rfloor = 13$, cộng thêm 16 nếu key đứng sau query. Decoder: $16+\lfloor16\ln(3.125)/\ln8\rfloor = 16+\lfloor8.77\rfloor = 24$. Đối chiếu với bảng: 50 nằm trong đoạn bắt đầu từ 46 ở cả hai trường hợp.

??? success "2. Sai số tương đối 1.1"
    $\ln16/\ln1.1 = 29.1$, cần **30** bucket logarit cho mỗi chiều, thay vì 8.

??? success "3. Độ dài làm cân bằng"
    Trọng số gần: 91. Trọng số xa: $e^\beta(L-91)$. Bằng nhau khi $L = 91(1+e^{-\beta})$. Với $\beta=-5$: $L\approx13\,600$, khớp với bảng ở mục 4 của bài (0.42 tại $10^4$).

??? success "4. Bậc tự do thật"
    Hằng số cộng vào cả hàng biến mất qua softmax (Mệnh đề C2.1), nên mỗi đầu mất một bậc tự do.

    Decoder: cả 32 bucket đều được dùng, còn $31H$. Encoder: bucket số 16 ứng với "$n-m>0$ và $|n-m|=0$", không bao giờ xảy ra. Chỉ có 31 bucket hoạt động, nên còn $30H$.

## Bài C3

??? success "1. Trung bình của phân phối hình học"
    $\pi(\Delta) = (1-x)x^\Delta$ với $x=e^{-\mu}$. Trung bình là $\dfrac{x}{1-x} = \dfrac1{e^\mu-1}$. Với $\mu=1/32$: $31.5$.

??? success "2. Ngay trên ranh giới"
    $e^{b(\Delta)} = \dfrac1{(1+\Delta)\ln^2(e+\Delta)}$. Tích phân $\int^\infty\dfrac{dx}{x\ln^2x} = \int^\infty\dfrac{du}{u^2}<\infty$. **Khả tổng**, dù bias chỉ giảm nhanh hơn $-\ln\Delta$ một chút. Ranh giới mịn hơn nhiều so với phép so sánh $r_1>1$ và $r_1\le1$.

??? success "3. Thiết kế thí nghiệm"
    Biến độc lập: độ dài $L$, và khoảng cách $D$ từ câu hỏi tới thông tin cần dùng. Đo hai đại lượng: perplexity trung bình theo $L$, và độ chính xác của tác vụ chép lại một chuỗi ngẫu nhiên đặt cách $D$ token. Chuỗi phải ngẫu nhiên để không đoán được từ ngữ cảnh gần.

    Dự kiến với ALiBi: perplexity gần như phẳng theo $L$, độ chính xác giảm mạnh khi $\mu_{\min}D$ vượt $2A$. Cần thêm một mô hình đối chứng có cùng kích thước nhưng khác position embedding, nếu không thì không biết sự giảm là do ALiBi hay do năng lực chung.

??? success "4. Không xác định dương trên Z"
    Kernel PD thỏa $|k(x,y)|\le\sqrt{k(x,x)k(y,y)} = c$. Nhưng $c-|m-n|<-c$ khi $|m-n|>2c$. Mệnh đề C3.4 xét tập hữu hạn, và $c$ được phép phụ thuộc tập đó: tập càng rộng thì $c$ càng lớn.

??? success "5. RoPE cộng ALiBi"
    Logit là $q^\top R(n-m)k-\mu\Delta$. RoPE cho phép query chọn khoảng cách cần nhìn, ALiBi bảo đảm khả tổng: $T_D(L)\le e^{2A-\mu D}$ với $A=\sup\lVert q\rVert\lVert k\rVert$. Từng thành phần riêng lẻ chỉ có một trong hai tính chất. Cái giá: khả năng nhìn xa bị giới hạn ở $D\lesssim2A/\mu$.
