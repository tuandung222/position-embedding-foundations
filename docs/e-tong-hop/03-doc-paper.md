# E3. Đọc paper có kiểm chứng

!!! abstract "Mục tiêu bài học"
    - Có một quy trình ngắn để kiểm tra một khẳng định toán học trong paper trước khi dùng lại.
    - Thấy qua ví dụ thật rằng paper được trích dẫn nhiều vẫn có bước chứng minh cần sửa, và biết đánh giá mức ảnh hưởng của lỗi một cách công bằng.

Các nhận xét dưới đây dựa trên bản HTML ar5iv và arXiv đọc ngày 24/12/2026. Bản PDF hoặc bản xuất bản có thể đã sửa. Hãy tự kiểm tra lại trước khi trích dẫn.

## 1. Quy trình kiểm tra

1. **Đếm lại chỉ số.** Tổng chạy từ đâu tới đâu, đầu mút đạt được hay chỉ là giới hạn.
2. **Thử trường hợp nhỏ nhất.** $d=2$, ba điểm, một token.
3. **Kiểm tra chiều của từng bất đẳng thức** bằng một con số cụ thể.
4. **Hỏi đại lượng được vẽ là gì.** Bản thân đại lượng quan tâm, hay một cận của nó.
5. **Tìm giả thiết không được nêu.** Tính chặt, tính bị chặn, tập hữu hạn hay vô hạn.
6. **Đánh giá mức ảnh hưởng.** Lỗi làm sai kết luận, sai hằng số, hay chỉ sai ký hiệu.

## 2. Hằng số trong cận nội suy của PI

Định lý 2.1 của Chen et al. (2023) khẳng định

$$
|a(s)-a_{\text{linear}}(s)|\le d\,\big(\max_j|h_j|\big)\frac{(s-s_1)(s_2-s)}{8\ln c}.
$$

!!! predict "Tự làm trước"
    Chứng minh dẫn tới $\sum_{j=0}^{d/2-1}c^{-4j/d}\le\dfrac{1}{1-c^{-4/d}}$, sau đó khẳng định $\dfrac1{1-c^{-4/d}}\le\dfrac{d}{4\ln c}$ nhờ bất đẳng thức $c^x\le1+x\ln c$ với $x<0$. Thay $c=10^4$, $d=128$ vào hai vế trước khi đọc tiếp.

Vế trái là $4.00$, vế phải là $3.47$. Bất đẳng thức bị ngược: hàm mũ luôn nằm **trên** tiếp tuyến của nó, tức $c^x\ge1+x\ln c$ với mọi $x$.

Bước chứng minh hỏng chưa có nghĩa là định lý sai, có thể còn đường khác. Cần một phản ví dụ. Lấy $h_j = e^{-is^*\theta_j}$ với $s^*$ là trung điểm của $[100,101]$: mọi thành phần cùng pha tại $s^*$, nên hàm có đỉnh nhọn nhất đúng giữa hai điểm lưới. Khi đó $\max|h_j|=1$ và

| | giá trị |
|---|---:|
| Sai số nội suy đạt được | 0.4939 |
| Cận của paper, $d/(32\ln c)$ | 0.4343 |
| Cận từ tổng chính xác, $\frac18\sum\theta_j^2$ | 0.4998 |
| Cận gọn đúng, $\frac18\big(\frac{d}{4\ln c}+1\big)$ | 0.5593 |

Vậy phát biểu với hằng số đó không đúng tại $d=128$. **Mức ảnh hưởng: nhỏ.** Hằng số đúng chỉ hơn khoảng 15 đến 30%. Kết luận định tính, rằng sai số nội suy nhỏ hơn cận ngoại suy hàng trăm lần, không đổi.

## 3. Bổ đề dịch hằng số của KERPLE

Bổ đề 1 của Chi et al. (2022) khẳng định: với mọi kernel CPD $\tilde k$, tồn tại $c\ge0$ để $c+\tilde k$ xác định dương. Chứng minh rút về trường hợp ma trận $\tilde K$ khả nghịch, rồi kết luận $v^\top\tilde Kv>0$ chặt với mọi $v\neq 0$ có tổng bằng 0.

!!! predict "Tự làm trước"
    Lấy $\tilde k(x,y) = -(x-y)^2$ trên ba điểm $\{0,1,2\}$. Tính $\det\tilde K$, rồi tính $v^\top\tilde Kv$ với $v = (1,-2,1)$.

$\det\tilde K = -8\ne0$ nhưng $v^\top\tilde Kv = 0$. Khả nghịch không kéo theo chặt, vì $\tilde K$ có trị riêng cả âm lẫn dương nên các số hạng có thể triệt tiêu. Mệnh đề [C3.4](../c-tuong-doi/03-alibi-kerple.md) chứng minh với ma trận này không $c$ nào thỏa.

Còn một điểm nữa về phạm vi. Trên tập **vô hạn** như $\mathbb Z$, kernel không bị chặn thì không thể dịch bằng một hằng số, vì kernel xác định dương thỏa $|k(x,y)|\le\sqrt{k(x,x)k(y,y)} = c$. Phát biểu phải hiểu là cho từng tập hữu hạn, với $c$ phụ thuộc tập đó.

**Mức ảnh hưởng: nhỏ với thuật toán, đáng kể với phát biểu.** Softmax loại bỏ $c$ nên mô hình không bao giờ cần giá trị của nó. Với số mũ $0<p<2$ và các điểm phân biệt, $-|x-y|^p$ là CPD chặt nên bổ đề đúng. Trường hợp hỏng nằm ở mút $p=2$, giá trị mà paper cho phép.

## 4. Các điểm nhỏ hơn

| Nguồn | Mô tả thường gặp | Kiểm tra lại |
|---|---|---|
| Vaswani et al. (2017) | bước sóng từ $2\pi$ đến $10000\cdot2\pi$ | bước sóng dài nhất là $2\pi\cdot10000^{1-2/d}$, bằng $9647\cdot2\pi$ khi $d=512$ |
| RoFormer (2021) | "suy giảm theo khoảng cách" | hình minh họa vẽ một cận trên không chứa $q,k$; xem [D2.3](../d-rope/02-pho-tan-so.md) |
| RoFormer (2021) | $\theta_i$ | mục 3.2 đánh chỉ số từ 1 với số mũ $-2(i-1)/d$, mục 3.3 dùng $-2i/d$; hai cách khớp nhau sau khi dịch chỉ số |
| T5 (2019) | khoảng cách từ 128 dùng chung embedding | theo công thức trong code, encoder bão hòa từ 91, decoder từ 113; xem [C2.2](../c-tuong-doi/02-t5.md) |
| T5, bản cài đặt | encoder có 32 bucket | bucket số 16 không bao giờ được dùng, còn 31; xem bài tập 4 của C2 |
| PI (2023) | cận nội suy nhỏ hơn cận ngoại suy khoảng 600 lần | tỉ lệ này dựa vào $B(s)\ge d$, được paper nêu là quan sát số |

## 5. Bài tập

1. Tìm $d$ nhỏ nhất (lũy thừa của 2, $c=10^4$) mà phản ví dụ ở mục 2 không còn vượt cận của paper. Giải thích vì sao có ngưỡng.
2. Áp dụng quy trình ở mục 1 cho **chính repo này**. Chọn một định lý, tìm giả thiết chưa được nêu rõ hoặc một bước chưa chặt, rồi mở issue.
3. Chọn một paper position embedding không có trong repo. Viết nửa trang: khẳng định toán học chính, trường hợp nhỏ nhất đã thử, đại lượng thật sự được chứng minh.

Lời giải: [Phần E](../loi-giai/e.md).
