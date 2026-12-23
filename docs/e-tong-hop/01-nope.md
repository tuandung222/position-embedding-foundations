# E1. Transformer không position embedding

!!! abstract "Mục tiêu bài học"
    - Chỉ ra được chính xác thông tin vị trí mà mask nhân quả cung cấp, và một điều kiện khiến nó biến mất hoàn toàn.
    - Dựng được một lớp attention đếm vị trí mà không dùng position embedding nào.
    - Phân biệt "biểu diễn được", "học được" và "bền với sai số số học".

??? info "Ý chính cho người làm ứng dụng"
    - Mô hình sinh văn bản có thể tự suy ra một phần vị trí nhờ chỉ nhìn về phía trước. Encoder kiểu BERT thì không.
    - Bỏ position embedding cho kết quả tốt trên một số tác vụ suy luận với mô hình huấn luyện từ đầu. Đó chưa phải lý do để bỏ nó khỏi một mô hình có sẵn.

!!! predict "Dự đoán trước khi đọc"
    Decoder nhân quả 12 lớp, không position embedding, không token BOS. Đưa vào chuỗi "a a a a a a a a". Mô hình có đếm được số chữ a không?

## 1. Khi mask nhân quả không đủ

Bài A1 cho thấy từ hai lớp trở lên, decoder nhân quả phân biệt được thứ tự. Điều đó dựa vào việc các tiền tố **khác nhau về nội dung**.

!!! theorem "Mệnh đề E1.1 (chuỗi hằng)"
    Với decoder nhân quả không position embedding và chuỗi đầu vào $x_0 = x_1 = \dots = x_{L-1}$, đầu ra ở mọi vị trí bằng nhau, với mọi độ sâu và mọi trọng số.

??? proof "Chứng minh"
    Quy nạp theo lớp. Giả sử mọi hàng của đầu vào lớp bằng $h$. Tại vị trí $m$, attention là trung bình có trọng số của $m+1$ value giống nhau $W_v^\top h$, trọng số có tổng bằng 1, nên kết quả là $W_v^\top h$ bất kể $m$. MLP, layer norm và kết nối tắt giữ nguyên sự bằng nhau. $\blacksquare$

Vậy câu trả lời là **không**, với bất kỳ kích thước mô hình nào. Softmax chuẩn hóa tổng trọng số về 1 nên xóa mất thông tin "có bao nhiêu". Muốn đếm phải có một thứ phá vỡ sự đồng nhất.

## 2. Đếm bằng token BOS

!!! theorem "Định lý E1.2 (một lớp đếm được vị trí)"
    Thêm một token BOS ở vị trí 0, phân biệt được với các token khác qua một kênh. Tồn tại một đầu attention nhân quả, không position embedding, có đầu ra tại vị trí $m$ là $\dfrac1{m+1}$.

??? proof "Chứng minh"
    Lấy $W_q = W_k = 0$: mọi logit bằng 0, attention đều trên $m+1$ token của tiền tố. Lấy $W_v$ đọc kênh đánh dấu BOS: value bằng 1 tại BOS và 0 ở nơi khác. Đầu ra là $\frac{1}{m+1}\cdot1$. $\blacksquare$

Một MLP sau đó có thể xấp xỉ hàm $u\mapsto1/u$ trên một miền hữu hạn để đổi $\frac1{m+1}$ thành $m$. Đây là ý chính trong cách dựng của Kazemnejad et al. (2023), nhóm tác giả chứng minh lớp đầu tiên của decoder không position embedding khôi phục được vị trí tuyệt đối, và từ lớp hai trở đi biểu diễn được logit dạng nội dung cộng với hàm của khoảng cách.

Haviv et al. (2022) quan sát cùng hiện tượng từ phía thực nghiệm: một bộ dò gắn vào mô hình ngôn ngữ không position embedding đọc ra được vị trí tuyệt đối, với độ chính xác ở các lớp giữa ngang với mô hình dùng embedding học được. Họ nêu cơ chế "mỗi token suy ra số token đứng trước" như một phỏng đoán.

## 3. Độ phân giải của bộ đếm

$\frac1{m+1}$ và $\frac1{m+2}$ chỉ khác nhau khoảng $\frac1{m^2}$.

!!! theorem "Mệnh đề E1.3"
    Để khôi phục $m$ từ $u = \frac{1}{m+1}$, hàm giải mã có độ dốc $\left|\frac{d(1/u)}{du}\right| = (m+1)^2$. Sai số $\varepsilon$ ở $u$ gây sai số khoảng $(m+1)^2\varepsilon$ ở vị trí.

??? proof "Chứng minh"
    Đạo hàm của $1/u$ là $-1/u^2 = -(m+1)^2$. $\blacksquare$

Ở số thực 16 bit, giá trị $1/t$ và $1/(t+1)$ bắt đầu trùng nhau từ $t = 1464$. Biểu diễn được trên giấy với mọi $m$ không có nghĩa là dùng được ở mọi $m$. Để so sánh, sinusoidal giữ khoảng cách giữa hai vị trí kề nhau là hằng số theo $m$, vì phép dịch là phép quay (Mệnh đề B1.1).

## 4. Kết quả thực nghiệm

Kazemnejad et al. so sánh năm cách (tuyệt đối, T5, ALiBi, RoPE, không dùng) trên các tác vụ đòi hỏi tổng quát hóa theo độ dài, với mô hình huấn luyện từ đầu. Decoder không position embedding ngang hoặc hơn T5, phương pháp tốt nhất trong số có dùng vị trí tường minh. Kết quả này thuộc về lớp tác vụ và kích thước mô hình đó. Trên mô hình hóa ngôn ngữ thông thường, Haviv et al. thấy mô hình không position embedding kém hơn một chút (perplexity 13.10 so với 12.51 của ALiBi trên the Pile, mô hình 1.3 tỉ tham số).

## 5. Hiểu sai thường gặp

!!! warning "Các phát biểu cần sửa"
    - **"Chứng minh được là biểu diễn được, vậy mô hình sẽ học được."** Định lý E1.2 là phát biểu tồn tại. Nó không nói gì về SGD.
    - **"Không cần position embedding vì mask đã đủ."** Xem Mệnh đề E1.1 và E1.3.
    - **"Encoder cũng bỏ được."** Encoder không có mask nhân quả, và Định lý A1.1 áp dụng nguyên vẹn.

## 6. Bài tập

1. **(Cơ bản)** Thay softmax bằng tổng không chuẩn hóa $\sum_ne^{s_{mn}}v_n$. Mệnh đề E1.1 còn đúng không?
2. **(Trung bình)** Không có BOS, nhưng token đầu tiên khác mọi token sau. Cách dựng ở Định lý E1.2 cần sửa gì?
3. **(Trung bình)** Dùng hai lớp để tính $\Delta$ giữa vị trí hiện tại và lần xuất hiện gần nhất của token "a", không position embedding. Mô tả từng lớp lưu gì. Sai số ở lớp một ảnh hưởng thế nào?
4. **(Khó)** Chứng minh một đầu attention NoPE không thể luôn chú ý vào token ngay trước nó trên mọi chuỗi. Dùng Định lý A1.2.

Lời giải: [Phần E](../loi-giai/e.md).
