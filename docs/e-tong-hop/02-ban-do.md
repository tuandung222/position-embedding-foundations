# E2. Bản đồ so sánh

!!! abstract "Mục tiêu bài học"
    - Đặt mọi phương pháp vào một bảng tính chất, trong đó mỗi ô dẫn về một định lý.
    - Biết câu hỏi nào toán học trả lời được, câu hỏi nào phải đo.

!!! predict "Trước khi đọc bảng"
    Che bảng ở mục 1, tự kẻ lại từ trí nhớ và điền từng ô kèm một câu lý do. Ô nào không điền được là bài cần đọc lại.

## 1. Bảng tính chất

Xét **một đầu attention**. "Không\*" nghĩa là không, trừ khi các vector nội dung có trung bình khác 0 để đóng vai hằng số.

| | Thuần tương đối | Ưu tiên khoảng cách không cần nội dung | Query tự chọn $\Delta_0$ cần nhìn | Khả tổng khi $L\to\infty$ | Dùng được cho attention hai chiều |
|---|---|---|---|---|---|
| Sinusoidal | chỉ khi $W_qW_k^\top$ giao hoán với phép dịch (B1.4) | có, qua $e^\top Me$ | không, số hạng chéo chứa vị trí tuyệt đối | không | có |
| Học được | không ràng buộc | có, trong $L_{\max}$ | không, như trên | không | có |
| Shaw | có (C1.1) | không\* | có, khi $\lvert\Delta_0\rvert<k$ (C1.2) | không | có |
| Transformer-XL | có | có, qua $v^\top W_{k,R}R_\Delta$ | có | không | có |
| T5 | có | có, theo bucket (C2.2) | không | không (C3.1) | có |
| KERPLE log | có | có, đơn điệu | không | khi $r_1>1$ | có |
| ALiBi | có | có, đơn điệu | không | có (C3.2) | có, bản gốc cho nhân quả |
| RoPE | có (D1.1) | không\* | có (D2.2) | không | có (D1.3) |
| xPos | có | không\* | có, yếu dần theo $\Delta_0$ | không (D3.2) | không (D1.3) |
| Không dùng | có, một cách tầm thường | không | không (A1.2) | không | không (A1.1) |

Cột 2 và cột 3 cho thấy hai nhóm bổ sung nhau. Nhóm bias biết "gần quan trọng hơn" mà không biết "query này cần nhìn cách 7 token". RoPE thì ngược lại.

## 2. Ba ý tưởng lặp lại

**Bất biến tịnh tiến kéo theo lũy thừa của một ma trận.** Embedding (A2.1), toán tử (D1.1), toán tử tổng quát (D1.2) và nhiều chiều (D5.1) dùng cùng một cách chứng minh: đổi mốc vị trí, thu được đồng cấu nhóm, đưa về dạng chuẩn.

**Thang logarit.** Tần số cấp số nhân (B1.3), bucket của T5 (C2), độ dốc của ALiBi (C3), họ logarit của KERPLE (C3.1). Khi không biết trước thang độ dài quan trọng, rải đều theo $\ln\Delta$ là lựa chọn không thiên vị.

**Softmax so sánh, không đo tuyệt đối.** Hằng số cộng vào logit biến mất (C2.1), logit về 0 không loại được token xa (D3.2), số lượng token xa luôn thắng một mức phạt cố định (C3.1), và tăng ngữ cảnh $s$ lần cần thêm $\ln s$ logit (D4.4).

## 3. Giới hạn của phân tích toán học

Các định lý trong repo trả lời câu hỏi về **cấu trúc**: lớp hàm nào biểu diễn được, đối xứng nào được đảm bảo, giới hạn tiệm cận ở đâu. Chúng không trả lời:

- Phương pháp nào cho perplexity thấp hơn trên một kho dữ liệu cụ thể.
- SGD có tìm ra nghiệm mà định lý nói là tồn tại hay không.
- Mô hình nhiều lớp có bù được giới hạn của một đầu attention hay không. Thường là có, một phần.
- Giá trị hằng số tốt nhất: base, $\beta=32$, hệ số 0.1.

Khi một bài viết khẳng định "phương pháp X tốt hơn vì tính chất Y", hãy tách làm hai: Y có đúng không (chứng minh), và Y có phải nguyên nhân không (thí nghiệm loại trừ).

## 4. Bài tập tổng hợp

1. Chọn position embedding cho bốn tình huống và bảo vệ lựa chọn bằng tính chất trong bảng: (a) mô hình ngôn ngữ nhân quả cần truy hồi thông tin cách 100 000 token; (b) encoder phân loại câu ngắn; (c) mô hình ảnh có độ phân giải thay đổi; (d) mô hình âm thanh trực tuyến chỉ cần 2 giây gần nhất.
2. Thiết kế một logit có đủ bốn ô $A,b,c,d$ của khung song affine và khả tổng. Đếm tham số vị trí.
3. Chọn một ô "không" trong bảng và tìm cách để mô hình **hai lớp** làm được điều đó.

Lời giải: [Phần E](../loi-giai/e.md).
