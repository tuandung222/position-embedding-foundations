# E4. Vấn đáp

Trả lời thành tiếng, không nhìn tài liệu, tối đa hai phút mỗi câu. Chỉ mở phần đáp án để chấm. Một câu tính là đạt khi nêu đủ các ý in đậm.

## Nền tảng

??? question "1. Vì sao self-attention không mask cần position embedding?"
    **Đẳng biến hoán vị**: $\mathrm{SA}(PX) = P\,\mathrm{SA}(X)$. Nguyên nhân là đầu ra là **tổng trên tập hợp**, chỉ số chỉ dùng để gọi tên. Mọi lớp ghép thêm đều giữ tính chất này.

??? question "2. Mask nhân quả cho thông tin vị trí ở mức nào?"
    Một lớp: chỉ biết **đa tập hợp** của tiền tố. Hai lớp trở lên: phân biệt được thứ tự qua tóm tắt của các tiền tố. Ngoại lệ: **chuỗi hằng** không có BOS thì mù hoàn toàn.

??? question "3. Suy ra sin/cos từ yêu cầu tích vô hướng chỉ phụ thuộc khoảng cách."
    Phép dịch **bảo toàn tích vô hướng nên là ma trận trực giao** $Q$, $e(n) = Q^ne(0)$. **Dạng chuẩn** của ma trận trực giao là các khối quay, cho ra sin/cos.

??? question "4. Có embedding hữu hạn chiều nào mà độ tương tự giảm mãi về 0 không?"
    Không. $O(d)$ **compact** nên $Q^\Delta$ quay lại gần $I$ vô số lần.

## Tuyệt đối

??? question "5. Vì sao tần số của sinusoidal theo cấp số nhân?"
    Mật độ $1/\omega$ là mật độ **duy nhất không ưu tiên thang độ dài**. Hệ quả: kernel giảm **tuyến tính theo $\ln\Delta$**, với $b=10^4$ thì mất 0.25 mỗi lần khoảng cách tăng 10 lần.

??? question "6. Sinusoidal có đảm bảo attention tương đối không?"
    Không. Chỉ khi $W_qW_k^\top$ **giao hoán với phép dịch**, một không gian $d$ chiều trong $d^2$ chiều.

??? question "7. Embedding học được hỏng thế nào ở vị trí chưa thấy?"
    **Gradient bằng 0**, vector giữ giá trị khởi tạo, và mô hình **không báo lỗi**.

## Tương đối

??? question "8. Bias cộng vào logit có nghĩa gì về xác suất?"
    Là **tiên nghiệm nhân** với attention theo nội dung. Hằng số cộng vào biến mất.

??? question "9. Bias nào giữ được attention ở gần khi ngữ cảnh dài vô hạn?"
    Khi và chỉ khi $\sum e^{b(\Delta)}$ **hội tụ**. Ranh giới là $-\ln\Delta$. Cần nêu giả thiết **nội dung bị chặn**.

??? question "10. ALiBi giữ perplexity ổn định ở độ dài gấp bốn. Kết luận được gì?"
    Mô hình **không gặp tình huống lạ**, vì phần xa bị giảm trọng số theo $e^{-\mu\Delta}$. **Không** kết luận được là mô hình dùng thông tin ở xa.

??? question "11. Vì sao Transformer-XL có hai vector $u$ và $v$?"
    Chúng thay cho $W_qU_m$, **vị trí của query**. Muốn logit chỉ phụ thuộc $\Delta$, đại lượng này phải là hằng số.

## RoPE

??? question "12. Chứng minh RoPE là duy nhất."
    $R(m)^\top R(n) = G(m-n)$. Cho $m=n$: **trực giao**. Cho $n=m+s$: **đồng cấu**. Vậy $R(m)=Q^m$, đưa về khối quay.

??? question "13. RoPE có làm attention giảm theo khoảng cách không?"
    **Không theo phân phối** khi $k$ đẳng hướng. **Đạt đỉnh được ở $\Delta_0$ bất kỳ** với $k = R(\Delta_0)q$. Chỉ giảm khi $q,k$ **thẳng hàng tại $\Delta=0$**.

??? question "14. Hình về long-term decay trong RoFormer vẽ gì?"
    Trung bình $|S_j|$, một thừa số của **cận trên**, không chứa $q$ và $k$.

??? question "15. Đổi checkpoint giữa hai cách xếp kênh mà quên hoán vị thì sao?"
    Shape vẫn khớp, không báo lỗi, nhưng kênh bị **ghép cặp sai và gán sai tần số**.

??? question "16. xPos và ALiBi khác nhau thế nào ở khoảng cách rất lớn?"
    xPos đưa **logit về 0**, trọng số về 1: trung tính. ALiBi đưa **logit về âm vô cùng**, trọng số về 0: loại bỏ.

??? question "17. Vì sao xPos không hợp với attention hai chiều?"
    $\zeta^\Delta$ **bùng nổ** khi $\Delta<0$. Ma trận $M$ có lũy thừa bị chặn hai chiều **chỉ khi đồng dạng với trực giao**.

??? question "18. Khi vượt độ dài huấn luyện, kênh nào của RoPE hỏng?"
    Kênh **chưa quay hết một vòng** ($L\theta_k<2\pi$), vì gặp pha chưa từng thấy. Kênh nhanh đã phủ kín đường tròn.

??? question "19. Suy ra base của NTK-aware."
    Hai điều kiện: **kênh đầu giữ nguyên, kênh cuối chia $s$**. Kênh cuối có số mũ $-(d-2)/d$, nên $b' = b\,s^{d/(d-2)}$.

??? question "20. Phần nào của YaRN có lý do toán học, phần nào là thực nghiệm?"
    Có lý do: nội suy **theo số vòng**, $\alpha=1$, nhu cầu tăng logit theo $\ln s$. Thực nghiệm: $\beta=32$, hệ số **0.1**.

??? question "21. Vì sao key trong KV cache phải lưu trước khi quay nếu dùng Dynamic NTK?"
    $s$ đổi theo độ dài hiện tại nên **tần số đổi**, góc quay đã áp dụng trở nên sai.

??? question "22. Giới hạn của axial RoPE trên ảnh?"
    Logit **tách biến** $f(\Delta_x)+g(\Delta_y)$, nên nhìn hai ô chéo nhau thì sinh **đỉnh ma** ở hai ô còn lại. Phạm vi: một đầu, nội dung key đồng nhất.

??? question "23. Vì sao M-RoPE tương thích với mô hình ngôn ngữ sẵn có?"
    Văn bản có $t=h=w$ và **danh sách tần số 1D được giữ nguyên**, nên mọi kênh quay đúng góc cũ.

??? question "24. Phép quay không giao hoán làm mất gì?"
    **Tính thuần tương đối**. Thuần tương đối khi và chỉ khi các ma trận sinh giao hoán.

## Thang tự đánh giá

| Số câu đạt | Việc nên làm |
|---|---|
| 0 đến 8 | Học lại phần A và B, làm kata 1 đến 3 |
| 9 đến 16 | Quay lại các bài có câu chưa đạt và tự chứng minh lại định lý chính của mỗi bài |
| 17 đến 21 | Làm các bài tập mức Khó còn lại |
| 22 đến 24 | Làm bài tập 2 và 3 của bài E3 |
