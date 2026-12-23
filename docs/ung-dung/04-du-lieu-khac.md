# Dữ liệu ngoài văn bản

Position embedding được thiết kế cho chuỗi token cách đều nhau. Khi áp dụng Transformer cho dữ liệu khác, câu hỏi đầu tiên là "vị trí" trong dữ liệu đó có nghĩa gì.

## Bảng chọn nhanh

| Dữ liệu | Thông tin vị trí có nghĩa | Cách mã hóa hợp lý để thử trước |
|---|---|---|
| Tập hợp: giỏ hàng, danh sách thẻ | Không có | Không dùng position embedding |
| Dữ liệu bảng | Tên cột | Một embedding học được cho mỗi cột |
| Chuỗi thời gian đều | Khoảng cách và mùa vụ | Vị trí tương đối, kèm đặc trưng lịch |
| Log sự kiện không đều | Thời gian thực giữa các sự kiện | Dùng thời điểm thật thay cho số thứ tự |
| Ảnh | Hai tọa độ | Vị trí hai chiều |

Cột cuối là gợi ý suy ra từ ý nghĩa của dữ liệu, chưa phải kết quả so sánh thực nghiệm.

## Dữ liệu bảng

Cột 3 và cột 5 cách nhau 2, nhưng con số 2 đó chỉ phụ thuộc cách sắp cột. Vị trí tương đối vì vậy đưa vào một quan hệ không có thật. Embedding theo tên cột thì giữ được ý nghĩa khi đổi thứ tự cột.

Phép thử nhanh: đổi thứ tự cột, đồng thời giữ đúng embedding của từng cột. Kết quả dự đoán không được thay đổi đáng kể.

## Chuỗi thời gian

Vị trí tương đối cho mô hình biết hai điểm cách nhau 24 bước. Nó không cho biết điểm hiện tại là 8 giờ sáng thứ Hai. Nếu mùa vụ theo lịch quan trọng, cần thêm giờ, thứ, tháng hoặc ngày lễ làm đặc trưng.

Có position embedding cũng chưa chắc mô hình đã dùng thứ tự. Zeng et al. (2022) xáo trộn chuỗi đầu vào rồi đo lại. Trên bộ Exchange-Rate, sai số của ba mô hình Transformer gần như không đổi, trong khi mô hình tuyến tính kém đi khoảng 27%. Trên ETTh1, hai trong ba mô hình Transformer đó lại kém đi rõ rệt. Kết quả phụ thuộc cả dữ liệu lẫn mô hình, nên cần tự làm phép thử này.

### Phép thử xáo trộn

```python
import numpy as np

rng = np.random.default_rng(0)
x = rng.normal(size=(2000, 24)).cumsum(axis=1)  # bước ngẫu nhiên
y = x[:, -1] + rng.normal(scale=0.5, size=2000)
shuffled = rng.permuted(x, axis=1)

models = {
    "lấy giá trị cuối": lambda a: a[:, -1],
    "lấy trung bình": lambda a: a.mean(axis=1),
}
for name, predict in models.items():
    before, after = (np.mean((predict(a) - y) ** 2) for a in (x, shuffled))
    print(f"{name}: MSE {before:.2f} -> {after:.2f}")
```

Mô hình lấy giá trị cuối kém đi rõ rệt vì nó dùng thứ tự. Mô hình lấy trung bình không đổi vì nó không dùng. Áp dụng cho mô hình thật: nếu xáo trộn đầu vào mà sai số không đổi, mô hình chưa khai thác thứ tự, hoặc thứ tự không giúp gì cho bài toán.

## Log sự kiện không đều

Hai lần nhấp chuột cách nhau 2 giây và hai lần cách nhau 3 ngày đều có số thứ tự kề nhau. Dùng số thứ tự sẽ làm mất thông tin này. RoPE và sinusoidal nhận được vị trí là số thực, nên có thể đưa thẳng thời điểm vào.

Có hai chi tiết dễ gây lỗi.

**Đơn vị thời gian.** Với base 10 000 và 128 chiều, kênh chậm nhất quay hết một vòng sau khoảng 54 000 đơn vị. Nếu đơn vị là giây thì đó là 15 giờ, và mọi kênh đều lặp lại nhiều lần trong một tuần. Hãy chọn đơn vị hoặc base sao cho kênh chậm nhất dài hơn khoảng thời gian cần phân biệt, còn kênh nhanh nhất vẫn tách được hai sự kiện gần nhau.

**Độ chính xác số.** Timestamp Unix hiện nay vào khoảng 1.8 tỉ giây. Ở `float32`, hai số liền nhau trong vùng này cách nhau 128, nên các sự kiện trong cùng một phút có thể thành trùng nhau.

```python
import numpy as np

t = np.array([1_760_000_000, 1_760_000_030], dtype=np.int64)  # cách nhau 30 giây
print(np.diff(t.astype(np.float32)))  # [0.]
print(np.diff((t - t[0]).astype(np.float32)))  # [30.]
```

Trừ mốc đầu chuỗi khi dữ liệu còn ở kiểu số nguyên, rồi mới đổi sang `float32`. Với RoPE, trừ cùng một mốc không làm đổi attention, vì attention chỉ phụ thuộc hiệu hai thời điểm.

## Ảnh

Trải ảnh thành một hàng sẽ khiến hai ô kề nhau theo chiều dọc trở thành rất xa. RoPE hai chiều giữ riêng hai tọa độ. Phiên bản chia trục, dùng nửa số kênh cho mỗi trục, đơn giản và phổ biến, nhưng một đầu attention khó nhắm vào hai ô nằm chéo nhau. Mô hình nhiều đầu và nhiều lớp có thể bù một phần.

Khi đổi độ phân giải, nên đánh giá lại trên đúng độ phân giải triển khai. Nội suy bảng vị trí giúp mô hình chạy được, nhưng chưa bảo đảm chất lượng giữ nguyên.

Nguồn: [Zeng et al. (2022)](https://arxiv.org/abs/2205.13504). Cơ sở toán học: [bài A1](../a-nen-tang/01-doi-xung-hoan-vi.md) về hoán vị, [bài B1](../b-tuyet-doi/01-sinusoidal.md) về tần số, [bài D5](../d-rope/05-nhieu-chieu.md) về nhiều chiều.
