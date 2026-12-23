# Lỗi thường gặp

Các lỗi về vị trí thường không làm chương trình dừng. Chúng chỉ làm kết quả kém đi, nên cần chủ động kiểm tra.

## Bảng tra cứu

| Triệu chứng | Nghi vấn | Cách kiểm tra |
|---|---|---|
| Chạy batch khác chạy từng câu | Padding và `position_ids` | So logit của cùng một câu ở hai cách chạy |
| Kém ở phần cuối văn bản dài | Bị cắt khi tokenize | Đếm tỉ lệ văn bản vượt `max_length` |
| Báo lỗi chỉ số khi văn bản dài | Vượt bảng vị trí học được | So độ dài với `max_position_embeddings` |
| Kém sau khi đổi thư viện phục vụ | Cấu hình RoPE bị bỏ qua hoặc đọc khác | In cấu hình đã nạp, so logit trên vài câu mẫu |
| Văn bản ngắn kém đi sau khi bật ngữ cảnh dài | Hệ số kéo dài cố định | So điểm trên tập văn bản ngắn, bật và tắt |
| Fine-tune tốt, triển khai kém | Phân phối độ dài khác nhau | Vẽ hai phân phối độ dài, đo theo nhóm độ dài |

## Padding bên trái

Khi sinh văn bản theo batch, câu ngắn thường được đệm bên trái. Token thật đầu tiên khi đó có thể nằm ở vị trí 7 thay vì 0. Hai loại mô hình phản ứng khác nhau, với điều kiện phần đệm đã được che đúng bằng `attention_mask`:

- **RoPE và các phương pháp tương đối:** mọi token cùng dịch 7 bước nên khoảng cách không đổi, attention cũng không đổi, ngoài sai số làm tròn.
- **Vị trí tuyệt đối học được:** mỗi token nhận một vector vị trí khác, nên kết quả thay đổi.

```python
import numpy as np
from pefound.absolute import geometric_frequencies
from pefound.attention import softmax
from pefound.rotary import rope

rng = np.random.default_rng(0)
q, k = rng.normal(size=(2, 5, 16))
table = rng.normal(size=(64, 16))  # bảng vị trí học được
freqs = geometric_frequencies(16)


def attn_rope(start):
    pos = np.arange(5) + start
    return softmax(rope(q, pos, freqs) @ rope(k, pos, freqs).T / 4)


def attn_learned(start):
    e = table[start : start + 5]
    return softmax((q + e) @ (k + e).T / 4)


print("RoPE   :", np.abs(attn_rope(0) - attn_rope(7)).max().round(6))
print("Học được:", np.abs(attn_learned(0) - attn_learned(7)).max().round(3))
```

Trong Transformers, nếu gọi trực tiếp `model(...)` mà không truyền `position_ids`, BERT và LLaMA đều đánh số từ 0 theo cột và không xét `attention_mask`. Khi tự viết vòng lặp suy luận với mô hình vị trí tuyệt đối, nên truyền `position_ids` tính từ mask:

```text
position_ids = attention_mask.long().cumsum(-1) - 1
position_ids = position_ids.masked_fill(attention_mask == 0, 0)
```

## Văn bản bị cắt

`truncation=True` giúp chương trình chạy mà không báo lỗi, và cũng âm thầm bỏ phần vượt quá. Nên ghi lại ba con số cho mỗi tập dữ liệu: độ dài trung vị, phân vị 95 và tỉ lệ văn bản bị cắt. Nếu nhãn phụ thuộc phần cuối văn bản, tỉ lệ bị cắt giải thích được nhiều lỗi hơn lựa chọn mô hình.

## Dùng lại cache

Cache của một đoạn văn bản thường chỉ dùng lại được khi đoạn đó là **phần đầu giống hệt nhau** của hai prompt. Đưa cùng một đoạn vào giữa prompt khác thì cả vị trí lẫn nội dung đứng trước đều đổi, nên cache cũ không còn đúng.

Vì vậy, nên đặt phần cố định như chỉ dẫn hệ thống và ví dụ mẫu ở đầu, phần thay đổi theo yêu cầu ở cuối. Cách này đôi khi mâu thuẫn với việc sắp xếp đoạn quan trọng lên đầu. Khi đó cần cân nhắc giữa chi phí và độ chính xác bằng số đo.

## Danh sách kiểm tra trước khi triển khai

- [ ] Phân phối độ dài của dữ liệu thật đã được so với dữ liệu fine-tune.
- [ ] Tỉ lệ văn bản bị cắt đã được ghi lại.
- [ ] Chạy batch và chạy từng câu cho kết quả gần như nhau.
- [ ] Độ chính xác đã được đo theo nhóm độ dài, không chỉ lấy trung bình chung.
- [ ] Nếu bật kéo dài ngữ cảnh, tập văn bản ngắn đã được đo lại.
- [ ] Cấu hình RoPE mà thư viện phục vụ thật sự nạp đã được in ra và đối chiếu.

Căn cứ: [Định lý D1.1](../d-rope/01-suy-ra-rope.md) về tính tương đối của RoPE, [bài B2](../b-tuyet-doi/02-hoc-duoc.md) về bảng học được. Cách đánh số mặc định lấy từ mã nguồn [BERT](https://github.com/huggingface/transformers/blob/main/src/transformers/models/bert/modeling_bert.py) và [LLaMA](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py) trong Transformers, đọc vào tháng 12/2026.
