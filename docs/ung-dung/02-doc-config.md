# Đọc config và chọn mô hình

## Các trường cần xem

Mở `config.json` trên trang của mô hình. Những trường sau quyết định cách mô hình xử lý vị trí.

| Trường | Ý nghĩa | Điều cần để ý |
|---|---|---|
| `max_position_embeddings` | Độ dài tối đa theo cấu hình | Có thể đã tính cả phần kéo dài, chưa chắc là độ dài huấn luyện |
| `position_embedding_type` | Kiểu vị trí của các mô hình kiểu BERT | `absolute` là bảng học được, không dùng quá kích thước bảng |
| `rope_theta` | Base của RoPE | Base lớn thì có nhiều kênh quay chậm hơn |
| `rope_scaling` hoặc `rope_parameters` | Cách kéo dài ngữ cảnh | Thiếu trường này nghĩa là không kéo dài |
| `original_max_position_embeddings` | Độ dài trước khi kéo dài | Mốc để tính hệ số kéo dài thật |
| `factor` | Hệ số kéo dài | Hệ số 4 trên nền 32K cho khoảng 131K token |

Bản mới của Transformers gom các thiết lập RoPE vào `rope_parameters`. Nhiều mô hình đã phát hành vẫn ghi `rope_theta` và `rope_scaling` riêng, trong đó tên kiểu có thể là `type` hoặc `rope_type`. Khi dùng thư viện khác, chẳng hạn vLLM, cần kiểm tra tài liệu của đúng phiên bản đang chạy.

## Ví dụ với Qwen2.5-7B-Instruct

Đoạn code dưới dùng bốn giá trị lấy từ [config.json](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/config.json) của mô hình.

```python
from pefound.practice import rope_report

config = {
    "hidden_size": 3584,
    "num_attention_heads": 28,
    "max_position_embeddings": 32768,
    "rope_theta": 1_000_000.0,
}
print(rope_report(config, target_length=16_000))
print(rope_report(config, target_length=131_072))
```

Kết quả cần đọc ở hai trường cuối:

| Độ dài định dùng | `scale_needed` | `channels_at_risk` |
|---:|---:|---:|
| 16 000 | 1 | 0 trên 64 |
| 131 072 | 4 | 24 trên 64 |

Ở 16 000 token, mô hình nằm trong vùng đã cấu hình. Ở 131 072 token, 24 trên 64 cặp kênh nhận góc quay chưa gặp nếu không bật kéo dài. Trang của mô hình hướng dẫn dùng YaRN với hệ số 4 cho trường hợp này.

`channels_at_risk` là dấu hiệu cảnh báo, chưa phải dự báo độ chính xác. Con số này cũng giả định mô hình được huấn luyện đúng bằng độ dài gốc ghi trong config. Mô hình đã được huấn luyện tiếp ở độ dài lớn hơn thì ít rủi ro hơn.

## Chọn theo tình huống

Bảng này là điểm xuất phát hợp lý, được suy ra từ tính chất của từng phương pháp. Lựa chọn cuối cùng vẫn cần đo.

| Tình huống | Điểm xuất phát | Lý do |
|---|---|---|
| Phân loại câu ngắn, dưới 512 token | Encoder có vị trí tuyệt đối vẫn dùng tốt | Độ dài nằm trong vùng đã học |
| Văn bản dài hơn giới hạn encoder | Chia đoạn, hoặc chọn encoder có ngữ cảnh dài hơn | Bảng vị trí không có giá trị cho phần vượt quá |
| Hỏi đáp trên tài liệu dài | Mô hình RoPE có độ dài gốc đủ lớn, kèm bước lọc đoạn | Tránh phụ thuộc vào kéo dài, giảm token nhiễu |
| Phần lớn yêu cầu ngắn, đôi khi rất dài | Hai cấu hình riêng, chỉ bật kéo dài cho luồng dài | Hệ số cố định có thể ảnh hưởng văn bản ngắn |
| Luồng dữ liệu chỉ cần phần gần nhất | Phương pháp ưu tiên khoảng cách gần như ALiBi, hoặc cửa sổ trượt | Giả định của phương pháp khớp với tác vụ |

Khi hai mô hình cùng công bố 128K, nên ưu tiên thử mô hình có độ dài gốc lớn hơn hoặc có báo cáo huấn luyện ở độ dài lớn. Đây là kinh nghiệm chọn thứ tự thử, không phải bảo đảm về chất lượng.

## Những điều config không cho biết

- Dữ liệu huấn luyện có bao nhiêu văn bản dài.
- Mô hình có được luyện để tìm thông tin ở xa hay không.
- Chất lượng ở từng độ dài trên ngôn ngữ và lĩnh vực đang làm.

Ba điều này chỉ trả lời được bằng báo cáo kỹ thuật và phép đo riêng. Trang [Ngữ cảnh dài và RAG](03-ngu-canh-dai.md) có cách đo.

Cơ sở toán học: [bài D2](../d-rope/02-pho-tan-so.md) về kênh nhanh và kênh chậm, [bài D4](../d-rope/04-keo-dai-ngu-canh.md) về kéo dài ngữ cảnh.
