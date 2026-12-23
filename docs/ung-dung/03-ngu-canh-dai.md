# Ngữ cảnh dài và RAG

## Ba nguyên nhân cần tách riêng

Khi mô hình trả lời sai trên văn bản dài, có ít nhất ba khả năng. Mỗi khả năng cần một cách xử lý khác nhau.

| Nguyên nhân | Dấu hiệu | Cách kiểm tra | Hướng xử lý |
|---|---|---|---|
| Vượt vùng vị trí đã học | Chất lượng giảm mạnh quanh một độ dài nhất định, kể cả câu hỏi dễ | Đọc config, đo theo độ dài | Bật kéo dài phù hợp, hoặc đổi mô hình |
| Quá nhiều token nhiễu | Bỏ bớt đoạn không liên quan thì đúng trở lại | Giữ nguyên câu hỏi, giảm dần số đoạn | Lọc và xếp hạng lại |
| Chỗ đặt thông tin | Cùng độ dài, đổi vị trí đoạn chứa đáp án thì kết quả đổi | Đo theo vị trí | Đưa đoạn quan trọng về đầu hoặc cuối |

Trước cả ba bước này, hãy kiểm tra đoạn chứa đáp án có thật sự nằm trong prompt không. Bước truy hồi bỏ sót hoặc văn bản bị cắt đều cho triệu chứng rất giống nhau.

## Tác động của lượng nhiễu

```python
from pefound.practice import target_weight

for noise in (4_000, 32_000):
    print(noise, round(target_weight(gap=10, distractors=noise), 3))
# 4000 0.846
# 32000 0.408
```

Tăng nhiễu gấp 8 thì token đích cần thêm khoảng 2.1 đơn vị logit ($\ln 8$) để giữ nguyên trọng số. Mô hình đủ mạnh có thể bù được phần này, nhờ nhiều lớp và nhiều đầu attention. Mục đích của phép tính là cho thấy vì sao việc lọc đoạn có tác dụng.

## Thiết kế phép đo

Đo trên một lưới hai chiều: **độ dài** và **vị trí của đoạn chứa đáp án**.

1. Lấy 100 đến 200 câu hỏi từ tác vụ thật, mỗi câu có đoạn chứa đáp án.
2. Thêm đoạn nhiễu lấy từ cùng kho tài liệu để đạt các độ dài 4K, 16K, 32K và cao hơn nếu cần.
3. Với mỗi độ dài, đặt đoạn đáp án ở 0%, 25%, 50%, 75% và 100% văn bản.
4. Dùng **cùng một bộ câu hỏi** ở mọi ô để so sánh theo cặp.
5. Thêm một ô đối chứng chỉ có đoạn đáp án, không có nhiễu.

Ô đối chứng rất quan trọng. Nếu mô hình đã sai ở đó thì lỗi không nằm ở độ dài.

Hai loại câu hỏi nên có đủ:

- **Trùng từ khóa** với đoạn đáp án. Loại này dễ, và nhiều mô hình đạt gần tối đa.
- **Diễn đạt khác** với đoạn đáp án. Loại này gần với câu hỏi thật của người dùng hơn, và là chỗ NoLiMa thấy kết quả giảm mạnh.

## Số mẫu cần thiết

Mỗi ô có ít mẫu thì chênh lệch nhìn thấy có thể chỉ là ngẫu nhiên. Với cùng độ chính xác 80%:

```python
from pefound.practice import wilson_interval

for n in (20, 50, 200):
    low, high = wilson_interval(correct=int(0.8 * n), total=n)
    print(n, f"{low:.0%} đến {high:.0%}")
# 20 58% đến 92%
# 50 67% đến 89%
# 200 74% đến 85%
```

Với 20 câu mỗi ô, 80% và 65% chưa đủ để kết luận là khác nhau. So sánh theo cặp trên cùng câu hỏi, chẳng hạn bằng kiểm định McNemar hoặc bootstrap theo câu hỏi, thường nhạy hơn so sánh hai khoảng tin cậy rời nhau.

## Đọc kết quả

| Kết quả trên lưới | Diễn giải hợp lý |
|---|---|
| Giảm đều theo độ dài, ít phụ thuộc vị trí | Ảnh hưởng của lượng nhiễu hoặc giới hạn chung của mô hình |
| Giảm ở giữa, tốt ở hai đầu | Hiệu ứng vị trí trong prompt |
| Đoạn đáp án càng xa câu hỏi càng kém | Mô hình ưu tiên phần gần |
| Giảm đột ngột sau một độ dài | Kiểm tra độ dài gốc, cấu hình kéo dài và việc cắt văn bản |
| Sai cả ở ô đối chứng | Lỗi không do ngữ cảnh dài |

Các diễn giải này là giả thuyết để kiểm tra tiếp. Một hình dạng kết quả có thể có nhiều nguyên nhân.

## Lựa chọn giữa RAG và đưa toàn bộ tài liệu

- **Đưa toàn bộ** phù hợp khi tài liệu nằm trong độ dài đã đo là dùng tốt, hoặc khi câu trả lời cần tổng hợp nhiều phần.
- **RAG** phù hợp khi câu trả lời nằm ở vài đoạn, kho tài liệu lớn hoặc thay đổi thường xuyên.
- **Kết hợp** cũng là lựa chọn tốt: truy hồi rộng, xếp hạng lại, rồi giữ số đoạn ít nhất mà độ chính xác không giảm.

Số đoạn đưa vào prompt là một siêu tham số. Nên vẽ độ chính xác theo số đoạn thay vì lấy tối đa cửa sổ cho phép.

Nguồn: [Liu et al. (2023)](https://arxiv.org/abs/2307.03172) về vị trí trong prompt, [Hsieh et al. (2024)](https://arxiv.org/abs/2404.06654) và [Modarressi et al. (2025)](https://arxiv.org/abs/2502.05167) về đo ngữ cảnh dài. Cơ sở toán học ở [Mệnh đề D4.4](../d-rope/04-keo-dai-ngu-canh.md).
