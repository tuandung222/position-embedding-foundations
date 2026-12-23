# Position Embedding Foundations

Bài giảng tiếng Việt về nền tảng toán học của các phép position embedding trong Transformer: sinusoidal, embedding học được, Shaw, Transformer-XL, T5, ALiBi, KERPLE, RoPE, xPos, Position Interpolation, NTK-aware, YaRN, RoPE nhiều chiều và NoPE.

Mục tiêu là **tự suy ra được** từng công thức từ yêu cầu ban đầu, biết nó đảm bảo điều gì, và biết nó không đảm bảo điều gì. Đọc lướt repo này sẽ không thu được nhiều: mỗi bài mở đầu bằng câu hỏi dự đoán, chứng minh được gập lại để người học tự làm trước, và mỗi định lý đánh số đều có một test chạy được.

## Hai lối đọc

- **Hiểu sâu nền tảng toán học:** bắt đầu từ [Cách học](cach-hoc.md), rồi đi theo lộ trình bên dưới.
- **Dùng cho công việc Data Science:** bắt đầu từ [Dành cho Data Scientist](ung-dung/index.md). Phần này trình bày ý chính, cách đọc config, cách đo và các lỗi thường gặp, không yêu cầu đọc chứng minh.

## Ba câu hỏi xuyên suốt

1. Phương pháp này là lời giải của **yêu cầu** nào?
2. Lời giải đó có **duy nhất** không, và nếu không thì còn bậc tự do nào?
3. Khi độ dài vượt quá lúc huấn luyện, **đại lượng nào** đi vào vùng chưa thấy?

## Lộ trình

| Bài | Kết quả chính | Kata |
|---|---|---|
| [A1](a-nen-tang/01-doi-xung-hoan-vi.md) Đối xứng hoán vị | Self-attention đẳng biến hoán vị; một lớp nhân quả vẫn mù thứ tự | 1 |
| [A2](a-nen-tang/02-tinh-tuong-doi.md) Tính tương đối | Sin/cos là hệ quả bắt buộc của bất biến tịnh tiến | 2 |
| [B1](b-tuyet-doi/01-sinusoidal.md) Sinusoidal | Kernel giảm theo $\ln\Delta$; khi nào attention mới thuần tương đối | 3 |
| [B2](b-tuyet-doi/02-hoc-duoc.md) Embedding học được | Vị trí chưa thấy có gradient bằng 0; đo mức độ tương đối | |
| [C1](c-tuong-doi/01-shaw-transformer-xl.md) Shaw, Transformer-XL | Bốn số hạng của logit; mẹo dịch hàng | 4 |
| [C2](c-tuong-doi/02-t5.md) T5 | Bias là phân phối tiên nghiệm; bucket từ sai số tương đối | 5 |
| [C3](c-tuong-doi/03-alibi-kerple.md) ALiBi, KERPLE | Tiêu chuẩn khả tổng, ranh giới $-\ln\Delta$ | 6 |
| [D1](d-rope/01-suy-ra-rope.md) Suy ra RoPE | RoPE là lời giải duy nhất, sai khác cơ sở và tần số | 7 |
| [D2](d-rope/02-pho-tan-so.md) Phổ tần số | RoPE không tự suy giảm theo khoảng cách | 8 |
| [D3](d-rope/03-xpos.md) xPos | Logit về 0 khác attention về 0 | |
| [D4](d-rope/04-keo-dai-ngu-canh.md) PI, NTK, YaRN | Số vòng quay quyết định kênh nào cần sửa | 9 |
| [D5](d-rope/05-nhieu-chieu.md) RoPE nhiều chiều | Mỗi kênh một vector tần số; giới hạn của axial | 10 |
| [E1](e-tong-hop/01-nope.md) Không position embedding | Đếm được nhờ BOS, mù trên chuỗi hằng | |
| [E2](e-tong-hop/02-ban-do.md) Bản đồ so sánh | Mọi phương pháp trong một bảng | |
| [E3](e-tong-hop/03-doc-paper.md) Đọc paper có kiểm chứng | Hai bước chứng minh trong paper gốc cần sửa | |
| [E4](e-tong-hop/04-van-dap.md) Vấn đáp | 24 câu trả lời thành tiếng | |

Thứ tự phụ thuộc: A1 → A2 → B1 là nền chung. Sau đó phần C và phần D độc lập với nhau, trừ bài D3 cần C3. Phần E cần tất cả.

## Kiến thức cần có cho lối đọc toán học

- Đại số tuyến tính: ma trận trực giao, trị riêng, hình chiếu vuông góc.
- Giải tích: tích phân, khai triển Taylor, hội tụ của chuỗi.
- Biết công thức self-attention. Không cần từng huấn luyện mô hình lớn.

Phần đại số nâng cao hơn được chứng minh đầy đủ ở [phụ lục P1](phu-luc/01-dang-chuan.md).

## Bắt đầu

Đọc [Cách học](cach-hoc.md) và làm bài kiểm tra đầu vào ở đó trước khi mở bài A1.
