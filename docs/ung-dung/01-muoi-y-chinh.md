# Mười ý chính

Mỗi ý gồm ba phần: nội dung, hệ quả khi làm việc, và căn cứ.

## 1. Attention không tự biết thứ tự

Bỏ position embedding khỏi một encoder kiểu BERT thì "chó cắn người" và "người cắn chó" cho cùng một tập vector. Lấy trung bình các vector đó sẽ ra hai embedding câu giống hệt nhau.

**Khi làm việc.** Thứ tự là thông tin phải chủ động đưa vào. Nếu dữ liệu là một tập hợp không có thứ tự, chẳng hạn danh sách sản phẩm trong giỏ hàng, thì bỏ position embedding lại là lựa chọn đúng.

**Căn cứ.** [Định lý A1.1](../a-nen-tang/01-doi-xung-hoan-vi.md).

## 2. Mỗi phương pháp là một giả định về dữ liệu

Vị trí tuyệt đối giả định "đứng thứ mấy" có ý nghĩa. Vị trí tương đối giả định chỉ khoảng cách mới có ý nghĩa. ALiBi còn giả định thêm rằng token gần quan trọng hơn token xa.

**Khi làm việc.** Hỏi về dữ liệu trước khi hỏi về mô hình. Với một biểu mẫu có cấu trúc cố định, vị trí tuyệt đối có ích. Với văn bản dài, khoảng cách thường hợp lý hơn.

**Căn cứ.** [Bài A2](../a-nen-tang/02-tinh-tuong-doi.md), [bảng so sánh E2](../e-tong-hop/02-ban-do.md).

## 3. Vị trí chưa được học thì mô hình không báo lỗi

Với embedding vị trí học được, một vị trí chưa từng xuất hiện khi huấn luyện vẫn giữ giá trị khởi tạo. Mô hình nhận vector vô nghĩa đó và vẫn trả ra kết quả.

**Khi làm việc.** So phân phối độ dài của tập huấn luyện với dữ liệu thật. Fine-tune trên văn bản 100 token rồi chạy trên văn bản 500 token là một rủi ro cần đo, kể cả khi mô hình "hỗ trợ 512 token".

**Căn cứ.** [Mệnh đề B2.1](../b-tuyet-doi/02-hoc-duoc.md).

## 4. Chạy được ở độ dài lớn chưa có nghĩa là dùng được thông tin ở xa

ALiBi trừ điểm token theo khoảng cách. Ở đầu attention trừ nhẹ nhất trong bộ 8 đầu, token cách 4096 bước đã bị giảm trọng số khoảng chín triệu lần nếu nội dung ngang nhau. Mô hình ổn định trên văn bản dài vì gần như bỏ qua phần xa.

**Khi làm việc.** Perplexity ổn định theo độ dài không đủ làm bằng chứng. Cần thêm một bài đo buộc mô hình phải lấy thông tin ở đầu văn bản.

**Căn cứ.** [Hệ quả C3.2](../c-tuong-doi/03-alibi-kerple.md).

## 5. RoPE không tự ưu tiên token gần

Nhiều bài viết nói RoPE làm attention giảm dần theo khoảng cách. Điều đó chỉ đúng khi query và key vốn đã khớp nhau ở khoảng cách 0. Nói chung, mô hình có thể học để nhìn mạnh nhất vào token cách 600 bước.

**Khi làm việc.** Khi mô hình RoPE bỏ sót thông tin ở xa, đừng mặc định công thức vị trí là nguyên nhân. Dữ liệu huấn luyện và lượng token nhiễu là hai nghi vấn cần kiểm tra trước.

**Căn cứ.** [Định lý D2.1 và Mệnh đề D2.2](../d-rope/02-pho-tan-so.md).

## 6. Thêm ngữ cảnh là thêm đối thủ

Softmax chia đúng 100% trọng số cho mọi token. Giả sử token cần tìm hơn mỗi token nhiễu 10 đơn vị logit:

| Số token nhiễu | Trọng số vào token cần tìm |
|---:|---:|
| 500 | 97.8% |
| 4 000 | 84.6% |
| 32 000 | 40.8% |
| 128 000 | 14.7% |

Đây là mô hình đơn giản với một đầu attention và các token nhiễu giống nhau, nên các con số chỉ dùng để thấy xu hướng.

**Khi làm việc.** Lọc bớt đoạn không liên quan có lợi ngay cả khi mọi thứ vẫn vừa cửa sổ ngữ cảnh. Bước xếp hạng lại trong RAG vì thế vẫn có giá trị với mô hình có ngữ cảnh rất dài.

**Căn cứ.** [Mệnh đề D4.4](../d-rope/04-keo-dai-ngu-canh.md).

## 7. Kéo dài ngữ cảnh luôn có đánh đổi

Position Interpolation nén mọi vị trí lại cho vừa vùng đã học, nên các token kề nhau trở nên khó phân biệt hơn. YaRN chỉ nén những kênh thật sự cần, nên giữ được thông tin ở gần tốt hơn. Cả hai paper đều dùng thêm bước tinh chỉnh ngắn để đạt kết quả tốt.

**Khi làm việc.** Chỉ bật khi cần văn bản dài, và luôn đo lại trên văn bản ngắn sau khi bật.

**Căn cứ.** [Bài D4](../d-rope/04-keo-dai-ngu-canh.md); [trang mô hình Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) cũng cảnh báo YaRN hệ số cố định có thể làm giảm chất lượng trên văn bản ngắn.

## 8. Độ dài công bố khác độ dài dùng được

RULER đo 17 mô hình đều công bố từ 32K token trở lên, và chỉ khoảng một nửa giữ được chất lượng đạt yêu cầu ở 32K. NoLiMa dùng câu hỏi ít trùng từ với đoạn chứa đáp án: 11 trên 13 mô hình mất hơn một nửa kết quả khi ngữ cảnh lên 32K.

**Khi làm việc.** Coi con số trên trang mô hình là giới hạn kỹ thuật. Độ dài dùng được phải đo trên tác vụ của mình.

**Căn cứ.** [Hsieh et al. (2024)](https://arxiv.org/abs/2404.06654), [Modarressi et al. (2025)](https://arxiv.org/abs/2502.05167). Hai paper này được công bố trước nhiều mô hình mới, nên cần đo lại với mô hình đang dùng.

## 9. Chỗ đặt thông tin trong prompt có ảnh hưởng

Liu et al. thấy độ chính xác thường cao nhất khi đoạn chứa đáp án nằm ở đầu hoặc cuối, và thấp hơn khi nằm giữa. Với GPT-3.5-Turbo, mức giảm có lúc vượt 20%. Mức độ khác nhau nhiều giữa các mô hình. Paper không kết luận position embedding là nguyên nhân.

**Khi làm việc.** Đặt đoạn quan trọng nhất ở đầu hoặc cuối là một mặc định hợp lý. Sau đó đo theo từng vị trí để biết mô hình đang dùng có bị ảnh hưởng không.

**Căn cứ.** [Liu et al. (2023)](https://arxiv.org/abs/2307.03172).

## 10. Toán cho biết giới hạn, thí nghiệm cho biết chất lượng

Các định lý trong repo cho biết một phương pháp có thể hoặc không thể làm gì. Chúng không cho biết phương pháp nào có điểm cao hơn trên một bộ dữ liệu cụ thể.

**Khi làm việc.** Dùng lý thuyết để loại phương án không phù hợp và chọn thứ cần đo. Quyết định cuối cùng dựa vào kết quả đo.

**Căn cứ.** [Mục 3, bài E2](../e-tong-hop/02-ban-do.md).
