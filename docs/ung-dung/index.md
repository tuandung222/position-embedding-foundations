# Dành cho Data Scientist

Dành cho người dùng, đánh giá và tinh chỉnh mô hình mà không cần tự chứng minh định lý. Đọc xong sẽ làm được ba việc: hiểu position embedding ảnh hưởng gì tới kết quả, đọc được cấu hình mô hình, và biết phải đo gì trước khi tin một con số quảng cáo.

Kiến thức cần có: biết attention là trung bình có trọng số giữa các token, đọc được Python và numpy.

## Các trang

| Trang | Dùng khi |
|---|---|
| [Mười ý chính](01-muoi-y-chinh.md) | Cần nắm nhanh toàn bộ chủ đề |
| [Đọc config và chọn mô hình](02-doc-config.md) | Chọn mô hình, bật ngữ cảnh dài |
| [Ngữ cảnh dài và RAG](03-ngu-canh-dai.md) | Thiết kế prompt, đánh giá mô hình ở văn bản dài |
| [Dữ liệu ngoài văn bản](04-du-lieu-khac.md) | Chuỗi thời gian, log sự kiện, dữ liệu bảng, ảnh |
| [Lỗi thường gặp](05-loi-thuong-gap.md) | Kết quả lạ sau khi đổi batch, độ dài hoặc thư viện |

## Bốn khái niệm đủ dùng

- **Logit attention**: điểm khớp giữa hai token trước softmax. Điểm cao hơn thì được chú ý nhiều hơn.
- **Vị trí tuyệt đối và tương đối**: "token thứ 57" và "token cách đây 3 bước". BERT dùng loại thứ nhất. Phần lớn mô hình ngôn ngữ mở gần đây dùng RoPE, thuộc loại thứ hai.
- **Kênh nhanh và kênh chậm của RoPE**: RoPE quay từng cặp số trong vector theo vị trí. Cặp quay nhanh phân biệt các token đứng gần nhau, cặp quay chậm gần như chỉ mang nội dung.
- **Độ dài huấn luyện**: độ dài mô hình thật sự được học. Con số này có thể nhỏ hơn nhiều so với độ dài tối đa được công bố.

## Đọc thêm khi cần

Mỗi ý trong phần này đều ghi căn cứ. Căn cứ là một định lý trong repo, một paper, hoặc tài liệu của thư viện. Chỗ nào là kinh nghiệm hay lựa chọn hợp lý mà chưa được chứng minh thì ghi rõ như vậy.

Các bài từ A1 đến E1 cũng có một hộp gập **Ý chính cho người làm ứng dụng** ở đầu bài. Có thể chỉ đọc các hộp đó rồi quay lại phần toán khi gặp vấn đề cụ thể.
