# Position Embedding Foundations

Bài giảng tiếng Việt về nền tảng toán học của các phép position embedding trong Transformer: sinusoidal, embedding học được, Shaw, Transformer-XL, T5, ALiBi, KERPLE, RoPE, xPos, Position Interpolation, NTK-aware, YaRN, RoPE nhiều chiều và NoPE.

Mục tiêu là tự suy ra được từng công thức từ yêu cầu ban đầu, biết nó đảm bảo điều gì và không đảm bảo điều gì.

- **14 bài phân tích phương pháp và tổng hợp, 1 bài đọc paper có kiểm chứng, 24 câu vấn đáp, 2 phụ lục.** Mỗi bài có câu hỏi dự đoán, định lý kèm chứng minh gập lại, phần hiểu sai thường gặp và bài tập có lời giải.
- **Mỗi định lý đánh số có ít nhất một test cùng số hiệu.** Định lý D1.1 nằm ở `test_D1_1_*`. CI kiểm tra không định lý nào thiếu test.
- **Phần riêng cho Data Scientist.** Năm trang về ý chính, đọc config, ngữ cảnh dài và RAG, dữ liệu ngoài văn bản, lỗi thường gặp. Không yêu cầu đọc chứng minh. Bắt đầu ở [docs/ung-dung/index.md](docs/ung-dung/index.md).
- **10 kata viết code.** Test chấm bằng tính chất toán học, không so với đáp án cố định.

## Bắt đầu

Cần Python 3.11 đến 3.13 và [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
```

Xem trang bài giảng tại http://127.0.0.1:8000/position-embedding-foundations/:

```bash
uv run mkdocs serve
```

Kiểm chứng mọi định lý:

```bash
uv run pytest
```

Chấm bài làm trong `katas/bai_lam.py` (kata chưa làm được bỏ qua):

```bash
uv run pytest katas
```

## Cấu trúc

```text
docs/               bài giảng (MkDocs), lời giải, phụ lục
src/pefound/        code tối giản cho từng phương pháp, chỉ dùng numpy và scipy
tests/              test cho từng định lý, và test đối chiếu bài giảng với code
katas/bai_lam.py    khung bài làm
katas/solutions/    lời giải tham khảo
scripts/so_lieu.py  in lại số liệu chính trong bài
scripts/ve_hinh.py  vẽ lại các hình
```

## Báo lỗi

Bài [E3](docs/e-tong-hop/03-doc-paper.md) có quy trình kiểm tra một khẳng định toán học. Áp dụng quy trình đó cho chính repo này và mở issue khi tìm thấy lỗi.

## Giấy phép

[CC BY 4.0](LICENSE). Các paper được trích dẫn thuộc về tác giả của chúng, danh sách ở [docs/phu-luc/tai-lieu.md](docs/phu-luc/tai-lieu.md).
