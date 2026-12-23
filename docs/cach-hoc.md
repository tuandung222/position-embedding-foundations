# Cách học

Trang này dành cho lối đọc toán học. Người chỉ cần phần ứng dụng có thể đi thẳng tới [Dành cho Data Scientist](ung-dung/index.md).

## Quy trình cho mỗi bài

Mỗi bài cần khoảng hai đến ba buổi, không học một mạch.

1. **Dự đoán.** Trả lời các câu hỏi đầu bài ra giấy, kèm mức tự tin. Sai cũng ghi lại, vì chỗ sai mà tự tin cao là chỗ cần học nhất. Chưa mở hộp **Ý chính cho người làm ứng dụng**, vì hộp này có thể lộ đáp án.
2. **Đọc phát biểu, gấp chứng minh.** Đọc đến một định lý thì dừng. Tự chứng minh ít nhất 15 phút. Bí thì mở phần gợi ý, thêm 10 phút nữa mới mở chứng minh.
3. **Làm kata.** Viết code từ trí nhớ trong `katas/bai_lam.py`. Test kiểm tra tính chất toán học, không so với một đáp án cố định.
4. **Làm bài tập.** Ít nhất một bài mức Trung bình. Viết lời giải đầy đủ trước khi mở phần Lời giải.
5. **Giảng lại.** Một ngày sau, trình bày lại kết quả chính trong 3 phút, không nhìn tài liệu. Vấp ở đâu thì quay lại đúng chỗ đó.

## Quy tắc

- Không nhờ mô hình ngôn ngữ chứng minh hộ hay viết kata hộ. Dùng nó để **phản biện** lời giải đã viết xong thì được.
- Không chép công thức vào ghi chú nếu chưa suy ra được nó.
- Khi đọc một khẳng định, hỏi: đây là định lý, là kết quả đo, hay là lời giải thích sau khi đã có kết quả? Repo này cố gắng ghi rõ từng loại. Chỗ nào chưa rõ là chỗ cần nghi ngờ.

## Chạy code

```bash
uv sync
```

```bash
uv run pytest
```

```bash
uv run pytest katas
```

Lệnh thứ hai kiểm chứng mọi định lý trong bài giảng. Lệnh thứ ba chấm bài làm, kata chưa làm sẽ được bỏ qua. Khi cần đối chiếu định lý với test, tìm theo số hiệu: Định lý D1.1 nằm ở `test_D1_1_*`.

## Bài kiểm tra đầu vào

Làm trong 20 phút, không tra cứu. Mục đích là biết mình đang ở đâu.

1. $Q$ trực giao. Chứng minh $\lVert Qx\rVert = \lVert x\rVert$ và mọi trị riêng của $Q$ có mô-đun 1.
2. Viết ma trận quay phẳng góc $\alpha$. Kiểm tra $R(\alpha)R(\beta) = R(\alpha+\beta)$.
3. $\sum_{n\ge1}n^{-r}$ hội tụ khi nào? Chứng minh bằng tiêu chuẩn tích phân.
4. Cộng cùng một hằng số vào mọi logit của một hàng thì softmax thay đổi thế nào?
5. $P$ là ma trận hoán vị. $PX$ và $XP^\top$ làm gì với $X$?

??? tip "Cách đọc kết quả"
    - Sai câu 1 hoặc 2: đọc [phụ lục P1](phu-luc/01-dang-chuan.md) trước bài A2.
    - Sai câu 3: ôn lại chuỗi số trước bài C3.
    - Sai câu 4 hoặc 5: viết ra trường hợp $L=3$ bằng tay trước bài A1.

## Mẫu nhật ký

```text
Bài:                      Ngày:
Dự đoán (kèm % tự tin):
Kết quả đối chiếu:
Định lý tự chứng minh được / bí ở bước nào:
Kata: qua / chưa, mất bao lâu:
Giảng lại sau 1 ngày, vấp ở:
Một câu hỏi còn mở:
```
