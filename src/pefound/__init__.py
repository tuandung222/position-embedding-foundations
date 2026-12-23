"""Code kiểm chứng cho bài giảng về position embedding.

Quy ước dùng trong toàn repo:

- Chỉ số vị trí bắt đầu từ 0, ``m`` là vị trí của query, ``n`` là vị trí của key.
- Khoảng cách tương đối là ``delta = m - n`` (dương khi key nằm trước query).
- Ma trận dữ liệu có mỗi hàng là một token, tức ``X.shape == (L, d)``.
"""
