# Ký hiệu và thuật ngữ

## Ký hiệu

| Ký hiệu | Nghĩa |
|---|---|
| $L$, $L_{\max}$ | độ dài chuỗi, số vị trí tối đa của bảng embedding |
| $d$, $d_k$ | số chiều; trong phần D, $d$ là số chiều của một đầu attention |
| $m$, $n$ | vị trí của query, vị trí của key, đánh số từ 0 |
| $\Delta = m-n$ | khoảng cách tương đối, dương khi key đứng trước query |
| $q_m, k_n, v_n$ | query, key, value |
| $s$, $\alpha_{mn}$ | logit, trọng số attention sau softmax |
| $\omega_k$, $\theta_k$ | tần số của cặp kênh $k$ (sinusoidal, RoPE), $k=0,\dots,d/2-1$ |
| $b$ | base của tần số khi đứng một mình; $b(\Delta)$ là bias theo khoảng cách |
| $R(\alpha)$ | phép quay phẳng góc $\alpha$ |
| $Q$ | ma trận trực giao dịch một vị trí |
| $r_k = L\theta_k/2\pi$ | số vòng kênh $k$ quay trong cửa sổ huấn luyện |
| $T_D(L)$ | khối lượng attention ở khoảng cách từ $D$ trở lên khi ngữ cảnh dài $L$ |

Trong bài D4, $s$ là tỉ lệ kéo dài ngữ cảnh $L'/L$. Các bài khác dùng $s$ cho logit.

## Thuật ngữ

| Tiếng Việt | Tiếng Anh | Giải thích ngắn |
|---|---|---|
| bất biến | invariant | $f(gx) = f(x)$ |
| đẳng biến | equivariant | $f(gx) = g f(x)$ |
| bất biến tịnh tiến | shift-invariant | không đổi khi cộng cùng một lượng vào mọi vị trí |
| song affine | biaffine | affine theo từng biến khi cố định biến kia |
| mask nhân quả | causal mask | query chỉ nhìn các key không đứng sau nó |
| đa tập hợp | multiset | tập hợp có tính số lần lặp, không tính thứ tự |
| đồng cấu | homomorphism | $\rho(a+b) = \rho(a)\rho(b)$ |
| xác định dương có điều kiện | conditionally positive definite | dạng toàn phương không âm trên các hệ số có tổng bằng 0 |
| khả tổng | summable | chuỗi $\sum e^{b(\Delta)}$ hội tụ |
| nội suy, ngoại suy | interpolation, extrapolation | trong, ngoài miền đã huấn luyện |
