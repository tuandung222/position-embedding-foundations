# P2. Kernel xác định dương có điều kiện

Phụ lục này hoàn tất phần 3 của [Định lý C3.3](../c-tuong-doi/03-alibi-kerple.md): $-|x-y|^p$ với $0<p\le2$ và $-\ln(1+r|x-y|)$ là CPD. Nhắc lại: $\tilde k$ đối xứng là CPD nếu $\sum_{i,j}c_ic_j\tilde k(x_i,x_j)\ge0$ với mọi $c$ có tổng bằng 0, và là PD nếu bất đẳng thức đúng với mọi $c$.

!!! theorem "Bổ đề P2.1"
    Nếu $\psi(x,y) = \lVert\phi(x)-\phi(y)\rVert^2$ thì với mọi $s\ge0$, $e^{-s\psi}$ là PD. Do đó $-(1-e^{-s\psi})$ là CPD.

??? proof "Chứng minh"
    $e^{-s\psi(x,y)} = e^{-s\lVert\phi(x)\rVert^2}\;e^{2s\langle\phi(x),\phi(y)\rangle}\;e^{-s\lVert\phi(y)\rVert^2}$. Thừa số giữa là $\sum_j\frac{(2s)^j}{j!}\langle\phi(x),\phi(y)\rangle^j$. Lũy thừa từng phần tử của kernel PD là PD (định lý tích Schur), tổng với hệ số không âm và giới hạn của các kernel PD là PD. Nhân với $g(x)g(y)$ giữ tính PD, vì chỉ thay $c_i$ bằng $c_ig(x_i)$.

    Trừ hằng số 1 không đổi giá trị dạng toàn phương khi $\sum c_i=0$, nên $e^{-s\psi}-1$ là CPD. $\blacksquare$

!!! theorem "Định lý P2.2"
    Với $\psi$ như trên, các kernel sau là CPD:

    1. $-\psi^{a}$ với $0<a\le1$.
    2. $-\ln(1+r\psi)$ với $r>0$.

??? proof "Chứng minh"
    Tính CPD được giữ khi lấy tổng hoặc tích phân với trọng số không âm. Chỉ cần viết hai hàm này thành tích phân của $1-e^{-s\psi}$.

    **Phần 1.** Với $0<a<1$ và $u\ge0$, đổi biến $s\to s/u$ cho
    $\displaystyle\int_0^\infty\frac{1-e^{-su}}{s^{1+a}}\,ds = C\,u^a$ với $C = \int_0^\infty\frac{1-e^{-s}}{s^{1+a}}ds$, dương và hữu hạn. Vậy $-\psi^a = -\frac1C\int_0^\infty(1-e^{-s\psi})\frac{ds}{s^{1+a}}$. Trường hợp $a=1$ là phần 1 của Định lý C3.3.

    **Phần 2.** Tích phân Frullani cho $\displaystyle\int_0^\infty(1-e^{-sru})\frac{e^{-s}}{s}\,ds = \ln(1+ru)$. $\blacksquare$

**Áp dụng.**

- $\psi(x,y) = (x-y)^2$, phần 1: $-|x-y|^{2a}$ là CPD với $0<2a\le2$.
- $\psi(x,y) = |x-y|$ (hàm bậc thang ở Định lý C3.3), phần 2: $-\ln(1+r|x-y|)$ là CPD.

Kiểm chứng: `test_P2_1_*`, `test_P2_2_*` và `test_C3_3_*`.
