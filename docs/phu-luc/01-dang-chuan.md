# P1. Dạng chuẩn của ma trận trực giao

Hai định lý ở đây là công cụ đại số duy nhất mà phần A và D dùng tới.

!!! theorem "Định lý P1.1"
    Mọi ma trận trực giao thực $Q\in O(d)$ viết được dưới dạng $Q = B\Lambda B^\top$ với $B$ trực giao và $\Lambda$ chéo khối, gồm các khối quay $R(\theta_k)$ cỡ $2\times2$ và các phần tử $\pm1$.

??? proof "Chứng minh"
    Quy nạp theo $d$. Trường hợp $d=1$: $Q=\pm1$.

    **Tìm một không gian con bất biến nhỏ.** $S = Q+Q^\top$ đối xứng nên có vector riêng thực $v$, $\lVert v\rVert=1$, $Sv=\mu v$. Nhân với $Q$ và dùng $QQ^\top=I$: $Q^2v = \mu Qv-v$. Vậy $U = \mathrm{span}\{v,Qv\}$ bất biến qua $Q$, và $\dim U\in\{1,2\}$.

    **Phần bù cũng bất biến.** $Q$ khả nghịch và $U$ hữu hạn chiều nên $QU=U$, suy ra $Q^\top U=U$. Với $w\perp U$ và $u\in U$: $\langle Qw,u\rangle = \langle w,Q^\top u\rangle = 0$. Vậy $QU^\perp\subseteq U^\perp$.

    **Dạng của $Q$ trên $U$.** Nếu $\dim U=1$ thì $Qv=\pm v$. Nếu $\dim U=2$, $Q|_U$ là ma trận trực giao $2\times2$: hoặc là phép quay, hoặc là phép phản xạ, mà phản xạ thì chéo hóa được thành $\mathrm{diag}(1,-1)$.

    Áp dụng giả thiết quy nạp cho $Q|_{U^\perp}$ rồi ghép các cơ sở trực chuẩn lại. $\blacksquare$

!!! theorem "Định lý P1.2 (họ giao hoán)"
    Nếu $Q_1,\dots,Q_N\in O(d)$ đôi một giao hoán thì tồn tại **một** cơ sở trực chuẩn $B$ đưa tất cả về dạng chéo khối cùng lúc, mỗi khối $2\times2$ là phép quay, các phần tử còn lại là $\pm1$.

??? proof "Chứng minh"
    Các $Q_i$ là ma trận unita và giao hoán nên chéo hóa được đồng thời trên $\mathbb C^d$ bằng một cơ sở trực chuẩn. Với mỗi bộ $\chi = (\lambda_1,\dots,\lambda_N)$, $|\lambda_i|=1$, đặt $E_\chi = \{z:Q_iz=\lambda_iz\ \forall i\}$. Các $E_\chi$ trực giao với nhau và tổng bằng $\mathbb C^d$. Vì $Q_i$ thực, $\overline{E_\chi} = E_{\bar\chi}$.

    **$\chi$ thực** (mọi $\lambda_i=\pm1$): $E_\chi$ ổn định với phép lấy liên hợp nên có cơ sở trực chuẩn thực. Trên đó mỗi $Q_i$ là $\pm1$.

    **$\chi$ không thực**: lấy cơ sở trực chuẩn $z^{(1)},\dots$ của $E_\chi$. Với $z = z^{(a)}$, $\bar z\in E_{\bar\chi}$ trực giao với $z$, nên $\sqrt2\,\mathrm{Re}\,z$ và $\sqrt2\,\mathrm{Im}\,z$ trực chuẩn. Viết $\lambda_i = e^{i\omega_i}$ thì $Q_i$ quay mặt phẳng này góc $\omega_i$ (sai khác chiều quay, chọn được bằng thứ tự hai vector). Các mặt phẳng ứng với $z^{(a)}$ khác nhau trực giao với nhau. Mỗi cặp $\{\chi,\bar\chi\}$ chỉ lấy một lần. $\blacksquare$

Kiểm chứng: `test_P1_1_*` và `test_P1_2_*` trong `tests/test_a_nen_tang.py`.
