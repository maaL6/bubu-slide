# Sinh chú thích và tìm kiếm ảnh bằng tiếng Việt trên KTVIC: So sánh LSTM với Transformer

Lê Vân Anh (24022253) · Phạm Thị Khánh Linh (24022385)

**Tóm tắt.** Bài báo xây dựng hệ thống thực hiện hai tác vụ tiếng Việt trên KTVIC: sinh chú thích cho ảnh và tìm ảnh theo câu truy vấn. Với sinh chú thích, chúng tôi so sánh đối chứng bốn cấu hình: LSTM có attention (A), LSTM không attention (A0), Transformer dùng đặc trưng ResNet-50 (B) và Transformer dùng đặc trưng CLIP (C). Chất lượng câu được đo bằng BLEU và CIDEr-D. Trên 558 ảnh kiểm thử, A đạt 78,67 điểm CIDEr-D, cao hơn B (68,66) tới 10,01 điểm dù có số tham số tương đương (~15,5 triệu), trong khi A0 đạt 78,48 và C đạt BLEU-4 cao nhất (30,51). Đổi cách giải mã của A sang beam search nâng CIDEr-D lên 86,12 mà không cần huấn luyện lại, và tinh chỉnh SCST theo CIDEr-D đạt trung bình 89,70 qua 3 seed. Với tìm ảnh trên 2.790 truy vấn, so khớp câu với chú thích tự sinh qua TF-IDF chỉ đưa ảnh đúng vào top 5 ở khoảng 13% số lần tìm. Khi chiếu trực tiếp đặc trưng ResNet-50 và CLIP vào không gian MiniLM, Recall@5 tăng lên 39,43% và hạng trung vị giảm từ 71 xuống 9. Phân tích lỗi trên 40 ảnh cho thấy mô hình dễ nhận đúng người nhưng sai hành động và hay bỏ sót từ hiếm.

## 1 Mở đầu

Một chú thích tốt cho ảnh đời sống cần nêu trúng ai đang có mặt, họ làm gì và xung quanh có vật gì. Khi dùng chú thích đó để tìm ảnh, chi tiết bị bỏ sót sẽ khiến truy vấn chứa từ khóa đó trượt ảnh đúng. Chẳng hạn, một mô hình mô tả ảnh siêu thị là có người đứng mà bỏ qua kệ hàng đã khiến ảnh đúng rơi xuống hạng 392 khi người dùng tìm về kệ hàng (Mục 5.3).

Hệ thống thực hiện hai tác vụ tiếng Việt: **sinh chú thích** nhận đầu vào là một ảnh RGB và trả về một câu mô tả tiếng Việt; **tìm ảnh** nhận một câu truy vấn tiếng Việt và xếp hạng ảnh trong kho theo độ phù hợp (trả tối đa năm ảnh ở bản demo). Chúng tôi đối chiếu bốn cấu hình sinh câu, mỗi cấu hình gồm một **bộ mã hóa** (encoder) trích đặc trưng ảnh đóng băng và một **bộ giải mã** (decoder) sinh câu tiếng Việt do nhóm huấn luyện:

- **A:** LSTM có attention cộng tính, chọn trọng số trên lưới vùng ResNet-50 ở từng bước sinh từ.
- **A0:** LSTM giống A nhưng cố định trọng số bằng trung bình đều 49 vùng (đối chứng cho attention).
- **B:** Transformer ba lớp dùng cùng đặc trưng ResNet-50 và số tham số tương đương A.
- **C:** giống B nhưng đổi bộ mã hóa ảnh sang CLIP ViT-B/32.

Bài báo trả lời bốn câu hỏi: (1) Với dữ liệu vừa và nhỏ (3.379 ảnh), LSTM hay Transformer viết chú thích tốt hơn? (2) Attention chọn vùng theo bước có vượt trội so với lấy trung bình cả ảnh? (3) Đổi bộ mã hóa từ ResNet-50 sang CLIP tác động thế nào tới điểm số và tốc độ? (4) So khớp trực tiếp truy vấn với đặc trưng ảnh có vượt qua giới hạn của tìm ảnh qua chú thích không?

**Đóng góp chính.** (i) Thiết lập phép đối chứng có kiểm soát giữa A, A0, B, C trên KTVIC sau khi loại 15 ảnh trùng train–test, kèm kiểm chứng 5 seed cho B/C. (ii) Chỉ ra nghịch lý đánh đổi khi nâng CIDEr-D bằng beam search và SCST: điểm câu tăng mạnh nhưng độ đa dạng sụt giảm và Recall@5 tìm ảnh gần như đứng yên (~13%). (iii) Áp dụng phép chiếu ridge dạng đối ngẫu đưa ResNet-50 + CLIP vào không gian MiniLM, nâng gấp ba lần Recall@5 lên 39,43%, đồng thời phân tích lỗi định tính trên 40 ảnh kiểm thử.

Các thí nghiệm cải thiện giải mã và tìm ảnh trực tiếp được chạy sau khi khóa bảng kết quả chính (Mục 4.4). Hạn chế và phân công nằm ở cuối bài.

## 2 Nghiên cứu liên quan

**Sinh chú thích ảnh.** Phần lớn hệ thống gồm bộ mã hóa ảnh và bộ giải mã ngôn ngữ. [Vinyals et al. (2015)](#ref-vinyals2015show) kết hợp CNN với LSTM ([Hochreiter and Schmidhuber, 1997](#ref-hochreiter1997long)) để sinh từng từ. [Xu et al. (2015)](#ref-xu2015show) thêm attention trên lưới ô không gian để bộ giải mã chọn vùng nhìn ở mỗi bước; [Anderson et al. (2018)](#ref-anderson2018bottom) thay lưới ô đều bằng vùng phát hiện vật thể. Về sau, Transformer ([Vaswani et al., 2017](#ref-vaswani2017attention)) và các biến thể như Meshed-Memory Transformer ([Cornia et al., 2020](#ref-cornia2020meshed)) được dùng rộng rãi.

**Huấn luyện theo thước đo.** Huấn luyện cross-entropy dạy mô hình đoán từ tiếp theo từ tiền tố đúng (teacher forcing), nhưng khi đánh giá mô hình tự sinh cả câu và được chấm bằng BLEU hoặc CIDEr ([Papineni et al., 2002](#ref-papineni2002bleu); [Vedantam et al., 2015](#ref-vedantam2015cider)). Để thu hẹp khoảng cách giữa hàm học và thước đo, [Rennie et al. (2017)](#ref-rennie2017self) đề xuất tự phê bình (SCST), thưởng các câu có CIDEr cao hơn mức chuẩn. [Luo (2020)](#ref-luo2020better) lấy trung bình các câu lấy mẫu khác của cùng ảnh làm mức chuẩn; chúng tôi áp dụng cách này khi tinh chỉnh A.

**Biểu diễn chung ảnh–văn bản.** CLIP ([Radford et al., 2021](#ref-radford2021learning)) học từ lượng lớn cặp ảnh–câu bằng bộ mã hóa ảnh ViT ([Dosovitskiy et al., 2021](#ref-dosovitskiy2021image)) để kéo cặp khớp lại gần nhau. [Mokady et al. (2021)](#ref-mokady2021clipcap) dùng đặc trưng CLIP cho bài toán sinh chú thích. Ở mô hình C, chúng tôi giữ nguyên bộ mã hóa ảnh CLIP và huấn luyện bộ giải mã tiếng Việt từ đầu.

**Dữ liệu tiếng Việt.** UIT-ViIC ([Lam et al., 2020](#ref-lam2020uit)) có 19.250 câu cho 3.850 ảnh thể thao dùng bóng. KTVIC ([Pham et al., 2024](#ref-pham2024ktvic)) gồm 4.327 ảnh đời sống và 21.635 câu (5 câu tham chiếu/ảnh, tương tự COCO Captions; [Chen et al., 2015](#ref-chen2015microsoft)). Chúng tôi chọn KTVIC vì bối cảnh đời sống đa dạng, gần nhu cầu tìm kiếm thực tế.

**Tìm ảnh bằng văn bản.** Hướng thứ nhất so khớp từ khóa giữa truy vấn và chú thích sinh sẵn bằng TF-IDF ([Spärck Jones, 1972](#ref-sparckjones1972statistical); [Salton and Buckley, 1988](#ref-salton1988term)), nhưng phụ thuộc hoàn toàn vào độ đầy đủ của chú thích. Hướng thứ hai đưa ảnh và câu về cùng không gian vector để so trực tiếp như VSE++ ([Faghri et al., 2017](#ref-faghri2018vse)) hay CLIP. Với tiếng Việt, Sentence-BERT ([Reimers and Gurevych, 2019](#ref-reimers2019sentence); [Reimers and Gurevych, 2020](#ref-reimers2020making)) và MiniLM ([Wang et al., 2020](#ref-wang2020minilm)) cung cấp bộ mã hóa câu đa ngôn ngữ có sẵn. Trên 3.379 ảnh huấn luyện KTVIC, chúng tôi đóng băng MiniLM và giải một phép chiếu tuyến tính bằng hồi quy ridge.

## 3 Phương pháp

Hệ thống gồm ba luồng (Hình 1): sinh chú thích cho ảnh, tìm ảnh qua chú thích TF-IDF và tìm ảnh trực tiếp bằng đặc trưng ảnh.

![Hình 1](ktvic_acl_v2_assets/hinh1.png)

*Hình 1: Ba luồng của hệ thống. (1) Sinh chú thích: A, A0, B dùng ResNet-50, C dùng CLIP; mỗi mô hình sinh một câu cho mỗi ảnh. (2) Tìm qua chú thích: lập chỉ mục TF-IDF riêng từ câu sinh của từng mô hình. (3) Tìm trực tiếp (Mục 3.7): chiếu đặc trưng ảnh vào không gian câu MiniLM.*

### 3.1 Dữ liệu và bài toán sinh chú thích

Chúng tôi giữ nguyên tập kiểm thử chính thức của KTVIC và loại 15 ID trong phần huấn luyện gốc do trùng hoặc gần trùng ảnh kiểm thử. Phần còn lại được chia thành tập huấn luyện và kiểm định theo seed 42, giữ các bản sao cùng ảnh ở chung tập (Bảng 1).

| Tập | Số ảnh | Số câu tham chiếu |
| --- | ---: | ---: |
| Huấn luyện | 3.379 | 16.895 |
| Kiểm định | 375 | 1.875 |
| Kiểm thử | 558 | 2.790 |

*Bảng 1: Phân chia KTVIC sau khi lọc 15 ảnh trùng.*

Câu được chuẩn hóa Unicode NFC, chữ thường, bỏ dấu câu, giữ dấu tiếng Việt và tách theo khoảng trắng thành token mức âm tiết (ví dụ *tập thể dục* gồm ba token). Từ vựng huấn luyện có 1.712 token nội dung cùng `PAD`, `BOS`, `EOS`, `UNK`.

Các mô hình sinh câu $y=(y_1,\ldots,y_T)$ cho ảnh $I$ từ trái sang phải ($y_T=\mathtt{EOS}$):

$$
p_\theta(y\mid I)
    =\prod_{t=1}^{T}p_\theta(y_t\mid y_{<t},I). \tag{1}
$$

Khi huấn luyện (teacher forcing), hàm mất mát cross-entropy tính trung bình trên các vị trí $\mathcal V_b$ khác `PAD` trong batch $\mathcal D$:

$$
\mathcal L(\theta)=
    -\frac{\displaystyle\sum_{b\in\mathcal D}\sum_{t\in\mathcal V_b}
        \log p_\theta(y_{b,t}\mid y_{b,<t},I_b)}
    {\displaystyle\sum_{b\in\mathcal D}|\mathcal V_b|}. \tag{2}
$$

Với giải mã chuẩn (Bảng 2), mô hình chọn tham lam (greedy) token xác suất cao nhất ở mỗi bước, loại `PAD` và `BOS`, dừng khi gặp `EOS` hoặc đủ 40 token.

### 3.2 Bộ mã hóa ảnh và phép chiếu vùng

Đặc trưng 49 vùng được trích trước bằng bộ mã hóa đóng băng và lưu cache theo ID:

- **A, A0, B:** ResNet-50 ([He et al., 2016](#ref-he2016deep), `IMAGENET1K_V1`), ảnh chỉnh hướng EXIF, co bilinear về $224\times224$ và chuẩn hóa ImageNet. Lớp `layer4` cho lưới $7\times7$ vùng, mỗi vùng 2.048 chiều.
- **C:** CLIP ViT-B/32, co cạnh ngắn về 224 (bicubic), cắt giữa và chuẩn hóa CLIP, bỏ token CLS thu được 49 vùng, mỗi vùng 768 chiều.

Mỗi vector vùng $r_i$ được chiếu về 512 chiều, chuẩn hóa LayerNorm và cộng mã vị trí học được $p_i$:

$$
v_i=\operatorname{LN}(W_r r_i+b_r)+p_i,
  \quad i=1,\ldots,49. \tag{3}
$$

### 3.3 Bộ giải mã LSTM: mô hình A và A0

Hai biến thể LSTM dùng một `LSTMCell` với trạng thái ẩn $h_t$ và ô nhớ $c_t$ đều 1.120 chiều, khởi tạo từ trung bình vùng $\bar v=\frac1{49}\sum_i v_i$ theo $h_0=\tanh(W_0^h\bar v+b_0^h)$ và $c_0=\tanh(W_0^c\bar v+b_0^c)$.

Ở bước $t$, mô hình **A** tính điểm tương hợp $e_{t,i}$, trọng số softmax $\alpha_{t,i}$ và vector ngữ cảnh $z_t$ bằng attention cộng tính 512 chiều (Hình 2a):

$$
\begin{aligned}
e_{t,i} &= w^\top\tanh(W_vv_i+W_hh_{t-1}+b),\\
\alpha_{t,i} &= \frac{\exp e_{t,i}}{\sum_{j=1}^{49}\exp e_{t,j}},\\
z_t &= \sum_{i=1}^{49}\alpha_{t,i}v_i.
\end{aligned} \tag{4}
$$

Sau đó, embedding $E(y_{t-1})$ được nối với $z_t$ (ký hiệu $[\cdot\,;\cdot]$) để cập nhật LSTM và tính điểm $\ell_t$ trên từ vựng (xác suất là $\operatorname{softmax}(\ell_t)$):

$$
\begin{aligned}
x_t &= [E(y_{t-1});z_t],\\
(h_t,c_t)&=\operatorname{LSTMCell}(x_t,(h_{t-1},c_{t-1})),\\
\ell_t &= W_o h_t+b_o .
\end{aligned} \tag{5}
$$

Đối chứng **A0** cố định $\alpha_{t,i}=1/49$ nên $z_t=\bar v$ ở mọi bước, giữ nguyên mọi cấu hình khác và huấn luyện riêng.

![Hình 2](ktvic_acl_v2_assets/hinh2_decoders.png)

*Hình 2: Hai bộ giải mã. (a) A: LSTM ghép nối từ vừa sinh với ngữ cảnh $z_t$ (dấu `+` biểu thị phép nối vector $[E(y_{t-1}); z_t]$); A0 cố định trọng số 49 vùng bằng $1/49$. (b) B và C: Transformer ba lớp (chuẩn hóa trước và kết nối tắt lược vẽ).*

### 3.4 Bộ giải mã Transformer: mô hình B và C

Transformer không giữ bộ nhớ ẩn tuần tự mà đọc lại toàn bộ tiền tố câu cùng 49 vùng ảnh ở mỗi bước (Hình 2b). Mô hình gồm 3 lớp, 8 đầu attention ($d=512$, $d_h=64$) và FFN ẩn 2.048 chiều dùng ReLU. Đầu vào bước $t$ là $\sqrt{d}\,E(y_{t-1})+P_{t-1}$ với $P_s$ là mã vị trí sin/cos cố định (Phụ lục B). Mỗi đầu attention tính:

$$
\operatorname{Att}(Q,K,V;M)
  =\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_h}}+M\right)V. \tag{6}
$$

Trong self-attention, mặt nạ $M_{tj}=0$ khi $j\le t$ và token $j$ khác `PAD`, các ô bị che đặt về giá trị nhỏ nhất của kiểu dữ liệu trước softmax rồi ép trọng số sau softmax về 0 ($M_{tj}=-\infty$). Trong cross-attention, $Q$ đến từ câu, $K$ và $V$ đến từ 49 vùng với $M=0$. Mỗi lớp chạy tuần tự self-attention, cross-attention và FFN theo $x\leftarrow x+f(\operatorname{LN}(x))$. Mô hình C chỉ khác B ở đặc trưng đầu vào từ CLIP.

### 3.5 Tìm ảnh qua chú thích (TF-IDF)

Mỗi mô hình sinh sẵn một chú thích cho từng ảnh trong kho; câu truy vấn $q$ được so cosine TF-IDF với từng chú thích $d$. Với $\mathrm{tf}(w,d)$ là số lần âm tiết $w$ xuất hiện trong $d$ và $\mathrm{df}_{\rm train}(w)$ là số câu chứa $w$ trong $N_{\rm train}=16\,895$ câu tham chiếu huấn luyện:

$$
\begin{aligned}
\mathrm{idf}(w)&=1+\ln\frac{1+N_{\rm train}}
                                  {1+\mathrm{df}_{\rm train}(w)},\\
u_w(d)&=\mathrm{tf}(w,d)\,\mathrm{idf}(w),\\
s(q,d)&=\frac{u(q)^\top u(d)}
                  {\lVert u(q)\rVert_2\lVert u(d)\rVert_2}.
\end{aligned} \tag{7}
$$

Ảnh xếp theo $s$ giảm dần, hòa điểm ưu tiên ID nhỏ hơn. Truy vấn không có từ trong từ vựng tính là trượt. Bản kiểm thử xếp toàn bộ 558 ảnh; demo web lọc từ 375 ảnh kiểm định và trả tối đa năm ảnh có điểm dương.

### 3.6 Hai cách cải thiện chú thích của A

**Beam search.** Thay vì chốt ngay từng từ, beam search giữ $K$ chuỗi ứng viên tốt nhất theo điểm chuẩn hóa độ dài $T^\gamma$:

$$
\operatorname{score}(y)=\frac1{T^{\gamma}}\sum_{t=1}^{T}\log p_\theta(y_t\mid y_{<t},I). \tag{8}
$$

Trên tập kiểm định ($K\in\{1,3,5\}$, $\gamma\in\{0;\,0{,}7;\,1\}$), cặp $K=3$, $\gamma=0{,}7$ đạt cao nhất ($K=1$ trùng tham lam).

**Tinh chỉnh SCST theo CIDEr-D.** Bắt đầu từ checkpoint tốt nhất của A, ở mỗi ảnh mô hình lấy mẫu $S=5$ câu $y^1,\ldots,y^S$, tính phần thưởng CIDEr-D $R(y^s)$ và dùng trung bình bốn câu còn lại làm mức chuẩn $b_s$ ([Luo, 2020](#ref-luo2020better)). Với $N_{\rm tok}$ là tổng số token trong batch:

$$
\begin{aligned}
\mathcal L_{\rm RL}&=-\frac1{N_{\rm tok}}\sum_{s}\bigl(R(y^s)-b_s\bigr)
  \sum_{t}\log p_\theta(y^s_t\mid y^s_{<t},I),\\
b_s&=\frac1{S-1}\sum_{u\ne s}R(y^u).
\end{aligned} \tag{9}
$$

Tinh chỉnh chạy bằng AdamW, tốc độ học $5\times10^{-5}$, 32 ảnh/bước, tối đa 20 epoch và dừng sớm nếu điểm beam search trên tập kiểm định không tăng sau 5 epoch liền.

### 3.7 Tìm ảnh trực tiếp theo đặc trưng ảnh

Để không phụ thuộc chú thích trung gian, cách này chiếu ảnh và câu vào cùng không gian 384 chiều. Ký hiệu $\operatorname{norm}(u)=u/\lVert u\rVert_2$.

- **Vector câu:** MiniLM đa ngôn ngữ đóng băng ([Reimers and Gurevych, 2020](#ref-reimers2020making); [Wang et al., 2020](#ref-wang2020minilm)) lấy trung bình token thành $e(q)\in\mathbb R^{384}$.
- **Vector ảnh:** ghép trung bình và cực đại trên 49 vùng của ResNet-50 (sau ReLU rồi lấy căn bậc hai, 4.096 chiều) và CLIP (1.536 chiều). Mỗi nhánh chuẩn hóa theo thống kê tập huấn luyện rồi đưa về độ dài 1; khi ghép cả hai (5.632 chiều), vector $x$ được chuẩn hóa L2 lại một lần nữa.
- **Phép chiếu ridge dạng đối ngẫu:** mỗi ảnh huấn luyện $i$ có đích $t_i$ là $\operatorname{norm}$ của trung bình năm câu tham chiếu trừ trung bình $\mu$ toàn tập câu huấn luyện. Vì số chiều đặc trưng ảnh (4.096 hoặc 5.632) vượt quá số ảnh huấn luyện ($N=3\,379$), chúng tôi giải trực tiếp nghiệm đóng dạng đối ngẫu ($\lambda=1$):

$$
W=X^\top\bigl(XX^\top+\lambda I\bigr)^{-1}T, \tag{10}
$$

với các hàng của $X, T$ là $x_i, t_i$. Điểm của ảnh $j$ ứng với truy vấn $q$ là $\operatorname{norm}(e(q)-\mu)^\top\operatorname{norm}(W^\top x_j)$. Giá trị $\lambda=1$ và cấu hình chiếu được chốt trên tập kiểm định sau khi thử $\lambda\in[0{,}3;\,10]$, học tương phản và trộn điểm TF-IDF.

**Cài đặt và thư viện.** Nhóm tự viết quy trình chia dữ liệu, hai bộ giải mã và mask nhân quả, vòng huấn luyện/giải mã, beam search, hàm thưởng SCST, chỉ mục TF-IDF, phép chiếu ridge, bộ đánh giá Recall và giao diện minh họa offline. Hệ thống dùng **PyTorch 2.11.0**, **torchvision 0.26.0**, **Transformers 5.8.1** (nạp trọng số CLIP và MiniLM), **Pillow 12.2.0** (đọc và chuẩn hóa ảnh), **NumPy 2.4.4**, **PyYAML 6.0.3**, **Matplotlib 3.10.7** (vẽ đồ thị/bản đồ attention) và **pycocoevalcap 1.2** (tính BLEU và CIDEr-D).

### 3.8 Ứng dụng minh họa offline (ViCaption)

Để phục vụ kiểm thử trực quan, nhóm xây dựng ứng dụng chạy hoàn toàn offline trên máy cục bộ gồm bản giao diện web (`127.0.0.1:8000`, dựng bằng thư viện chuẩn `http.server` của Python) và bản cửa sổ Tkinter. Ứng dụng nạp trực tiếp checkpoint A đã khóa, bộ trọng số ResNet-50 và mô hình MiniLM lưu sẵn trong thư mục dự án (ép chế độ offline, không gọi mạng ngoài):

- **Sinh chú thích từ ảnh:** Người dùng chọn hoặc kéo thả ảnh (JPG, PNG, WEBP, tối đa 10 MB) để mô hình A sinh một câu mô tả tiếng Việt (mặc định dùng beam search $K=3, \gamma=0{,}7$, hoặc giải mã tham lam khi cấu hình `beam_size=1`), kèm thời gian xử lý và nút đưa thẳng câu vừa sinh sang ô tìm kiếm.
- **Tìm ảnh bằng câu tiếng Việt:** Người dùng gõ truy vấn hoặc chọn câu gợi ý để lấy tối đa 5 ảnh phù hợp nhất trong kho 375 ảnh kiểm định, hiển thị kèm chú thích của từng ảnh và độ khớp. Ứng dụng mặc định xếp hạng theo không gian đặc trưng ảnh–MiniLM khi có chỉ mục `ktvic_val.pt`, hoặc chuyển sang chế độ TF-IDF (`--tfidf`) để hiển thị thêm các từ khớp đóng góp vào điểm số.

## 4 Thực nghiệm

### 4.1 Thiết lập

Cả bốn mô hình huấn luyện trên Kaggle Tesla T4 bằng AdamW (tốc độ học $3\times10^{-4}$, weight decay $10^{-2}$, batch 32, dropout 0,1, seed 42), tối đa 20 epoch, dừng sớm sau 4 epoch không tăng CIDEr-D kiểm định (375 ảnh). Tập kiểm thử không tham gia chọn mô hình hay siêu tham số (chi tiết ở Phụ lục A).

**Chấm chú thích và tìm ảnh.** Câu sinh được chấm với năm câu tham chiếu bằng BLEU-$n$ ([Papineni et al., 2002](#ref-papineni2002bleu)) và CIDEr-D ([Vedantam et al., 2015](#ref-vedantam2015cider)) nhân 100 (Phụ lục B). Với tìm ảnh, mỗi câu tham chiếu kiểm thử là một truy vấn tìm ảnh gốc ($N=2\,790$). Với $r_j$ là hạng của ảnh đúng ở truy vấn $j$:

$$
\mathrm{Recall@}k=\frac{1}{N}
    \sum_{j=1}^{N}\mathbf 1[r_j\le k], \quad k\in\{1,5,10\}. \tag{11}
$$

Chênh lệch được kiểm định bằng bootstrap 2.000 lần theo cụm ảnh (giữ năm câu của một ảnh cùng nhau); khoảng tin cậy 95% không chứa 0 được xem là có ý nghĩa thống kê.

### 4.2 Kết quả chính

| Mô hình | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | CIDEr-D | R@1 (%) | R@5 (%) | R@10 (%) | Hạng TV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A (LSTM + Att) | 64,52 | 50,03 | 37,89 | 29,08 | **78,67** | 3,84 | 12,90 | 19,39 | 71 |
| A0 (LSTM đều) | 64,00 | 49,56 | 37,75 | 29,13 | 78,48 | **4,59** | **13,23** | **19,50** | 76 |
| B (Trans + ResNet) | 63,64 | 48,58 | 35,95 | 26,84 | 68,66 | 3,87 | 10,25 | 16,70 | 77 |
| C (Trans + CLIP) | **66,55** | **51,74** | **39,60** | **30,51** | 75,98 | 3,19 | 11,04 | 16,85 | **68** |

*Bảng 2: Kết quả trên 558 ảnh kiểm thử và 2.790 truy vấn (giải mã tham lam, seed 42). Recall đo tìm ảnh qua chú thích TF-IDF. Hạng TV là hạng trung vị, càng thấp càng tốt.*

Bảng 2 trả lời ba câu hỏi đầu:

- **LSTM hay Transformer?** Cùng đặc trưng ResNet-50 và số tham số xấp xỉ nhau (~15,5 triệu), A vượt B **10,01 điểm CIDEr-D** (78,67 vs 68,66) và 2,24 điểm BLEU-4. Với 3.379 ảnh và câu KTVIC ngắn, thiên kiến quy nạp tuần tự giúp LSTM học ổn định và ít quá khớp hơn Transformer 3 lớp (vốn phải học cả self-attention lẫn cross-attention từ đầu).
- **Attention có giúp ích rõ không?** Chưa thấy trên phép chạy một seed: A0 (78,48) bám sát A trên test và thậm chí nhỉnh hơn ~1 điểm trên val (77,95 vs 76,96). Vùng tiếp nhận rộng ở `layer4` của ResNet-50 kết hợp trạng thái ẩn 1.120 chiều đã giữ phần lớn ngữ cảnh chung trên ảnh có chủ thể trung tâm, nên nhiễu một seed đủ che mờ khác biệt nhỏ.
- **CLIP hay ResNet-50?** C đạt 75,98 CIDEr-D (+7,32 so với B) và dẫn đầu mọi bậc BLEU (BLEU-4: 30,51), dù cần lưu ý việc đổi sang CLIP đi kèm khác biệt cả tiền xử lý lẫn kiến trúc ViT-B/32.

### 4.3 Chi phí

| Mô hình | Epoch chọn | CIDEr-D val | Tham số (triệu) | Train (s) | Sinh (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 5 | 76,96 | 15,477 | 184,3 | 0,99 |
| A0 | 6 | 77,95 | 15,477 | 174,8 | 0,82 |
| B | 6 | 72,42 | 15,447 | 127,9 | 4,27 |
| C | 4 | 78,73 | 14,792 | 77,0 | 3,92 |

*Bảng 3: Checkpoint được chọn và chi phí. Train đo đến epoch chọn trên T4; Sinh đo giải mã 558 ảnh từ cache trên RTX 2050.*

Do đặc trưng đã cache, mỗi mô hình chỉ huấn luyện vài phút (Bảng 3). B và C huấn luyện mỗi epoch nhanh hơn nhờ xử lý song song toàn câu, nhưng khi giải mã tuần tự lại chậm hơn LSTM 4–5 lần vì chưa dùng KV-cache (tính lại toàn bộ tiền tố ở mỗi bước).

### 4.4 Cải thiện giải mã và tìm ảnh trực tiếp

Sau khi chốt Bảng 2, chúng tôi thử nâng cấp mô hình A (beam search và SCST) và thử tìm ảnh trực tiếp theo đặc trưng ảnh. Toàn bộ siêu tham số được chọn trên tập kiểm định.

| Cách viết của A | BLEU-4 test | CIDEr-D val | CIDEr-D test | “Câu khác nhau” | R@5 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tham lam | 29,08 | 76,96 | 78,67 | 402 | 12,90 |
| Beam search ($K=3, \gamma=0{,}7$) | 30,66 | 83,93 | 86,12 | 335 | 13,08 |
| *Tinh chỉnh SCST, rồi beam search* |  |  |  |  |  |
| Seed 42 | 30,54 | 98,93 | 89,48 | 255 | 13,62 |
| Trung bình 3 seed (42–44) | 30,63 | 99,04 | 89,70 | 248 | 13,05 |
| Độ lệch chuẩn | 0,10 | 0,63 | 2,70 | 10 | 1,06 |

*Bảng 4: Ba chiến lược giải mã trên A (558 ảnh kiểm thử). “Câu khác nhau” đếm số câu duy nhất; R@5 đo tìm ảnh TF-IDF qua chính tập câu đó.*

- **Beam search & SCST:** Không cần train lại, beam search nâng CIDEr-D của A từ 78,67 lên **86,12** (CI 95%: $[1{,}97;\,13{,}27]$). Tinh chỉnh SCST đạt trung bình **89,70** qua 3 seed (89,48; 87,12; 92,51), đều vượt rõ tham lam nhưng mới có 1 seed vượt beam search có ý nghĩa thống kê ($[0{,}71;\,12{,}14]$).
- **Cái giá của điểm cao:** Số câu duy nhất trên 558 ảnh tụt từ **402** (tham lam) xuống **335** (beam search) rồi **248 ± 10** qua 3 seed SCST (255 ở seed 42) vì mô hình ưu tiên các khung câu an toàn.

| Cách tìm ảnh (2.790 truy vấn test) | R@1 (%) | R@5 (%) | R@10 (%) | Hạng TV |
| --- | ---: | ---: | ---: | ---: |
| Qua chú thích của A (TF-IDF) | 3,84 | 12,90 | 19,39 | 71 |
| ResNet-50 + MiniLM | 10,61 | 30,22 | 41,36 | 17 |
| ResNet-50 + CLIP + MiniLM | **16,42** | **39,43** | **52,29** | **9** |

*Bảng 5: Recall (%) khi tìm qua chú thích so với tìm trực tiếp theo đặc trưng ảnh trên tập kiểm thử.*

**Tìm trực tiếp theo đặc trưng ảnh.** Bảng 5 trả lời câu hỏi thứ tư: chỉ với ResNet-50, Recall@5 tăng từ 12,90% lên **30,22%** (CI mức tăng: $[14{,}34;\,20{,}14]$ điểm phần trăm); ghép thêm CLIP đưa Recall@5 lên **39,43%** (CI tăng thêm: $[7{,}10;\,11{,}36]$) và hạ hạng trung vị từ 71 xuống 9. Với cấu hình ResNet-50 + CLIP + MiniLM, phép chiếu học thuộc trên ảnh đã huấn luyện (Recall@5 đạt **80,1%** so với **44,4%** trên tập kiểm định), do đó đánh giá chỉ thực hiện trên ảnh ngoài tập huấn luyện.

## 5 Phân tích

### 5.1 Độ ổn định khi đổi bộ mã hóa

Kết quả của một lần chạy đơn lẻ có thể chịu nhiễu khởi tạo và thứ tự batch. Khi huấn luyện lặp B và C qua năm seed (1, 2, 3, 4, 42) trên Kaggle T4 và chấm trên 375 ảnh kiểm định, C vượt B ở cả năm cặp seed với mức tăng từ 4,48 đến 9,45 điểm (Hình 3): trung bình C đạt $79{,}50\pm2{,}19$ so với $72{,}22\pm2{,}36$ của B. Chạy đối chứng trên RTX 2050 cho xu hướng tương tự (C hơn B trung bình 9,38 điểm).

![Hình 3](ktvic_acl_v2_assets/seed_comparison.png)

*Hình 3: Điểm CIDEr-D kiểm định của B và C qua năm seed trên Kaggle T4.*

### 5.2 Mô hình hay sai ở đâu?

Chúng tôi chấm mù 120 chú thích của A, A0 và B trên 40 ảnh kiểm thử (hai người chấm độc lập, có hỗ trợ AI). Trên 10 ảnh chung (180 ô), hai người thống nhất ở **168/172 ô có nhãn chắc chắn (97,67%)**; 8 ô còn lại cả hai đều đánh dấu chưa rõ và 4 ô bất đồng được rà lại từ ảnh gốc (Bảng 6).

| Loại lỗi | A | A0 | B |
| --- | ---: | ---: | ---: |
| Sai vật thể | 7/37 | 9/36 | 10/38 |
| Sai hành động | 5/36 | 3/34 | 6/38 |
| Sai quan hệ | 2/38 | 2/39 | 7/38 |
| Sai số lượng | 0/40 | 1/40 | 0/40 |
| Bịa chi tiết | 11/40 | 8/40 | 6/39 |
| Lặp từ | 0/40 | 0/40 | 1/40 |
| **Có ít nhất một lỗi** | **20/34** | **23/33** | **24/34** |

*Bảng 6: Số câu mắc lỗi trên số câu chấm được chắc chắn (mỗi câu có thể nhận nhiều nhãn lỗi).*

Trong mẫu khảo sát này, B mắc lỗi **sai quan hệ** nhiều nhất (7/38), còn A hay **bịa chi tiết** nhất (11/40).

### 5.3 Ba ví dụ cụ thể

![Hình 4a](ktvic_acl_v2_assets/scene_3091.jpg) ![Hình 4b](ktvic_acl_v2_assets/attention_3091.jpg) ![Hình 4c](ktvic_acl_v2_assets/scene_297.jpg) ![Hình 4d](ktvic_acl_v2_assets/scene_4568.jpg)

*Hình 4: Hai ca lỗi trên tập kiểm thử. (a–b) Ảnh 3091 và bản đồ attention của A khi sinh từ “chụp” (ô viền trắng có trọng số cao nhất). (c–d) Truy vấn về kệ hàng: ảnh đúng 297 rơi xuống hạng 392 trên chỉ mục B, còn ảnh 4568 đứng đầu.*

- **Đúng người nhưng sai hành động (Ảnh 3091):** Ảnh chụp người tập thể dục, nhưng A sinh *“có một nhóm người đang chụp ảnh tập thể dục ở trên đường”*. Khi sinh từ *“chụp”*, vùng trọng số cao nhất (11,05%) rơi gần bánh xe đạp (Hình 4b). Vì A0 (trọng số đều 2,04%) cũng sinh cụm *“chụp ảnh”*, lỗi này bắt nguồn từ thiên kiến ngôn ngữ của bộ giải mã hơn là do nhìn nhầm vùng.
- **Thiếu từ khóa nên trượt tìm kiếm (Ảnh 297):** Với truy vấn *“có nhiều loại hàng hoá được bày ra trên các kệ hàng”*, B mô tả ảnh 297 là *“có một vài người đang đứng ở bên trong siêu thị”*, bỏ sót chữ *“kệ”* và *“hàng”*. Cosine tụt còn 0,0134, đẩy ảnh đúng xuống **hạng 392**, nhường hạng 1 cho ảnh 4568 (0,6941, Hình 4c–d).
- **Nhiều ảnh trùng một câu (Ảnh 8678):** A sinh cùng một câu cho bảy ảnh ở truy vấn về kệ hàng (cùng cosine 0,8789). Theo quy tắc xếp hạng hòa theo ID tăng dần, ảnh đúng 8678 đứng thứ 7 và rơi khỏi top 5.

### 5.4 Chú thích tốt hơn có giúp tìm ảnh tốt hơn không?

Câu trả lời là **không**, thể hiện ở cả hai phép đối chiếu:

- **Giữa bốn mô hình (Bảng 2):** Trong 2.790 truy vấn, số lần vào top 5 của A, A0, B, C là 360, 369, 286 và 308 (CI 95% của A − B là $[0{,}25;\,4{,}84]$; của A0 − A là $[-1{,}97;\,2{,}62]$). C dẫn đầu mọi bậc BLEU nhưng tìm ảnh kém cả A lẫn A0, vì thước đo sinh câu chuộng cách diễn đạt phổ biến còn tìm ảnh cần chi tiết **phân biệt riêng** từng ảnh.
- **Khi nâng cấp A (Bảng 4):** Beam search và SCST đẩy CIDEr-D lên 86,12–89,70 nhưng Recall@5 gần như đứng yên (**12,90%** → **13,08%** → **13,05 ± 1,06%** qua 3 seed; riêng seed 42 đạt 13,62%) do các câu ngày càng co về khuôn mẫu trùng nhau (402 → 335 → 248 ± 10).

### 5.5 Mô hình bỏ sót từ hiếm

Từ *người* xuất hiện 7.050 lần trong tập huấn luyện nhưng *bánh* chỉ xuất hiện 125 lần; trên 11 ảnh kiểm định và kiểm thử có nhắc đến *bánh* ở câu tham chiếu, A không sinh được từ này cho ảnh nào. Tìm kiếm trực tiếp cũng yếu khi truy vấn quá ngắn: thử với 295 từ đơn, trung bình chỉ 13,2% số ảnh trong top 5 là đúng.

## 6 Kết luận

Trên bộ dữ liệu KTVIC, nhóm rút ra ba kết luận chính:

- **Sinh chú thích:** Với 3.379 ảnh huấn luyện và cấu hình ~15,5 triệu tham số, LSTM có attention (A) vượt Transformer (B) 10,01 điểm CIDEr-D (78,67 vs 68,66) nhờ thiên kiến quy nạp tuần tự. Đổi bộ mã hóa sang CLIP ViT-B/32 giúp Transformer (C) đạt 75,98 CIDEr-D (vượt B ở 5/5 seed) và dẫn đầu BLEU-1..4. Beam search nâng CIDEr-D của A lên 86,12 không cần huấn luyện lại.
- **Tìm kiếm ảnh:** Tìm qua chú thích TF-IDF chỉ đạt Recall@5 ~13%. Chiếu trực tiếp đặc trưng ResNet-50 và CLIP vào không gian MiniLM bằng hồi quy ridge dạng đối ngẫu nâng Recall@5 lên **39,43%** (hạng trung vị 71 → 9).
- **Bài học cốt lõi:** Tối ưu CIDEr-D làm câu sinh trùng lặp hơn và không cải thiện tìm ảnh; muốn tìm ảnh hiệu quả cần so khớp trực tiếp biểu diễn đa phương thức.

**Hướng phát triển.** Thử beam search và SCST cho A0, B, C; lặp nhiều seed cho A/B và A/A0; thử tách từ tiếng Việt mức từ; và đánh giá tìm ảnh trên truy vấn mới cho phép nhiều ảnh đúng.

## Khai báo sử dụng AI

Nhóm sử dụng **Codex** hỗ trợ sinh các hình minh họa, biểu đồ, mã phụ trợ tổng hợp số liệu và biên tập trình bày. Toàn bộ ý tưởng nghiên cứu, thiết kế đối chứng, cài đặt cốt lõi, đánh giá và kiểm tra lại toàn bộ số liệu cùng nội dung báo cáo đều do hai thành viên trực tiếp thực hiện và chịu trách nhiệm.

## Hạn chế

*(Mục này và Đóng góp của thành viên nằm ngoài giới hạn 8 trang theo quy định đề tài.)*

- **Dữ liệu và tách từ:** KTVIC đại diện miền ảnh đời sống đã thu thập; tách âm tiết theo khoảng trắng chia đôi từ ghép (như *thể dục*) và ảnh hưởng cách tính $n$-gram.
- **Số seed và đối chứng:** Bảng 2 mới chạy một seed (42); beam search và SCST mới thử trên A (SCST chạy trên RTX 2050). So sánh B/C thay đồng thời bộ mã hóa, tiền xử lý và số chiều đặc trưng.
- **Đánh giá và attention:** BLEU và CIDEr-D phạt câu đúng nghĩa nhưng khác từ ngữ tham chiếu; mẫu chấm lỗi mới gồm 40 ảnh trên A, A0, B; bản đồ attention phản ánh trọng số nội bộ chứ chưa khẳng định quan hệ nhân quả tuyệt đối.
- **Tìm ảnh và demo:** Mỗi truy vấn chỉ có một ID đáp án dù nhiều ảnh khác cũng phù hợp; thời gian giải mã đo từ đặc trưng đã cache và giao diện demo hiện tìm trên 375 ảnh kiểm định.

## Đóng góp của thành viên

- **Lê Vân Anh (24022253 — 50%):** Chuẩn bị, lọc trùng và chia dữ liệu; cài đặt LSTM có attention (A) và đối chứng A0; xây dựng vòng huấn luyện dùng chung và chỉ mục TF-IDF; xây dựng tìm ảnh trực tiếp ResNet-50 + MiniLM và đối chiếu kết quả.
- **Phạm Thị Khánh Linh (24022385 — 50%):** Trích đặc trưng ResNet-50 và bộ chấm BLEU/CIDEr-D; cài đặt Transformer (B) và ghép CLIP (C); chạy đối chứng 5 seed B/C và bảng test; làm beam search, tinh chỉnh SCST, bổ sung CLIP vào chỉ mục tìm ảnh và dựng giao diện demo offline.

Cả hai thành viên cùng chấm lỗi thủ công 40 ảnh, phân tích ca lỗi và hoàn thiện báo cáo.

## Tài liệu tham khảo

<a id="ref-anderson2018bottom"></a>Peter Anderson, Xiaodong He, Chris Buehler, Damien Teney, Mark Johnson, Stephen Gould and Lei Zhang. 2018. Bottom-Up and Top-Down Attention for Image Captioning and Visual Question Answering. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, pages 6077–6086. https://doi.org/10.1109/CVPR.2018.00636

<a id="ref-chen2015microsoft"></a>Xinlei Chen, Hao Fang, Tsung-Yi Lin, Ramakrishna Vedantam, Saurabh Gupta, Piotr Dollár and C. Lawrence Zitnick. 2015. Microsoft COCO Captions: Data Collection and Evaluation Server. arXiv preprint arXiv:1504.00325. https://arxiv.org/abs/1504.00325

<a id="ref-cornia2020meshed"></a>Marcella Cornia, Matteo Stefanini, Lorenzo Baraldi and Rita Cucchiara. 2020. Meshed-Memory Transformer for Image Captioning. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 10575–10584. https://doi.org/10.1109/CVPR42600.2020.01059

<a id="ref-dosovitskiy2021image"></a>Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, Jakob Uszkoreit and Neil Houlsby. 2021. An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. International Conference on Learning Representations. https://arxiv.org/abs/2010.11929

<a id="ref-faghri2018vse"></a>Fartash Faghri, David J. Fleet, Jamie Ryan Kiros and Sanja Fidler. 2017. VSE++: Improving Visual-Semantic Embeddings with Hard Negatives. arXiv preprint arXiv:1707.05612. https://arxiv.org/abs/1707.05612

<a id="ref-he2016deep"></a>Kaiming He, Xiangyu Zhang, Shaoqing Ren and Jian Sun. 2016. Deep Residual Learning for Image Recognition. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, pages 770–778. https://doi.org/10.1109/CVPR.2016.90

<a id="ref-hochreiter1997long"></a>Sepp Hochreiter and Jürgen Schmidhuber. 1997. Long Short-Term Memory. Neural Computation, 9(8), pages 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735

<a id="ref-lam2020uit"></a>Quan Hoang Lam, Quang Duy Le, Van Kiet Nguyen and Ngan Luu-Thuy Nguyen. 2020. UIT-ViIC: A Dataset for the First Evaluation on Vietnamese Image Captioning. Computational Collective Intelligence (ICCCI 2020), pages 730–742. https://doi.org/10.1007/978-3-030-63007-2_57

<a id="ref-loshchilov2019decoupled"></a>Ilya Loshchilov and Frank Hutter. 2019. Decoupled Weight Decay Regularization. International Conference on Learning Representations. https://arxiv.org/abs/1711.05101

<a id="ref-luo2020better"></a>Ruotian Luo. 2020. A Better Variant of Self-Critical Sequence Training. arXiv preprint arXiv:2003.09971. https://arxiv.org/abs/2003.09971

<a id="ref-mokady2021clipcap"></a>Ron Mokady, Amir Hertz and Amit H. Bermano. 2021. ClipCap: CLIP Prefix for Image Captioning. arXiv preprint arXiv:2111.09734. https://arxiv.org/abs/2111.09734

<a id="ref-papineni2002bleu"></a>Kishore Papineni, Salim Roukos, Todd Ward and Wei-Jing Zhu. 2002. BLEU: a Method for Automatic Evaluation of Machine Translation. Proceedings of the 40th Annual Meeting of the Association for Computational Linguistics, pages 311–318. https://doi.org/10.3115/1073083.1073135

<a id="ref-pham2024ktvic"></a>Anh-Cuong Pham, Van-Quang Nguyen, Thi-Hong Vuong and Quang-Thuy Ha. 2024. KTVIC: A Vietnamese Image Captioning Dataset on the Life Domain. arXiv preprint arXiv:2401.08100. https://arxiv.org/abs/2401.08100

<a id="ref-radford2021learning"></a>Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger and Ilya Sutskever. 2021. Learning Transferable Visual Models from Natural Language Supervision. Proceedings of the 38th International Conference on Machine Learning, volume 139, pages 8748–8763. https://proceedings.mlr.press/v139/radford21a.html

<a id="ref-reimers2019sentence"></a>Nils Reimers and Iryna Gurevych. 2019. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP), pages 3982–3992. https://doi.org/10.18653/v1/D19-1410

<a id="ref-reimers2020making"></a>Nils Reimers and Iryna Gurevych. 2020. Making Monolingual Sentence Embeddings Multilingual using Knowledge Distillation. Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP), pages 4512–4525. https://doi.org/10.18653/v1/2020.emnlp-main.365

<a id="ref-rennie2017self"></a>Steven J. Rennie, Etienne Marcheret, Youssef Mroueh, Jerret Ross and Vaibhava Goel. 2017. Self-Critical Sequence Training for Image Captioning. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, pages 1179–1195. https://doi.org/10.1109/CVPR.2017.131

<a id="ref-salton1988term"></a>Gerard Salton and Christopher Buckley. 1988. Term-Weighting Approaches in Automatic Text Retrieval. Information Processing & Management, 24(5), pages 513–523. https://doi.org/10.1016/0306-4573(88)90021-0

<a id="ref-sparckjones1972statistical"></a>Karen Spärck Jones. 1972. A Statistical Interpretation of Term Specificity and Its Application in Retrieval. Journal of Documentation, 28(1), pages 11–21. https://doi.org/10.1108/eb026526

<a id="ref-vaswani2017attention"></a>Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser and Illia Polosukhin. 2017. Attention Is All You Need. Advances in Neural Information Processing Systems, volume 30. https://proceedings.neurips.cc/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html

<a id="ref-vedantam2015cider"></a>Ramakrishna Vedantam, C. Lawrence Zitnick and Devi Parikh. 2015. CIDEr: Consensus-Based Image Description Evaluation. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, pages 4566–4575. https://doi.org/10.1109/CVPR.2015.7299087

<a id="ref-vinyals2015show"></a>Oriol Vinyals, Alexander Toshev, Samy Bengio and Dumitru Erhan. 2015. Show and Tell: A Neural Image Caption Generator. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, pages 3156–3164. https://doi.org/10.1109/CVPR.2015.7298935

<a id="ref-wang2020minilm"></a>Wenhui Wang, Furu Wei, Li Dong, Hangbo Bao, Nan Yang and Ming Zhou. 2020. MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers. arXiv preprint arXiv:2002.10957. https://arxiv.org/abs/2002.10957

<a id="ref-xu2015show"></a>Kelvin Xu, Jimmy Ba, Ryan Kiros, Kyunghyun Cho, Aaron Courville, Ruslan Salakhutdinov, Rich Zemel and Yoshua Bengio. 2015. Show, Attend and Tell: Neural Image Caption Generation with Visual Attention. Proceedings of the 32nd International Conference on Machine Learning, volume 37, pages 2048–2057. https://proceedings.mlr.press/v37/xuc15.html

## Phụ lục A: Cấu hình thực nghiệm

| Thành phần | Giá trị |
| --- | --- |
| Dữ liệu | KTVIC; huấn luyện 3.379, kiểm định 375, kiểm thử 558 ảnh; chia seed 42; loại 15 ID trùng |
| Từ vựng | 1.712 token âm tiết và 4 ký hiệu đặc biệt; chuẩn hóa NFC, chữ thường, bỏ dấu câu |
| A, A0 | $d=512$, LSTM 1.120, attention 512, dropout 0,1 |
| B, C | 3 lớp, 8 đầu, $d=512$, FFN 2.048, dropout 0,1 |
| Huấn luyện | AdamW, LR $3\times10^{-4}$, weight decay $10^{-2}$, batch 32, tối đa 20 epoch, patience 4, seed 42, Kaggle T4 |
| Giải mã | tham lam, tối đa 40 token; beam search $K=3$, $\gamma=0{,}7$ |
| Tinh chỉnh SCST | AdamW, LR $5\times10^{-5}$, 32 ảnh/bước, $S=5$, tối đa 20 epoch, patience 5, seed 42–44, RTX 2050 |
| Tìm theo ảnh | `paraphrase-multilingual-MiniLM-L12-v2` (revision `e8f8c211`), ridge $\lambda=1$, ResNet-50 và CLIP ViT-B/32 |
| Thư viện | PyTorch 2.11.0, torchvision 0.26.0, Transformers 5.8.1, Pillow 12.2.0, NumPy 2.4.4, PyYAML 6.0.3, Matplotlib 3.10.7, `pycocoevalcap` 1.2 |
| Checkpoint | SHA-256 bắt đầu: A `a80ea2a8`, A0 `c0a10c18`, B `90598b48`, C `5a0fd307` |

*Bảng 7: Cấu hình huấn luyện, giải mã và tìm ảnh.*

## Phụ lục B: Công thức bổ sung

**Mã vị trí.** Với vị trí $s$ tính từ 0 và $d=512$:

$$\begin{aligned}
P_{s,2j} &= \sin\!\left(s/10000^{2j/d}\right),\\
P_{s,2j+1} &= \cos\!\left(s/10000^{2j/d}\right).
\end{aligned}$$

**BLEU.** Gọi $p_j$ là độ chính xác ở bậc $j$-gram, $c$ là độ dài câu sinh và $r$ là độ dài câu tham chiếu hiệu dụng:

$$\begin{aligned}
\mathrm{BP}&=\exp\!\left(\min(0,1-r/c)\right),\\
\mathrm{BLEU}_n&=\mathrm{BP}\exp\!\left(\frac1n\sum_{j=1}^{n}\ln p_j\right).
\end{aligned}$$

**CIDEr-D.** Gọi $v$ và $u$ là vector TF-IDF $n$-gram của câu sinh $d$ và câu tham chiếu $a$, $\Delta$ là độ chênh độ dài và $\sigma=6$:

$$G_n(d,a)=\frac{\min(v,u)^\top u}{\lVert v\rVert_2\lVert u\rVert_2}\exp\!\left(-\frac{\Delta^2}{2\sigma^2}\right).$$

Điểm cuối là trung bình qua các câu tham chiếu, các bậc $n=1,\ldots,4$ và toàn bộ ảnh, rồi nhân 10.
