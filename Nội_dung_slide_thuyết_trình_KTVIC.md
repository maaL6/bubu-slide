# Kịch bản & Nội dung Slide Thuyết trình — Đề tài 05: Chú thích & Tìm kiếm ảnh tiếng Việt (KTVIC)

- **Nhóm:** Lê Vân Anh (24022253) · Phạm Thị Khánh Linh (24022385)
- **Thời lượng mục tiêu:** 10–12 phút (kịch bản dưới đây thiết kế vừa khít **11,5 phút**, gồm ~2 phút Demo trực tiếp)
- **Tổng số slide:** 12 slide (chia **mỗi người một nửa liền mạch**, không nhảy qua lại)

---

## Tổng quan phân vai & Nhịp dẫn câu chuyện

| Nửa phần | Người trình bày | Slide | Thời lượng | Mạch nội dung chính |
| --- | --- | --- | ---: | --- |
| **Nửa 1** | **Lê Vân Anh** | Slide 1–6 | ~5,5 phút | Đặt vấn đề → Dữ liệu sạch → Thiết kế đối chứng công bằng → Kiến trúc A/A0 vs B/C → Kết quả chính & Lý giải → Mở rộng CLIP (B vs C) |
| **Nửa 2** | **Phạm Thị Khánh Linh** | Slide 7–12 | ~6,0 phút | Vận dụng cao 1 (Beam & SCST) → Phát hiện nghịch lý đánh đổi → Chẩn đoán lỗi 40 ảnh & Attention → Vận dụng cao 2 (Ridge đa phương thức) → Demo live ViCaption → Kết luận & Hạn chế |

### Nguyên tắc làm slide cho Khánh Linh
1. **Slide dùng để nhìn, không phải để đọc:** mỗi ý trên slide tối đa 1–2 dòng ngắn, in đậm con số đắt giá. Phần giải thích mạch lạc đưa vào **Lời dẫn (Speaker notes)**.
2. **Nhấn mạnh các điểm vận dụng cao:** (i) lọc rò rỉ dữ liệu & đối chứng cân bằng tham số + ablation A0, (ii) vòng lặp *chẩn đoán → phát hiện nghịch lý CIDEr tăng nhưng tìm ảnh đứng yên → giải quyết tận gốc bằng phép chiếu đa phương thức*, (iii) kiểm định bootstrap & chấm mù 40 ảnh.
3. **Thống nhất thuật ngữ xuyên suốt:** *Bộ mã hóa ảnh* (ResNet-50 / CLIP) và *Bộ giải mã* (LSTM / Transformer).

---

## NỬA 1 — LÊ VÂN ANH (Slide 1–6 · ~5,5 phút)

### Slide 1 · Trang bìa & Câu hỏi dẫn nhập (~0,5 phút)
- **Mục tiêu:** Mở đầu gọn, gây tò mò ngay bằng câu hỏi cốt lõi của cả bài toán.
- **Nội dung hiển thị trên slide:**
  - **Tiêu đề lớn:** Sinh chú thích & Tìm kiếm ảnh tiếng Việt trên KTVIC
  - **Tiêu đề phụ:** So sánh LSTM có attention với Transformer và mở rộng tìm ảnh đa phương thức
  - **Câu hỏi mở đầu nổi bật (1 khung nhấn):** *“Chú thích hay hơn có chắc giúp tìm ảnh tốt hơn?”*
  - **Thông tin nhóm:** Đề tài 05 · Môn Học sâu · Lê Vân Anh (24022253) & Phạm Thị Khánh Linh (24022385)
- **Bố cục & Hình ảnh:** Nền sáng tối giản, góc phải ghép 1 ảnh đời sống KTVIC kèm 1 dòng chú thích ví dụ + 1 ô tìm kiếm minh họa.
- **Lời dẫn gợi ý (Vân Anh):**
  > “Xin chào thầy/cô và các bạn. Nhóm chúng em gồm Lê Vân Anh và Phạm Thị Khánh Linh thực hiện Đề tài 05: Chú thích ảnh và tìm kiếm ảnh bằng tiếng Việt trên tập dữ liệu KTVIC. Thông thường ta nghĩ mô hình viết chú thích càng hay thì tìm ảnh càng chuẩn. Nhưng thực nghiệm của nhóm lại dẫn đến một kết quả ngược lại, và chính phát hiện đó đã kéo theo cải tiến lớn nhất ở phần sau. Nhóm xin chia phần trình bày làm hai nửa: em sẽ phụ trách phần bài toán, thiết kế đối chứng và kết quả các mô hình sinh câu; sau đó bạn Khánh Linh sẽ trình bày các bước cải tiến, phân tích lỗi, đột phá tìm ảnh và chạy demo trực tiếp.”

---

### Slide 2 · Bài toán song hành & Kỷ luật dữ liệu KTVIC (~1,0 phút)
- **Mục tiêu:** Chốt rõ Input/Output theo đúng yêu cầu đề và cho thấy nhóm xử lý dữ liệu rất chặt (chống rò rỉ train–test).
- **Nội dung hiển thị trên slide:**
  - **Hai tác vụ nối tiếp:**
    1. *Sinh chú thích:* **Đầu vào** Ảnh RGB $\rightarrow$ **Đầu ra** 1 câu tiếng Việt mô tả nội dung.
    2. *Tìm kiếm ảnh:* **Đầu vào** Câu truy vấn tiếng Việt $\rightarrow$ **Đầu ra** Top 5 ảnh khớp nhất.
  - **Dữ liệu KTVIC (ảnh đời sống Việt Nam, 5 câu tham chiếu/ảnh):**
    - Phát hiện và **loại 15 ID trùng / gần trùng** giữa tập gốc huấn luyện và kiểm thử để chống rò rỉ dữ liệu.
    - Chia theo nhóm ảnh (seed 42): **3.379** huấn luyện (16.895 câu) · **375** kiểm định (1.875 câu) · **558** kiểm thử (2.790 câu).
  - **Chuẩn hóa & Từ vựng:** Unicode NFC, chữ thường, bỏ dấu câu, giữ dấu thanh tiếng Việt; tách mức âm tiết $\rightarrow$ **1.712 từ** + 4 ký hiệu (`PAD`, `BOS`, `EOS`, `UNK`).
- **Bố cục & Hình ảnh:** Chia 2 cột: trái là hộp Input $\rightarrow$ Output cho 2 tác vụ; phải là bảng phân chia dữ liệu gọn + 1 ví dụ ảnh KTVIC kèm câu mẫu tách âm tiết (*tập | thể | dục*).
- **Lời dẫn gợi ý (Vân Anh):**
  > “Hệ thống giải quyết hai tác vụ gắn với nhau: nhận một ảnh RGB để sinh một câu tiếng Việt, và nhận một câu tiếng Việt để trả về 5 ảnh phù hợp nhất. Nhóm chọn KTVIC vì đây là ảnh đời sống sinh hoạt gần với nhu cầu tìm kiếm thực tế, mỗi ảnh có 5 câu tham chiếu của người Việt. Trước khi chia tập, nhóm kiểm tra trùng lặp ảnh và phát hiện 15 ảnh trong tập huấn luyện gốc trùng hoặc gần trùng với tập kiểm thử, nên đã loại bỏ hoàn toàn để kết quả test trung thực. Văn bản được chuẩn hóa NFC, giữ dấu tiếng Việt và tách âm tiết theo khoảng trắng thành từ vựng 1.712 token.”

---

### Slide 3 · Tổng quan hệ thống & Thiết kế đối chứng công bằng [TRỌNG TÂM] (~1,0 phút)
- **Mục tiêu:** Thuyết phục hội đồng rằng phép so sánh giữa 4 mô hình không hề cảm tính mà được kiểm soát chặt mọi biến gây nhiễu.
- **Nội dung hiển thị trên slide:**
  - **Hình 1 (trung tâm/trái):** Sơ đồ 3 luồng hệ thống (`hinh1_he_thong.jpg`): (1) Sinh chú thích, (2) Tìm qua chú thích TF-IDF, (3) Tìm trực tiếp theo đặc trưng ảnh.
  - **4 mô hình cùng so sánh trên một sân chơi công bằng:**
    - **A (LSTM + Attention):** ResNet-50 đóng băng + LSTM có attention cộng tính (**15,477M** tham số).
    - **A0 (Ablation không attention):** giống hệt A, chỉ thay trọng số vùng bằng trung bình đều $1/49$.
    - **B (Transformer chuẩn):** cùng đặc trưng ResNet-50 như A, bộ giải mã Transformer 3 lớp (**15,447M** tham số — chỉ lệch **0,2%**).
    - **C (Mở rộng CLIP):** bộ giải mã giống B, đổi bộ mã hóa ảnh sang **CLIP ViT-B/32** (**14,792M** tham số).
  - **Biến cố định:** Cùng split, cùng từ vựng, cùng AdamW (`lr=3e-4`, batch 32, dropout 0,1), cùng cache 49 vùng (lưu trước để tối ưu tốc độ) và chọn epoch theo CIDEr-D tập kiểm định.
- **Bố cục & Hình ảnh:** Đặt **Hình 1 (`assets/hinh1_he_thong.jpg`)** ở bên trái/trên (khoảng 55% diện tích); bên phải là bảng tóm tắt 4 mô hình A / A0 / B / C và dòng nhấn *“Khóa công bằng: lệch tham số A vs B chỉ 0,2%”*.
- **Lời dẫn gợi ý (Vân Anh):**
  > “Đây là bức tranh tổng thể của hệ thống gồm 3 luồng: sinh câu, tìm ảnh qua câu bằng TF-IDF, và luồng tìm ảnh trực tiếp sẽ được giới thiệu ở nửa sau. Để so sánh công bằng giữa LSTM và Transformer, nhóm khóa cứng toàn bộ yếu tố ngoài kiến trúc: A, A0 và B dùng chung một cache 49 vùng trích từ ResNet-50 đóng băng, dùng chung từ vựng, chung bộ tối ưu và được cân bằng số lượng tham số ở mức ~15,5 triệu — độ chênh giữa A và B chỉ 0,2%. Ngoài ra, nhóm thiết kế thêm đối chứng A0 đặt trọng số attention cố định $1/49$ để kiểm tra xem cơ chế nhìn chọn vùng có thực sự đóng góp hay không, và mô hình C thay bộ mã hóa ảnh sang CLIP ViT-B/32.”

---

### Slide 4 · Kiến trúc hai họ bộ giải mã: LSTM vs Transformer [TRỌNG TÂM] (~1,0 phút)
- **Mục tiêu:** Cho thấy nắm chắc cơ chế toán học & kỹ thuật tự cài đặt (rất quan trọng cho 30% điểm vấn đáp).
- **Nội dung hiển thị trên slide:**
  - **Hình 2 (`hinh2_decoders.jpg`):** So sánh trực quan nhánh (a) LSTM + Attention và nhánh (b) Transformer 3 lớp.
  - **Điểm khác biệt cốt lõi ở cơ chế đọc ảnh & ngữ cảnh:**
    - **LSTM + Attention (A):** mang trạng thái ẩn $h_{t-1}$ (1.120 chiều) $\rightarrow$ chấm điểm từng vùng trong 49 vùng bằng attention cộng tính $\rightarrow$ tổng có trọng số ra $z_t$ $\rightarrow$ **nối** $[E(y_{t-1}); z_t]$ (ký hiệu `+` trên hình) đưa vào `LSTMCell`.
    - **Transformer (B, C):** không có bộ nhớ ẩn nối tiếp; dùng **3 lớp, 8 đầu attention ($d=512$)**, mỗi lớp gồm: *Masked Self-Attention* (mặt nạ nhân quả chặn nhìn từ tương lai & `PAD`) $\rightarrow$ *Cross-Attention* ($Q$ từ câu, $K, V$ từ 49 vùng ảnh) $\rightarrow$ *FFN* (Pre-LN + kết nối tắt).
  - **Phần nhóm tự cài đặt:** toàn bộ luồng attention cộng tính, các khối Transformer + mặt nạ nhân quả, vòng huấn luyện/giải mã (chỉ dùng pretrained encoder và `LSTMCell`/tensor primitives từ thư viện).
- **Bố cục & Hình ảnh:** Đặt **Hình 2 (`assets/hinh2_decoders.jpg`)** chiếm nửa trên hoặc bên trái; bên dưới/phải chia 2 cột đối chiếu nhanh: *Tuần tự + Nối ngữ cảnh* vs *Song song + Mặt nạ nhân quả*. Thêm hộp chú ý nhỏ: *Lưu ý trên Hình 2a: dấu `+` là phép nối vector $[E(y_{t-1}); z_t]$.*
- **Lời dẫn gợi ý (Vân Anh):**
  > “Đi sâu vào hai bộ giải mã do nhóm tự cài đặt: ở nhánh LSTM bên trái, mô hình giữ một trạng thái ẩn tuần tự; trước khi viết mỗi từ, lớp attention cộng tính chấm điểm 49 vùng ảnh để tạo vector ngữ cảnh $z_t$, nối cùng embedding của từ vừa viết rồi đi qua LSTMCell. Ở nhánh Transformer bên phải gồm 3 lớp 8 đầu, mô hình không lưu trạng thái ẩn mà đọc lại toàn bộ tiền tố câu qua Masked Self-Attention có mặt nạ nhân quả chặn các từ tương lai, sau đó dùng Cross-Attention để hỏi thông tin từ 49 vùng ảnh. Một chi tiết nhỏ trên sơ đồ: ký hiệu dấu cộng ở nhánh trái là phép nối hai vector lại với nhau chứ không phải cộng phần tử.”

---

### Slide 5 · Kết quả đối chứng chính & Lý giải cơ chế [TRỌNG TÂM] (~1,0 phút)
- **Mục tiêu:** Trả lời 2 câu hỏi đầu bằng số liệu test chuẩn và giải thích rõ *tại sao* (không chỉ đọc bảng).
- **Nội dung hiển thị trên slide:**
  - **Bảng kết quả test (558 ảnh · 2.790 truy vấn · giải mã tham lam, seed 42):**

| Mô hình | BLEU-1 | BLEU-4 | CIDEr-D | R@5 (%) | Sinh 558 ảnh |
| --- | ---: | ---: | ---: | ---: | ---: |
| **A** (LSTM + Att) | 64,52 | 29,08 | **78,67** | 12,90 | 0,99 s |
| **A0** (LSTM đều) | 64,00 | 29,13 | 78,48 | **13,23** | **0,82 s** |
| **B** (Trans + ResNet) | 63,64 | 26,84 | 68,66 | 10,25 | 4,27 s |
| **C** (Trans + CLIP) | **66,55** | **30,51** | 75,98 | 11,04 | 3,92 s |

  - **Hai câu trả lời rút ra:**
    1. **LSTM vượt Transformer (+10,01 CIDEr-D: 78,67 vs 68,66):** Với 3.379 ảnh và câu KTVIC ngắn, *thiên kiến quy nạp tuần tự* giúp LSTM học ổn định và ít quá khớp hơn Transformer 3 lớp (vốn phải học cả self-attention lẫn cross-attention từ đầu). Ngoài ra, LSTM sinh nhanh hơn 4–5 lần do Transformer chưa dùng KV-cache.
    2. **Attention chưa cho thấy lợi thế rõ trên 1 seed (A 78,67 vs A0 78,48; val A0 nhỉnh hơn ~1 điểm):** `layer4` của ResNet-50 đã có vùng tiếp nhận lớn chứa sẵn ngữ cảnh tổng quát; khi kết hợp trạng thái ẩn 1.120 chiều trên ảnh có chủ thể trung tâm, trung bình 49 vùng đã giữ đủ phần lớn thông tin cốt lõi.
- **Bố cục & Hình ảnh:** Nửa trên là bảng rút gọn (tô màu nhấn ô **78,67**, **30,51**, **13,23**); nửa dưới là 2 hộp giải thích ngắn gọn (trái: *Tại sao LSTM thắng B?*, phải: *Tại sao A ≈ A0?*).
- **Lời dẫn gợi ý (Vân Anh):**
  > “Khi chạy trên 558 ảnh kiểm thử bằng giải mã tham lam, kết quả trả lời rõ hai câu hỏi đầu tiên. Thứ nhất, cùng đặc trưng ResNet-50 và cùng ~15,5 triệu tham số, LSTM có attention đạt 78,67 CIDEr-D, bỏ xa Transformer tới 10,01 điểm. Lý do là với tập huấn luyện 3.379 ảnh và cấu trúc câu ngắn, thiên kiến quy nạp tuần tự của LSTM giúp mô hình học chuyển tiếp từ hiệu quả hơn, trong khi Transformer thiếu thiên kiến đó và phải học đồng thời cả self-attention lẫn cross-attention từ đầu. Thứ hai, đối chứng A0 không dùng attention đạt 78,48, gần như ngang ngửa A, thậm chí nhỉnh hơn 1 điểm trên tập kiểm định — điều này cho thấy đặc trưng `layer4` của ResNet-50 vốn có vùng tiếp nhận rộng nên trung bình vùng vẫn đủ sức nắm bối cảnh chính trên một seed đơn lẻ.”

---

### Slide 6 · Mở rộng 1: Đổi bộ mã hóa sang CLIP ViT-B/32 (B vs C) (~1,0 phút)
- **Mục tiêu:** Chứng minh tác động của mở rộng CLIP một cách chắc chắn qua 5 seed chứ không dựa vào 1 lần chạy hên xui, rồi chuyển giao tự nhiên sang Khánh Linh.
- **Nội dung hiển thị trên slide:**
  - **Đổi bộ mã hóa cho cùng bộ giải mã Transformer (B $\rightarrow$ C):**
    - Test (seed 42): CIDEr-D tăng **+7,32** (68,66 $\rightarrow$ **75,98**); dẫn đầu cả bốn bậc BLEU (BLEU-4: 26,84 $\rightarrow$ **30,51**).
    - **Kiểm chứng độ ổn định qua 5 seed (1, 2, 3, 4, 42)** trên tập kiểm định: C vượt B ở **5/5 cặp seed** — trung bình **79,50 ± 2,19** so với **72,22 ± 2,36** (tăng +4,48 đến +9,45 điểm; lặp lại trên RTX 2050 cũng tăng trung bình +9,38 điểm).
  - **Lưu ý khoa học trung thực:** Chênh lệch B/C phản ánh đồng thời việc đổi kiến trúc (ResNet-50 $\rightarrow$ ViT-B/32), nguồn tiền huấn luyện (ImageNet $\rightarrow$ cặp ảnh–văn bản CLIP) và tiền xử lý (co thẳng $\rightarrow$ cắt giữa).
  - **Chuyển tiếp:** Dù A đạt CIDEr-D cao nhất và C dẫn BLEU, **tìm ảnh qua chú thích vẫn chỉ đạt ~10–13% Recall@5** — câu chuyện tiếp theo sẽ do Khánh Linh trình bày.
- **Bố cục & Hình ảnh:** Bên trái là **Hình 3 (`assets/hinh3_seed_comparison.jpg`)** (biểu đồ Dumbbell 5 seed rất trực quan); bên phải là 3 ý tóm tắt kết quả + lưu ý đối chứng.
- **Lời dẫn gợi ý (Vân Anh):**
  > “Để kiểm tra phần mở rộng thứ nhất của đề tài, nhóm giữ nguyên bộ giải mã Transformer và đổi bộ mã hóa sang CLIP ViT-B/32. Trên tập test, mô hình C tăng 7,32 điểm CIDEr-D và dẫn đầu cả bốn bậc BLEU. Để chắc chắn kết quả này không phải do may mắn một seed, nhóm chạy đối chứng 5 cặp seed độc lập: như biểu đồ bên trái, CLIP vượt ResNet-50 ở cả 5 trên 5 lần chạy trên Kaggle T4 và tái lặp xu hướng tương tự trên RTX 2050. Tuy nhiên nhìn sang cột tìm ảnh ở slide trước, cả 4 mô hình đều chỉ đạt Recall@5 từ 10 đến 13%. Liệu tối ưu cho câu chú thích hay hơn nữa có giải quyết được việc tìm ảnh hay không? Em xin nhường phần tiếp theo cho bạn Khánh Linh.”

---

## NỬA 2 — PHẠM THỊ KHÁNH LINH (Slide 7–12 · ~6,0 phút)

### Slide 7 · Vận dụng cao 1: Nâng chất lượng chú thích bằng Beam Search & SCST [TRỌNG TÂM] (~1,0 phút)
- **Mục tiêu:** Trình bày 2 kỹ thuật giải mã & học tăng cường nâng cao áp dụng lên mô hình tốt nhất A, giữ tính nghiêm ngặt thống kê.
- **Nội dung hiển thị trên slide:**
  - **Bài toán đặt ra:** Giải mã tham lam chốt từ cục bộ từng bước; huấn luyện cross-entropy lại không tối ưu trực tiếp thước đo CIDEr-D.
  - **Bước 1 — Beam Search ($K=3$, chuẩn hóa độ dài $\gamma=0{,}7$, không cần train lại):**
    - Giữ $K=3$ chuỗi ứng viên tốt nhất theo $\text{score}(y) = \frac{1}{T^\gamma}\sum \log p_\theta(y_t\mid y_{<t}, I)$.
    - CIDEr-D test nhảy từ **78,67 $\rightarrow$ 86,12** (+7,45 điểm; Bootstrap CI 95%: **$[1{,}97;\,13{,}27]$** — có ý nghĩa thống kê).
  - **Bước 2 — Tinh chỉnh trực tiếp theo CIDEr-D (SCST, baseline Luo 2020):**
    - Lấy mẫu $S=5$ câu cho mỗi ảnh, thưởng câu cao hơn trung bình 4 câu còn lại ($R(y^s) - b_s$), phạt câu thấp hơn.
    - Trung bình 3 seed (42–44): CIDEr-D test đạt **89,70 ± 2,70** (seed 42 đạt 89,48; val 98,93).
    - *Kết luận thận trọng:* 3/3 seed đều vượt giải mã tham lam, nhưng mới có 1/3 seed vượt beam search có ý nghĩa thống kê ($[0{,}71;\,12{,}14]$).
- **Bố cục & Hình ảnh:** Dạng luồng 3 bậc từ trái sang phải: *Greedy (78,67)* $\rightarrow$ *Beam Search (86,12)* $\rightarrow$ *SCST + Beam (89,70 avg)* kèm hộp giải thích trực quan cơ chế tự phê bình của SCST (câu hay được tăng xác suất, câu dở bị giảm).
- **Lời dẫn gợi ý (Khánh Linh):**
  > “Cảm ơn Vân Anh. Bắt đầu từ mô hình mạnh nhất là A với 78,67 điểm CIDEr-D, nhóm thử đẩy chất lượng chú thích lên sâu hơn bằng hai kỹ thuật. Thứ nhất là Beam Search với độ rộng chùm 3 và hệ số bù độ dài 0,7 — không cần huấn luyện lại mà điểm CIDEr-D trên test tăng ngay lên 86,12, có ý nghĩa thống kê qua kiểm định bootstrap 95%. Thứ hai, để giải quyết việc huấn luyện cross-entropy từng từ khác với thước đo CIDEr-D cả câu, nhóm tinh chỉnh A bằng học tăng cường SCST theo biến thể của Luo 2020: lấy mẫu 5 câu mỗi ảnh và dùng trung bình 4 câu còn lại làm mức chuẩn. Điểm trung bình 3 seed lên tới 89,70. Tuy nhiên chúng em ghi nhận thận trọng là so với beam search, độ chênh của SCST chỉ đạt ý nghĩa thống kê ở 1 trên 3 lần chạy.”

---

### Slide 8 · Nghịch lý bất ngờ: Điểm chú thích tăng vọt nhưng tìm ảnh đứng yên [TRỌNG TÂM] (~1,0 phút)
- **Mục tiêu:** Đưa ra phát hiện nghiên cứu đắt giá nhất bài — trả lời thẳng câu hỏi mở đầu Slide 1 và tạo động lực cho bước ngoặt Slide 10.
- **Nội dung hiển thị trên slide:**
  - **Bảng đối chiếu đánh đổi trên 558 ảnh test (mô hình A):**

| Chiến lược của A | CIDEr-D test | Số câu duy nhất (/558) | Recall@5 TF-IDF |
| --- | ---: | ---: | ---: |
| Tham lam | 78,67 | **402** | 12,90% |
| Beam search | 86,12 | 335 | 13,08% |
| SCST (seed 42) | **89,48** | **255** *(~248 avg)* | 13,62% |

  - **Hiện tượng sụt đa dạng (Diversity Collapse):** Khi tối ưu CIDEr-D, mô hình học cách chọn những khung câu an toàn, phổ biến nhất của KTVIC $\rightarrow$ số câu khác nhau tụt từ **402 xuống 255** (hơn một nửa số ảnh dùng chung câu với ảnh khác!).
  - **Lệch mục tiêu giữa hai bài toán:**
    - *Chấm chú thích:* thưởng câu giống mẫu số đông của người viết.
    - *Tìm ảnh:* đòi hỏi chi tiết **đặc trưng riêng** để phân biệt ảnh này với 557 ảnh khác.
- **Bố cục & Hình ảnh:** Nửa trái là **Biểu đồ 2 trục / 3 thanh xu hướng cần vẽ mới** (xem Checklist ảnh mới #1: đường CIDEr-D đi lên dốc, đường Số câu duy nhất tụt dốc, đường Recall@5 đi ngang phẳng lặng); nửa phải là 2 gạch đầu dòng đúc kết nghịch lý.
- **Lời dẫn gợi ý (Khánh Linh):**
  > “Nhưng khi kiểm tra xem câu chú thích điểm cao hơn có giúp tìm ảnh tốt hơn không, nhóm gặp một phát hiện rất thú vị. Nhìn vào biểu đồ: trong khi CIDEr-D tăng từ 78,67 lên gần 90 điểm, thì tỷ lệ tìm đúng ảnh ở top 5 gần như đứng im quanh mức 13%. Nguyên nhân nằm ở cột giữa: số lượng câu chú thích khác nhau trên 558 ảnh tụt mạnh từ 402 xuống chỉ còn 255 câu. Tức là mô hình càng tối ưu cho thước đo CIDEr-D thì càng có xu hướng dùng các mẫu câu chung chung an toàn. Điều đó tốt cho điểm chấm câu, nhưng lại làm các ảnh trở nên giống hệt nhau khi đem đi tìm kiếm.”

---

### Slide 9 · Chẩn đoán lỗi có bằng chứng: Chấm mù 40 ảnh & Ba ca điển hình [TRỌNG TÂM] (~1,0 phút)
- **Mục tiêu:** Chứng minh nhóm không đoán mò lý do mà soi tận tay từng câu lỗi, đo đồng thuận giữa hai người và kiểm tra bản đồ attention.
- **Nội dung hiển thị trên slide:**
  - **Chấm lỗi thủ công mù trên 40 ảnh test (120 câu của A, A0, B):**
    - Độ đồng thuận trên 10 ảnh chung: **168/172 ô rõ (97,67%)**.
    - Tỷ lệ câu có $\ge 1$ lỗi: **A: 20/34**, **A0: 23/33**, **B: 24/34**.
    - Đặc trưng lỗi khác nhau: **B sai quan hệ nhiều nhất (7/38)**; **A hay bịa chi tiết nhất (11/40)**.
  - **Hình 4 (`scene_3091.jpg`, `attention_3091.jpg`, `scene_297.jpg`, `scene_4568.jpg`) & 3 bài học từ ca thực tế:**
    1. **Ảnh 3091 (Đúng người, sai hành động):** A viết *“chụp ảnh tập thể dục”*, khi sinh từ *“chụp”* attention nhìn vào ô gần bánh xe đạp (11,05%), nhưng A0 cũng sai tương tự $\rightarrow$ lỗi do **thiên kiến ngôn ngữ** của bộ giải mã.
    2. **Ảnh 297 (Thiếu 1 từ khóa, rớt 392 hạng):** Truy vấn tìm *“kệ hàng”*, nhưng B chỉ viết *“người đứng trong siêu thị”* $\rightarrow$ cosine 0,0134, rơi xuống **hạng 392**, nhường hạng 1 cho ảnh 4568 (0,6941).
    3. **Ảnh 8678 (Hòa điểm 7 ảnh):** A sinh cùng một câu cho 7 ảnh (cùng cosine 0,8789); ảnh đúng xếp hạng 7 theo ID $\rightarrow$ lọt khỏi top 5.
  - **Ghi chú thêm:** Lệch tần suất từ (từ *“người”* 7.050 lần vs *“bánh”* 125 lần) khiến A bỏ sót hoàn toàn từ *“bánh”* ở cả 11 ảnh kiểm định/test có bánh.
- **Bố cục & Hình ảnh:** Trên cùng xếp 4 ảnh của **Hình 4** (`scene_3091.jpg`, `attention_3091.jpg`, `scene_297.jpg`, `scene_4568.jpg`) thành 1 hàng ngang có nhãn ngắn; phía dưới chia 2 cột: trái tóm tắt số liệu chấm mù 40 ảnh, phải giải thích ngắn gọn 3 ca lỗi 3091, 297 và 8678.
- **Lời dẫn gợi ý (Khánh Linh):**
  > “Để nhìn rõ mô hình đang vấp ở đâu, hai thành viên tiến hành chấm lỗi thủ công ẩn tên mô hình trên 40 ảnh test với độ đồng thuận 97,67%. Transformer hay sai quan hệ giữa các đối tượng nhất, còn LSTM lại hay suy diễn thêm chi tiết quen thuộc. Quan sát ba ca điển hình giúp giải thích tận gốc vì sao tìm ảnh qua chú thích bị nghẽn: Ở ảnh 3091, người đang tập thể dục bị A lẫn A0 chèn thêm chữ 'chụp ảnh' do thiên kiến ngôn ngữ chứ không hẳn vì attention nhìn lệch. Ở ảnh 297 chụp siêu thị, B bỏ sót đúng chữ 'kệ hàng' nên ảnh đúng rơi xuống tận hạng 392. Còn ở ảnh 8678, A viết một câu giống nhau cho 7 ảnh khiến ảnh đúng bị đẩy xuống hạng 7 ra ngoài top 5. Tóm lại, một câu chú thích ngắn luôn làm rơi rụng thông tin thị giác của bức ảnh.”

---

### Slide 10 · Vận dụng cao 2: Đột phá tìm ảnh trực tiếp bằng phép chiếu đa phương thức [TRỌNG TÂM] (~1,0 phút)
- **Mục tiêu:** Giải thích thật sáng rõ giải pháp kỹ thuật đã giải quyết triệt để nút thắt tìm ảnh, nhấn mạnh chi tiết toán học đắt giá (dạng đối ngẫu + phát hiện học thuộc tập train).
- **Nội dung hiển thị trên slide:**
  - **Ý tưởng giải quyết nút thắt:** Bỏ qua bước sinh chú thích trung gian; đưa trực tiếp đặc trưng ảnh vào không gian ngữ nghĩa 384 chiều của câu tiếng Việt (**MiniLM đa ngôn ngữ đóng băng**).
  - **Cách làm 3 bước (học nhanh bằng nghiệm đóng, không cần train lặp):**
    1. *Vector ảnh $x$:* ghép tổng hợp `mean + max` trên 49 vùng của **ResNet-50** (sau ReLU + $\sqrt{\cdot}$, 4.096 chiều) và **CLIP ViT-B/32** (1.536 chiều) $\rightarrow$ **5.632 chiều**, chuẩn hóa theo tập train.
    2. *Vector đích câu $t_i$:* trung bình vector MiniLM của 5 câu tham chiếu, quy tâm trừ $\mu_{\text{train}}$, chuẩn hóa L2.
    3. *Phép chiếu hồi quy Ridge dạng đối ngẫu ($\lambda=1$):* giải $W = X^\top(XX^\top + \lambda I)^{-1}T$ (chỉ nghịch đảo ma trận $3.379\times3.379$ thay vì $5.632\times5.632$).
  - **Bước nhảy vọt trên 2.790 truy vấn test:**
    - TF-IDF qua chú thích A: R@1 **3,84%** · R@5 **12,90%** · R@10 **19,39%** · Hạng TV **71**
    - ResNet-50 + MiniLM: R@1 **10,61%** · R@5 **30,22%** · R@10 **41,36%** · Hạng TV **17**
    - **ResNet-50 + CLIP + MiniLM:** R@1 **16,42%** · R@5 **39,43%** · R@10 **52,29%** · Hạng TV **9** *(gấp >3 lần R@5, Bootstrap CI 95% có ý nghĩa thống kê ở cả hai bước tăng)*
  - **Cảnh báo rò rỉ kiểm định:** Phát hiện phép chiếu học thuộc trên ảnh đã học (R@5 **80,1%** trên train vs **44,4%** trên val) $\rightarrow$ chỉ đánh giá trên ảnh chưa học!
- **Bố cục & Hình ảnh:** Nửa trái là sơ đồ nhỏ 3 bước (Ảnh $\rightarrow$ ResNet+CLIP $\xrightarrow{\text{Ridge } W}$ Không gian 384d $\leftrightarrow$ Câu $\rightarrow$ MiniLM) + công thức $W$; nửa phải là **Biểu đồ cột ngang so sánh 3 phương pháp (ảnh mới #2)** nhấn mạnh con số **12,90% $\rightarrow$ 39,43%** và hạng **71 $\rightarrow$ 9**.
- **Lời dẫn gợi ý (Khánh Linh):**
  > “Từ chẩn đoán đó, nhóm quyết định bỏ bước trung gian qua chú thích để tìm ảnh trực tiếp. Nhóm dùng bộ mã hóa câu đa ngôn ngữ MiniLM đóng băng biểu diễn truy vấn tiếng Việt thành vector 384 chiều, đồng thời ghép đặc trưng 49 vùng từ cả ResNet-50 lẫn CLIP thành vector ảnh 5.632 chiều. Vì số chiều đặc trưng ảnh lớn hơn số ảnh huấn luyện 3.379, thay vì huấn luyện lặp lại hoặc nghịch đảo ma trận cỡ 5.632, nhóm giải trực tiếp hồi quy ridge dạng đối ngẫu $W = X^\top(XX^\top+\lambda I)^{-1}T$ với ma trận chỉ 3.379×3.379. Kết quả trên tập kiểm thử tạo bước nhảy vọt: Recall@5 tăng từ 12,90% lên 30,22% với riêng ResNet-50, và lên tới 39,43% khi ghép thêm CLIP — tức gấp hơn 3 lần, đồng thời kéo hạng trung vị của ảnh đúng từ 71 xuống chỉ còn hạng 9. Nhóm cũng kiểm tra chéo và phát hiện phép chiếu đạt tới 80,1% nếu tìm ngay trên ảnh tập train so với 44,4% trên val, nên luôn khóa kho tìm kiếm vào ảnh chưa từng học.”

---

### Slide 11 · Demo trực tiếp ứng dụng ViCaption (Offline) [TRỌNG TÂM — DEMO ~2,0 phút]
- **Mục tiêu:** Giải thích rõ hai chế độ tìm kiếm trong demo, chạy demo live mượt mà hai chức năng (sinh chú thích + tìm ảnh), đồng thời có sẵn ảnh chụp dự phòng.
- **Làm rõ hai chế độ tìm ảnh trong ứng dụng web ViCaption (để Khánh Linh giải thích rành mạch nếu hội đồng hỏi):**
  - **Chế độ TF-IDF mặc định (`python -m scripts.run_web_demo`):**
    - *Bản chất là gì?* Khi chạy lệnh cơ bản không kèm cờ `--visual-index`, web nạp chỉ mục `artifacts/retrieval/ktvic_a_val.npz` chứa **375 câu chú thích do mô hình A tự sinh** trên tập kiểm định. Khi bạn gõ câu tiếng Việt, hệ thống tính vector trọng số từ hiếm **TF-IDF** rồi so khớp từ khóa trực tiếp với 375 câu chú thích đó và trả về tối đa 5 ảnh có điểm cosine dương (hiển thị kèm từ khóa trùng và phần trăm khớp).
    - *Ưu & nhược:* Rất nhanh, chạy nhẹ trên CPU không cần mô hình văn bản ngoài, giải thích được trùng từ nào — nhưng nếu câu của A bỏ sót từ khóa (như chữ *"kệ"*), hệ thống không tìm ra.
  - **Chế độ Tìm theo đặc trưng ảnh (`--visual-index artifacts/retrieval/visual/ktvic_val.pt`):**
    - *Bản chất là gì?* Dùng **MiniLM** (nạp từ cache local offline) mã hóa câu bạn gõ thành vector 384 chiều, rồi so cosine trực tiếp với vector đặc trưng ảnh đã chiếu sẵn trong `ktvic_val.pt` (ResNet-50 chiếu vào không gian MiniLM, nâng Recall@5 val từ 16,69% lên 33,28%; vẫn hiển thị chú thích của A dưới mỗi thẻ ảnh để đối chiếu).
- **Nội dung hiển thị trên slide:**
  - **Tên hệ thống:** ViCaption — Ứng dụng Web chạy 100% Offline (115 kiểm thử tự động đạt)
  - **2 chức năng trực tiếp:**
    1. *Sinh chú thích:* Tải ảnh bất kỳ (JPG/PNG/WEBP) $\rightarrow$ Mô hình A sinh câu tiếng Việt (~0,5–1 giây).
    2. *Tìm kiếm ảnh bằng câu tiếng Việt:* đối chiếu **Chế độ TF-IDF (qua chú thích A)** vs **Chế độ Đặc trưng ảnh (MiniLM + Ridge)** trên cùng 375 ảnh kiểm định.
  - **Ảnh chụp so sánh nhanh (dự phòng & đối chiếu trực quan ngay trên slide):** Đặt 1 ảnh chụp màn hình ghép 2 kết quả của cùng một truy vấn tiếng Việt (trái: TF-IDF trượt hoặc trả ít ảnh đúng; phải: Visual Search trả trúng ảnh ngay top đầu).
- **Kịch bản thao tác Demo Live (2 phút — dặn Khánh Linh chuẩn bị trước khi vào phòng):**
  - *Cách chạy mượt nhất không phải tắt/bật server:* Trước giờ trình bày, mở sẵn 2 cửa sổ terminal ở gốc repo:
    - Cổng `8000` (chế độ TF-IDF cũ): `python -m scripts.run_web_demo --port 8000 --no-browser`
    - Cổng `8001` (chế độ Visual Search mới): `python -m scripts.run_web_demo --visual-index artifacts/retrieval/visual/ktvic_val.pt --port 8001 --no-browser`
    *(Lưu ý kiểm tra trước trên máy thuyết trình xem đã có file `artifacts/retrieval/visual/ktvic_val.pt` và cache MiniLM chưa; nếu chỉ chạy được một bản thì ưu tiên chạy bản Visual Search và dùng ảnh chụp màn hình trên Slide 11 để minh họa bản TF-IDF).*
  - *Thứ tự bấm khi nói (~2 phút):*
    1. Chuyển sang cửa sổ trình duyệt tab Visual Search (`127.0.0.1:8001`), tải lên 1 ảnh đời sống KTVIC (chuẩn bị sẵn 1 ảnh sinh đúng đẹp và có thể thử nhanh 1 ảnh khó) $\rightarrow$ bấm sinh chú thích $\rightarrow$ chỉ cho thầy/cô thấy câu tiếng Việt xuất hiện dưới 1 giây.
    2. Chuyển sang mục Tìm kiếm ảnh: gõ 1 câu có yếu tố đồng nghĩa hoặc chi tiết hay bị caption bỏ sót (ví dụ câu về *kệ hàng trong siêu thị* hoặc *người đang dắt/đạp xe đạp*) trên tab **TF-IDF (`:8000`)** $\rightarrow$ cho thấy chỉ tìm được khi caption vô tình chứa đúng từ khóa.
    3. Gõ chính câu đó sang tab **Visual Search (`:8001`)** $\rightarrow$ cho thấy top 5 ảnh khớp bối cảnh hiện ra ngay dù chú thích bên dưới của A đôi khi không nhắc đủ từ khóa đó!
- **Lời dẫn gợi ý (Khánh Linh):**
  > “Toàn bộ kết quả trên được nhóm đóng gói thành ứng dụng web ViCaption chạy hoàn toàn offline, không phụ thuộc mạng ngoài. Ở đây nhóm có hai chế độ tìm kiếm để đối chiếu trực tiếp: bản mặc định chạy TF-IDF so câu truy vấn với chú thích do mô hình A tự sinh ra — tức đại diện cho luồng tìm qua câu; còn bản nâng cấp nạp chỉ mục đặc trưng ảnh kết hợp MiniLM để so trực tiếp câu với vector ảnh. Sau đây em xin phép demo nhanh hai chức năng: đầu tiên là tải một ảnh lên để mô hình A sinh chú thích tiếng Việt; tiếp theo em gõ cùng một câu mô tả vào hai chế độ để thầy/cô thấy trực tiếp sự khác biệt khi câu sinh bỏ sót từ khóa so với khi đối chiếu trực tiếp đặc trưng ảnh.”

---

### Slide 12 · Hạn chế trung thực, Hướng phát triển & Thông điệp chốt (~0,5 phút)
- **Mục tiêu:** Khép lại bài nói gọn gàng, thể hiện tư duy khoa học chín chắn (biết rõ giới hạn của mình) và nhắc lại 3 thông điệp đắt nhất.
- **Nội dung hiển thị trên slide:**
  - **3 thông điệp chốt:**
    1. Dữ liệu vừa và nhỏ (3.379 ảnh): **LSTM + Attention vượt Transformer** (+10,01 CIDEr-D); đổi sang **CLIP** nâng mạnh Transformer qua **5/5 seed**.
    2. Tối ưu CIDEr-D bằng **Beam Search / SCST** nâng điểm câu lên ~86–90 nhưng làm giảm đa dạng (402 $\rightarrow$ 255) và **không kéo Recall@5 tăng theo**.
    3. So khớp trực tiếp **ResNet-50 + CLIP $\rightarrow$ MiniLM** giải quyết nút thắt tìm ảnh (**Recall@5: 12,90% $\rightarrow$ 39,43%**, hạng trung vị **71 $\rightarrow$ 9**).
  - **Hạn chế tự nhìn nhận & Hướng tới:**
    - Bảng chính & SCST mới kiểm trên 1–3 seed; tách từ mức âm tiết chia đôi từ ghép (như *thể dục*).
    - Tìm ảnh gán 1 ID đúng cho mỗi câu, bỏ qua các ảnh đồng nghĩa trong kho; truy vấn đơn từ vẫn yếu (13,2% trên 295 từ đơn).
    - *Hướng mở rộng:* tách từ mức từ tiếng Việt, mở rộng SCST & nhiều seed cho cả B/C, đánh giá tìm ảnh đa đáp án.
- **Bố cục & Hình ảnh:** Nền tối giản đối xứng Slide 1, chia 2 khối: *3 điều rút ra* (nổi bật) và *Hạn chế & Hướng đi tiếp* (nhỏ hơn, gọn gàng), kèm câu *“Cảm ơn thầy/cô đã lắng nghe — Nhóm sẵn sàng phần demo/vấn đáp”*.
- **Lời dẫn gợi ý (Khánh Linh):**
  > “Tổng kết lại, nghiên cứu của nhóm rút ra ba điểm chính: trên tập ảnh KTVIC cỡ vừa, LSTM thắng Transformer nhờ thiên kiến quy nạp tuần tự, trong khi CLIP cải thiện rõ rệt bộ mã hóa của Transformer qua 5/5 seed; tối ưu CIDEr-D làm câu sinh an toàn và trùng lặp hơn nên không giúp tìm ảnh tốt hơn; và muốn tìm ảnh hiệu quả cần so khớp trực tiếp biểu diễn đa phương thức, giúp tăng gấp ba lần Recall@5 lên 39,43%. Nhóm cũng nhìn nhận rõ các hạn chế về cỡ mẫu lặp seed, tách từ âm tiết và đánh giá tìm ảnh một đáp án để tiếp tục hoàn thiện. Em xin cảm ơn thầy/cô và rất mong nhận được câu hỏi từ hội đồng.”

---

## Phụ lục 1 · Checklist hình ảnh cho Khánh Linh chuẩn bị

### A. Ảnh đã có sẵn trong repo (dùng ngay)
1. `assets/hinh1_he_thong.jpg` $\rightarrow$ dùng cho **Slide 3**.
2. `assets/hinh2_decoders.jpg` $\rightarrow$ dùng cho **Slide 4**. *(Lưu ý nhỏ: nếu muốn slide sắc nét hơn, có thể sửa chữ `+` trong vòng tròn nhánh (a) thành `concat` hoặc `nối`, còn nếu giữ nguyên thì giữ câu chú thích trên slide).*
3. `assets/hinh3_seed_comparison.jpg` $\rightarrow$ dùng cho **Slide 6**.
4. `assets/scene_3091.jpg`, `attention_3091.jpg`, `scene_297.jpg`, `scene_4568.jpg` $\rightarrow$ xếp 4 ảnh ngang cho **Slide 9**.
5. *(Tham khảo thêm nếu cần ảnh ví dụ lỗi val/test phụ)*: `reports/assets/caption_error_test_examples.jpg`.

### B. 3–4 hình/biểu đồ mới nên chuẩn bị thêm để slide cực rõ & thuyết phục
1. **Biểu đồ đánh đổi cho Slide 8 (rất nên có):**
   - *Dạng biểu đồ:* 3 mốc trên trục hoành (`Tham lam`, `Beam Search`, `SCST seed 42`). Vẽ 2 biểu đồ cột/đường đặt cạnh nhau hoặc 2 trục tung:
     - Cột/đường 1: **CIDEr-D test** đi lên: `78,67` $\rightarrow$ `86,12` $\rightarrow$ `89,48`.
     - Đường 2: **Số câu duy nhất (/558)** tụt xuống: `402` $\rightarrow$ `335` $\rightarrow$ `255`.
     - Đường nhấn màu nổi: **Recall@5 (%)** đi ngang: `12,90%` $\rightarrow$ `13,08%` $\rightarrow$ `13,62%`.
2. **Biểu đồ bước nhảy vọt tìm ảnh cho Slide 10 (rất nên có):**
   - *Dạng biểu đồ:* Cột nhóm so sánh 3 phương pháp (`TF-IDF qua chú thích A`, `ResNet-50 + MiniLM`, `ResNet-50 + CLIP + MiniLM`) theo 3 chỉ số `R@1`, `R@5`, `R@10`:
     - `3,84 / 12,90 / 19,39`
     - `10,61 / 30,22 / 41,36`
     - `16,42 / 39,43 / 52,29`
   - Kèm hộp số nổi bật bên cạnh: **Hạng trung vị: `71` $\rightarrow$ `17` $\rightarrow$ `9`**.
3. **Ảnh chụp màn hình so sánh 2 chế độ Demo cho Slide 11 (bắt buộc làm dự phòng):**
   - Bật demo trên máy, chụp lại 1 ảnh kết quả của chế độ **TF-IDF** và 1 ảnh của chế độ **Visual Search** cho **cùng 1 câu truy vấn** (ví dụ câu về *kệ hàng* hoặc *đạp xe*) đặt cạnh nhau trên Slide 11. Vừa giúp người nghe thấy rõ ngay sự khác biệt trên slide, vừa làm bảo hiểm nếu phòng thi gặp trục trặc lúc chạy live.
4. *(Tùy chọn cho Slide 5)*: Nếu muốn Slide 5 sinh động hơn bảng số thuần túy, có thể vẽ nhanh 1 biểu đồ cột mini so 4 giá trị CIDEr-D (`78,67` · `78,48` · `68,66` · `75,98`) ngay cạnh bảng.

---

## Phụ lục 2 · Bộ 8 câu hỏi vấn đáp khó (dành cho 30% điểm cá nhân)

> Theo rubric đề tài, mỗi thành viên phải trả lời được **cả phần mình lẫn ít nhất 1 câu về phần của bạn**, và nếu điểm vấn đáp `< 4/10` thì điểm tổng kết bị khống chế tối đa `5/10`. Hai bạn nên ôn chéo kỹ 8 câu sau:

1. **Vì sao phép chiếu trực tiếp dùng công thức $W = X^\top(XX^\top + \lambda I)^{-1}T$ thay vì $(X^\top X + \lambda I)^{-1}X^\top T$?**
   - *Gợi ý trả lời:* Đây là dạng đối ngẫu của hồi quy ridge (Woodbury / dual ridge). Ma trận đặc trưng ảnh ghép (ResNet-50 + CLIP) có số chiều $D = 5.632$, lớn hơn số ảnh huấn luyện $N = 3.379$. Dạng chuẩn phải nghịch đảo ma trận $5.632 \times 5.632$, còn dạng đối ngẫu chỉ nghịch đảo ma trận $N \times N$ ($3.379 \times 3.379$) nên nhẹ hơn và ổn định số học hơn, cho cùng nghiệm tối ưu.
2. **Tại sao Transformer (B) lại thua LSTM (A) tới 10 điểm CIDEr-D dù cùng ResNet-50 và xấp xỉ 15,5M tham số?**
   - *Gợi ý trả lời:* Tập huấn luyện chỉ có 3.379 ảnh và câu mô tả KTVIC ngắn, có mẫu câu lặp lại. LSTM có *thiên kiến quy nạp tuần tự* tự nhiên nên học chuyển tiếp từ nhanh với ít dữ liệu; còn Transformer 3 lớp không có thiên kiến tuần tự, phải học đồng thời ma trận $Q, K, V$ cho cả self-attention và cross-attention từ đầu nên dễ quá khớp hơn trên tập nhỏ.
3. **Tại sao A0 (không attention) lại cho điểm CIDEr-D gần bằng A (78,48 vs 78,67) và thậm chí cao hơn ở Recall@5?**
   - *Gợi ý trả lời:* Đầu ra `layer4` của ResNet-50 có vùng tiếp nhận rất rộng, bản thân mỗi ô đã mang ngữ cảnh xung quanh nên trung bình 49 vùng vẫn giữ được thông tin chủ thể chính. Hơn nữa bảng chính chỉ chạy 1 seed nên chênh lệch nhỏ (0,19 CIDEr-D; 9 truy vấn top 5 trên tổng 2.790 — CI 95% chứa 0) nằm trong dao động ngẫu nhiên.
4. **Trong Transformer decoder (B, C), mặt nạ $M$ được cài đặt như thế nào? Nếu bỏ `PAD` mask hoặc bỏ causal mask thì chuyện gì xảy ra?**
   - *Gợi ý trả lời:* Mặt nạ $M$ chặn đồng thời 2 thứ trong self-attention: (i) vị trí tương lai $j > t$ (causal mask) để lúc huấn luyện mô hình không nhìn trộm đáp án phía sau; (ii) các vị trí đệm `PAD` để không lấy nhiễu từ ô trống. Khi cài đặt, trước softmax gán giá trị hữu hạn nhỏ nhất của kiểu dữ liệu (`finfo.min`) rồi ép trọng số các ô bị che về 0 sau softmax (tránh `NaN` khi cả hàng bị che).
5. **Tại sao Transformer sinh 558 câu mất 4,27 giây, chậm hơn LSTM (0,99 giây) tới 4 lần dù lúc train mỗi epoch lại nhanh hơn?**
   - *Gợi ý trả lời:* Lúc *train*, toàn bộ câu tham chiếu đã có sẵn nên Transformer tính song song cả chuỗi một lần (nhanh hơn vòng lặp `for` từng bước của LSTM). Lúc *sinh câu* (autoregressive), nhóm chưa cài KV-cache nên mỗi bước phải chạy lại self-attention trên toàn bộ tiền tố từ đầu đến bước $t$, khiến độ phức tạp tăng thành $O(T^2)$ thay vì $O(1)$ mỗi bước như `LSTMCell`.
6. **Tại sao không dùng luôn cặp encoder Ảnh + encoder Văn bản của CLIP để tìm ảnh tiếng Việt mà phải dùng MiniLM + Ridge?**
   - *Gợi ý trả lời:* CLIP ViT-B/32 gốc được huấn luyện bằng tiếng Anh nên bộ mã hóa văn bản của CLIP không hiểu tiếng Việt. Nhóm chọn giữ nguyên bộ mã hóa ảnh CLIP (và ResNet-50) làm đặc trưng thị giác, còn câu tiếng Việt giao cho MiniLM đa ngôn ngữ, rồi dùng phép chiếu Ridge làm cầu nối hai không gian trên 3.379 ảnh train KTVIC.
7. **SCST hoạt động thế nào và tại sao dùng điểm trung bình 4 câu còn lại của Luo (2020) thay vì dùng greedy baseline như Rennie et al. (2017)?**
   - *Gợi ý trả lời:* Vì CIDEr-D không khả vi nên không lấy đạo hàm trực tiếp được; SCST dùng policy gradient thưởng/phạt log xác suất của câu lấy mẫu theo độ chênh $(R(y^s) - b_s)$. Lấy mẫu $S=5$ câu và lấy trung bình $S-1=4$ câu còn lại làm baseline $b_s$ vẫn giữ ước lượng gradient không chệch (vì $b_s$ không phụ thuộc $y^s$), đồng thời giảm phương sai và giúp mô hình học mượt hơn khi greedy baseline dễ bị kẹt.
8. **Nếu cho thêm 1 tuần và GPU mạnh hơn, bạn sẽ sửa hoặc thử gì đầu tiên?**
   - *Gợi ý trả lời:* (1) Đồng bộ hoàn toàn phần mã và trọng số trên `main` GitHub, chạy đủ 5 seed cho cả A, A0, B, C và chạy beam search + SCST trên cả B, C; (2) Thử bộ tách từ tiếng Việt (mức từ thay vì âm tiết) và giảm hiện tượng lặp khuôn mẫu bằng coverage/diverse beam search; (3) Thay phép chiếu tuyến tính Ridge bằng tinh chỉnh nhẹ có contrastive loss (InfoNCE) khi có thêm dữ liệu cặp câu–ảnh.
