# Web Demo - LegalNER-Zero

Trình xem kết quả tương tác chạy hoàn toàn ngoại tuyến cho đề tài **Chưng cất song ngữ thuần zero-shot cho nhận diện thực thể pháp lý tiếng Việt (LegalNER-Zero)** của Nhóm 1, Trường Đại học Công nghệ - Đại học Quốc gia Hà Nội.

## Cách mở nhanh

1. Giải nén gói `Web-Demo-LegalNER-Zero.zip`.
2. Mở trực tiếp tệp `index.html` bằng trình duyệt (Chrome, Edge, Firefox hoặc Safari). Tệp không cần kết nối mạng hay máy chủ phụ trợ.

Nếu muốn chạy qua máy chủ cục bộ:

```bash
python -m http.server 8000
```

Sau đó truy cập `http://localhost:8000`.

## Nội dung 4 thẻ tương tác

1. **Nhận diện thực thể:** bảng điểm Exact micro-F1, khoảng tin cậy 95% (bootstrap 2.000 lần), Span-IoU F1 trên 4 tập đánh giá, bảng độ trễ/VRAM trên GPU Tesla T4 và biểu đồ biên Pareto có chú giải khi di chuột.
2. **Phân tích ngoài miền:** chuỗi chuyển giao trên PAP_NER và IntLawNER, bảng thực thể dài hơn 12 token, phân tích post-hoc case augmentation và 10 ví dụ tiêu biểu trong 20 ca lệch biên PAP_NER.
3. **Dịch máy & ví dụ:** bảng điểm trên HY-MT2-1.8B đóng băng (120 đoạn kiểm thử, 9 tài liệu pháp lý và 200 câu PAP_NER), bảng rà soát độ an toàn giữa Greedy và MBR, cùng trình chọn xem nguyên văn 6 ví dụ đối chiếu bản dịch.
4. **Kiểm tra thủ công & hash SHA-256:** kết quả kiểm định 60 cặp thuật ngữ, tham chiếu sạch và danh sách 21 mã hash SHA-256 của toàn bộ tệp kết quả đã khóa.
