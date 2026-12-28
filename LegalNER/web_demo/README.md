# Web demo LegalNER-Zero

Dịch văn bản pháp luật Việt - Anh hai chiều ngay trên máy, đánh dấu tên cơ quan và văn bản pháp luật ở cả bản gốc lẫn bản dịch.

## Chạy

Cần Python 3.11 trở lên (hoặc `uv`) và khoảng 7 GB ổ đĩa. Lần đầu máy sẽ tải thư viện và hai mô hình (khoảng 5,3 GB); các lần sau chạy không cần mạng.

- Mac, Linux: `sh run.sh`
- Windows: bấm đúp `run.bat`

Trình duyệt tự mở `http://127.0.0.1:8000`. Đổi cổng: `sh run.sh --port 8080`. Có GPU NVIDIA hoặc chip Apple thì mỗi câu mất khoảng 1 đến 2 giây; chỉ có CPU sẽ chậm hơn nhiều.

## Dùng

1. Nhập văn bản, chọn văn bản mẫu, hoặc mở tệp `.docx`, `.pdf`, `.txt` (kéo thả cũng được). PDF ảnh quét không đọc được.
2. Bấm Dịch. Chiều dịch được đoán theo văn bản, đổi bằng nút mũi tên.
3. Đưa chuột vào một tên để thấy tên tương ứng ở cột kia. Dòng "Đã dịch lại cho đúng tên" mở ra bản dịch đầu.

Văn bản không rời khỏi máy.

## Cách hoạt động

1. GLiNER tìm tên trong câu gốc, rồi tra từ điển `glossary.tsv`.
2. HY-MT2-1.8B dịch câu bằng Greedy.
3. Nếu bản dịch thiếu tên chuẩn, câu được dịch lại kèm gợi ý. Bản mới chỉ được dùng khi sửa được tên và giữ nguyên số hiệu, con số cùng độ dài hợp lý.

## Phần còn tạm

| Phần | Đang dùng | Cách thay |
|---|---|---|
| Nhận diện tên | `urchade/gliner_multi-v2.1`, mô hình gốc chưa fine-tune | Chép checkpoint LegalGLiNER vào `models/legalgliner/` (có `gliner_config.json`), sửa `LABELS` trong `engine.py` cho khớp mô tả nhãn lúc huấn luyện |
| Từ điển | 48 cặp tên cơ quan soạn tạm | Thay `glossary.tsv` bằng từ điển 365 cặp |
| Hậu kiểm | Viết lại theo mô tả trong báo cáo | Thay hàm `accept` trong `engine.py` bằng 11 điều kiện gốc |

Vì vậy kết quả ở đây chưa phải kết quả của hệ thống trong báo cáo. Chiều Anh - Việt là phần thêm cho demo, chưa được đánh giá trong báo cáo.

Phông chữ Literata và Be Vietnam Pro dùng giấy phép SIL OFL 1.1.
