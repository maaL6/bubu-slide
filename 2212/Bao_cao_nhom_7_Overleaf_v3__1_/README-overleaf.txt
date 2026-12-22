Hướng dẫn biên dịch trên Overleaf (7 trang kể cả Tài liệu tham khảo, giới hạn 8 trang):
1. Overleaf -> New Project -> Upload Project -> chọn tệp Bao_cao_nhom_7_Overleaf_v4.zip.
2. Menu -> Compiler: chọn XeLaTeX -> Main document: main.tex.
3. Bấm Recompile (chạy 2 lần để cập nhật đủ số tham chiếu Hình/Bảng).

Thay đổi so với bản v3:
- Thêm Mục 1 Thiết lập bài toán: trạng thái, hành động, phần thưởng, kết thúc/cắt ngắn, chính sách, hàm giá trị, dạng của mẫu và đoạn thu (Hình 1).
- Thêm Mục 2 Phương pháp và lý do thiết kế: đối chiếu PPO với DQN, REINFORCE, A2C, TRPO; lý do chọn kiến trúc; lý do cắt ngắn nhưng giữ bootstrap.
- Gộp chọn hệ số chiết khấu, hàm thưởng và khởi tạo vào một bảng (Bảng 7); bỏ hình quy trình 5 giai đoạn và bảng đánh đổi.
- Mục 5.1: khoảng approxKL sửa thành 0,004-0,012 nat và tỷ lệ cắt 0,04-0,13 theo đúng tệp dữ liệu c11_kl_*.dat, c11_clip_*.dat (từ 50.000 bước).
- Font gọi theo tên tệp TeX Gyre Termes có sẵn trong TeX Live, nên số trang giống nhau trên mọi máy.
