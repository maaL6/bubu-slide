Hướng dẫn biên dịch trên Overleaf:
1. Đăng nhập Overleaf -> New Project -> Upload Project -> chọn tệp zip của thư mục này.
2. Mở Menu (góc trên bên trái) -> mục Compiler chọn XeLaTeX (hoặc LuaLaTeX) -> Main document là main.tex.
3. Bấm Recompile (biên dịch 2 lần nếu cần cập nhật đánh số tham chiếu Hình/Bảng).

Ghi chú:
- Báo cáo dài 8 trang kể cả tài liệu tham khảo.
- Mỗi tệp PDF trong hinh/ là một biểu đồ hoặc sơ đồ riêng, vẽ bằng TikZ/pgfplots. Mã nguồn nằm trong hinh/src,
  số liệu đường cong trong hinh/src/data. Muốn vẽ lại: chạy hinh/src/build.sh (cần pdflatex, gói tgtermes,
  fontawesome5, pgfplots). Overleaf không cần chạy bước này vì các tệp PDF đã có sẵn.
- anh_loi_*.png là khung hình NES thực tế tại ba vị trí thất bại.
