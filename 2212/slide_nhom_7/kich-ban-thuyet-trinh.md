# Kịch bản thuyết trình 10 phút, nhóm 7

Đề tài: Huấn luyện tác tử chơi Super Mario Bros từ điểm ảnh bằng PPO.
Slide: `main.pdf`, gồm 25 slide, không còn phụ lục riêng.

## Phân vai và thời lượng

| Slide | Người nói | Nội dung | Thời lượng | Mốc kết thúc |
| :---: | --- | --- | :---: | :---: |
| 1 | Hiền Trang | Trang bìa | 0:14 | 0:14 |
| 2 | Hiền Trang | Thiết lập bài toán | 0:18 | 0:33 |
| 3 | Hiền Trang | Đặc điểm bài toán và quyết định thiết kế | 0:28 | 1:00 |
| 4 | Hiền Trang | Lựa chọn thuật toán | 0:36 | 1:37 |
| 5 | Hiền Trang | Kiến trúc mạng và các đánh đổi | 0:31 | 2:08 |
| 6 | Hiền Trang | Khung actor-critic và phép cắt | 0:19 | 2:27 |
| 7 | Hiền Trang | Đoạn thu: kích thước và hệ quả | 0:31 | 2:58 |
| 8 | Khánh Linh | Xử lý lượt đứng yên: kết thúc hay cắt ngắn | 0:39 | 3:37 |
| 9 | Khánh Linh | Mục tiêu PPO và kiểm chứng việc dùng lại mẫu | 0:30 | 4:07 |
| 10 | Khánh Linh | Thuật toán và siêu tham số | 0:14 | 4:21 |
| 11 | Khánh Linh | Kiểm thử và lỗi cài đặt | 0:18 | 4:39 |
| 12 | Khánh Linh | Chi phí huấn luyện | 0:12 | 4:52 |
| 13 | Khánh Linh | Đường cong học trên màn 1-1 | 0:22 | 5:14 |
| 14 | Khánh Linh | Các lựa chọn theo kết quả thực nghiệm | 0:13 | 5:26 |
| 15 | Khánh Linh | Học chuyển giao trên màn 1-2 và 5-1 | 0:20 | 5:47 |
| 16 | Vân Anh | Vị trí kết thúc lượt trên 1-2 | 0:24 | 6:11 |
| 17 | Vân Anh | Chẩn đoán thất bại trên màn 1-2 | 0:32 | 6:44 |
| 18 | Vân Anh | Đường cong học trên màn 1-2: có cắt và không cắt | 0:14 | 6:58 |
| 19 | Vân Anh | Đối chứng: cắt ngắn lượt đứng yên | 0:25 | 7:23 |
| 20 | Vân Anh | Phạm vi và giới hạn của thiết kế | 0:19 | 7:42 |
| 21 | Vân Anh | Điểm kẹt trên 4-2 và hai cấu hình trên 7-1 | 0:20 | 8:03 |
| 22 | Vân Anh | Kết quả chính thức | 0:50 | 8:53 |
| 23 | Vân Anh | Phân công công việc | 0:08 | 9:01 |
| 24 | Vân Anh | Kết luận | 0:37 | 9:39 |

Tổng khoảng **9:39** ở nhịp 160 âm tiết mỗi phút, đã tính 1 giây chuyển mỗi slide, 4 giây mỗi lần đổi người và 42 giây chiếu hai video. Phần nói: Hiền Trang 2:58, Khánh Linh 2:49, Vân Anh 3:52.

Nếu bị chậm, bỏ lời ở slide 10, 12, 21 và 23 (chỉ lướt qua), hoặc chỉ mở video 1-2 ở slide 22. Các slide này đọc bảng là đủ hiểu.

Cách đọc số: `1-1` đọc là "một một", `γ` đọc là "gamma", `x = 2.674` đọc là "x bằng hai nghìn sáu trăm bảy mươi tư".

Bảng trên slide đã đủ để người nghe tự đọc. Người nói chỉ nêu ý chung và một hoặc hai dòng đáng chú ý, không đọc từng dòng.

## Lời nói từng slide

### Hiền Trang: bài toán và lựa chọn thiết kế

#### Slide 1. Trang bìa

> Em chào thầy cô và các bạn. Nhóm em trình bày cách thiết kế và huấn luyện một tác tử chơi Super Mario Bros trực tiếp từ điểm ảnh bằng PPO.

#### Slide 2. Thiết lập bài toán

> Đây là đặc tả bài toán. Em xin lưu ý hai điểm. Cắt ngắn là giới hạn do nhóm thêm vào khi huấn luyện, không thuộc trò chơi. Và tiêu chí chấm là tỷ lệ chạm cờ, khác với lợi tức mà thuật toán tối ưu.

#### Slide 3. Đặc điểm bài toán và quyết định thiết kế

> Bốn đặc điểm sau chi phối toàn bộ thiết kế. Trình giả lập là nút thắt, nên mỗi mẫu phải được dùng nhiều lần. Lượt kẹt lấn át dữ liệu: trên màn 1-2, chúng chỉ chiếm hai mươi lăm phần trăm số lượt nhưng tới sáu mươi chín phần trăm số bước. Và phần thưởng tiến phải khiến hành động lùi gần như biến mất, đúng ở chỗ cần lùi.

#### Slide 4. Lựa chọn thuật toán

> Tiêu chí đầu tiên là số lần dùng lại mẫu. DQN dùng lại nhiều nhất, nhưng tốn bộ nhớ, và chính sách rút ra từ giá trị lớn nhất, khác với cách chấm. A2C chỉ dùng mỗi mẫu một lần.
>
> Muốn dùng lại mẫu thì phải giới hạn mức thay đổi của chính sách. TRPO ràng buộc KL, nhưng không tương thích với thân mạng dùng chung. PPO dùng được bốn lần với tối ưu bậc một. Cái giá là KL không được chặn, nên nhóm phải đo.

#### Slide 5. Kiến trúc mạng và các đánh đổi

> Chín mươi lăm phần trăm tham số nằm ở lớp kết nối đầy đủ, thuộc thân mạng, nên tách actor và critic sẽ gần như gấp đôi chi phí. Đổi lại, gradient của critic tác động tới actor, và nhóm hạn chế bằng hệ số nhỏ.
>
> Với mạng hồi quy, trạng thái ẩn lưu lúc thu sẽ cũ dần qua bốn epoch. Chồng khung tránh được điều đó, nhưng chỉ nhớ khoảng một phần tư giây.

#### Slide 6. Khung actor-critic và phép cắt

> Hình bên trái là luồng học: critic cho giá trị để tính lợi thế, lợi thế là trọng số cập nhật actor. Bên phải, khi tỷ số đã vượt ngưỡng theo hướng có lợi, đồ thị nằm ngang và mẫu đó không còn tạo gradient.

#### Slide 7. Đoạn thu: kích thước và hệ quả

> Mỗi đoạn thu gồm mười sáu môi trường, mỗi môi trường hai trăm năm mươi sáu bước. Trọng số của GAE còn dưới mười phần trăm sau mười lăm bước, nên việc dừng ở biên gần như không ảnh hưởng.
>
> Vấn đề nằm ở lượt kẹt. Một lượt chiếm trọn một môi trường trong hơn sáu đoạn thu liên tiếp, và vì dữ liệu tính theo bước, nó chi phối gradient. Mời Khánh Linh trình bày cách xử lý.

### Khánh Linh: mục tiêu học và huấn luyện

#### Slide 8. Xử lý lượt đứng yên: kết thúc hay cắt ngắn

> Phạt đứng yên thì đổi hàm thưởng, mà lượt kẹt vẫn dài. Ghi là kết thúc thì critic bị lệch, tỷ lệ với giá trị tại điểm cắt, rồi lan ngược về các bước trước. Cắt ngắn và giữ bootstrap chỉ thay đổi phân bố dữ liệu, nên nhóm chọn cách này.
>
> Nói cho công bằng, tại chính điểm kẹt, giá trị lúc đó gần bằng không nên hai cách gần như nhau. Khác biệt xuất hiện khi lượt bị cắt ở nơi critic đánh giá cao.

#### Slide 9. Mục tiêu PPO và kiểm chứng việc dùng lại mẫu

> Phép cắt chỉ chặn những mẫu đã vượt ngưỡng. Các mẫu còn lại vẫn thay đổi tham số chung, nên chính sách mới không chắc ở gần chính sách cũ.
>
> Vì vậy nhóm kiểm tra bằng số đo. Trên màn 1-1, với cả ba cấu hình, approxKL cao nhất khoảng 0,012 nat và khoảng mười ba phần trăm mẫu bị cắt. Dùng lại mẫu bốn lần vẫn giữ được bước cập nhật nhỏ.

#### Slide 10. Thuật toán và siêu tham số

> Đây là toàn bộ thuật toán và siêu tham số, dùng chung cho ba màn nộp. Tốc độ học giảm tuyến tính theo lịch năm triệu bước, và nhóm không dừng sớm theo KL.

#### Slide 11. Kiểm thử và lỗi cài đặt

> Phần cài đặt đạt toàn bộ hai trăm sáu mươi mốt bài kiểm thử. Đáng chú ý nhất là lỗi đầu tiên: trình giả lập dùng lại vùng nhớ ảnh, nên nếu không sao chép, phép lấy cực đại sẽ so một khung với chính nó.

#### Slide 12. Chi phí huấn luyện

> Bảng chi phí cho thấy rõ nút thắt: chuyển sang GPU chỉ nhanh hơn một phẩy năm lần, vì trình giả lập vẫn chạy trên CPU.

#### Slide 13. Đường cong học trên màn 1-1

> Trên màn 1-1, gamma 0,9 vượt ngưỡng ở khoảng 0,69 triệu bước. Hai cấu hình gamma 0,99 học chậm hơn, dù bước cập nhật có độ lớn tương đương. Khác biệt vì vậy nhiều khả năng đến từ phương sai của lợi thế.

#### Slide 14. Các lựa chọn theo kết quả thực nghiệm

> Nhóm giữ gamma bằng 0,9 và hàm thưởng gốc. Mỗi cấu hình mới chạy một lần, nên đây là căn cứ để chọn, chưa phải kết luận chung.

#### Slide 15. Học chuyển giao trên màn 1-2 và 5-1

> Trên màn 1-2, học từ đầu dừng lại rất sớm, còn học chuyển giao đi xa gấp đôi. Màn 5-1 ở mốc một triệu bước mới chạm cờ một lượt, nhưng đạt năm mươi chín trên sáu mươi ở mốc năm triệu. Mời Vân Anh phân tích các thất bại.

### Vân Anh: phân tích, kết quả và kết luận

#### Slide 16. Vị trí kết thúc lượt trên 1-2

> Nhìn vào vị trí kết thúc, các lượt chết nằm rải rác, nhưng cả mười lăm lượt hết giờ đều dừng ở cùng một tọa độ. Khi mô phỏng cắt hai trăm bước trên chính các lượt này, tổng số bước giảm hơn một nửa mà không mất lượt chạm cờ nào.

#### Slide 17. Chẩn đoán thất bại trên màn 1-2

> Điểm đó nằm trên nóc ống thoát. Muốn thoát, Mario phải lùi trái, nhưng xác suất của hành động này chỉ còn 0,12 phần trăm. Một nguyên nhân có thể là lùi lại bị trừ thưởng ngay, còn lợi ích chỉ đến sau nhiều bước.
>
> Đáng chú ý là entropy vẫn cao, vì sáu hành động còn lại được chọn khá đều. Nếu chỉ nhìn entropy trung bình, ta sẽ không thấy vấn đề này.

#### Slide 18. Đường cong học trên màn 1-2: có cắt và không cắt

> Nhóm kiểm tra việc cắt ngắn bằng một đối chứng chỉ đổi một yếu tố, trên hai seed. Hai đường màu xanh, có cắt, đạt ngưỡng sớm hơn. Về sau, các đường tiến lại gần nhau.

#### Slide 19. Đối chứng: cắt ngắn lượt đứng yên

> Mỗi lượt của nhánh có cắt chỉ còn hai trăm năm mươi bảy bước, đúng với mục đích sửa phân bố dữ liệu. Ở mốc ba triệu bước, nhánh này cao hơn khoảng chín điểm phần trăm.
>
> Tuy vậy, đây mới là một xu hướng, vì mỗi nhánh chỉ có hai lần huấn luyện, và cuối cùng cả hai nhánh đều hết kẹt.

#### Slide 20. Phạm vi và giới hạn của thiết kế

> Áp dụng cùng thiết kế, ba màn vượt ngưỡng và hai màn thì không. Ở 7-1, búa bay ngẫu nhiên và kéo dài, nên bốn khung nhiều khả năng không đủ. Ở 4-2, Mario phải lùi lại để tìm đường, ngược với hướng được thưởng.

#### Slide 21. Điểm kẹt trên 4-2 và hai cấu hình trên 7-1

> Trên 4-2, cả sáu mươi lượt đều dừng trước cùng một ống cao. Trên 7-1, nhóm đã thử tăng hệ số entropy và thêm thưởng cờ, nhưng kết quả không tốt hơn. Hai cấu hình khác nhau ở nhiều yếu tố, nên nhóm chưa tách được nguyên nhân.

#### Slide 22. Kết quả chính thức

> Trong lần chấm chính thức, cả ba màn nộp đều vượt ngưỡng, khi tất cả mẹo huấn luyện đã tắt.

[Mở video 1-2, khoảng 19 giây, nói trong lúc chiếu]

> Đây là màn 1-2. Mario đi qua đoạn ống thoát mà trước đó bị kẹt.

[Mở video 5-1, khoảng 22 giây, nói trong lúc chiếu]

> Và đây là 5-1, màn nhóm tự chọn ngoài danh sách.

#### Slide 23. Phân công công việc

> Đây là phân công của nhóm. Mỗi phần đều được một thành viên khác chạy lại và đối chiếu.

#### Slide 24. Kết luận

> Nhóm rút ra ba điều. Khi trình giả lập là nút thắt, số lần dùng lại mẫu là tiêu chí chọn thuật toán. Khi học theo chính sách, lượt dài chi phối dữ liệu, nên cần sửa phân bố dữ liệu mà không đổi hàm thưởng. Và entropy trung bình không đủ để phát hiện một hành động đã mất thăm dò. Bước tiếp theo là chạy thêm seed, thử mạng hồi quy cho 7-1 và thưởng thăm dò cho 4-2. Em xin cảm ơn thầy cô và các bạn đã lắng nghe.

#### Slide 25. Tài liệu tham khảo

(Không nói. Giữ slide này trên màn hình khi chuyển sang phần hỏi đáp.)

## Câu hỏi có thể gặp

| Câu hỏi | Ý trả lời | Mở slide |
| --- | --- | :---: |
| Sao không dùng DQN, vì DQN dùng lại mẫu nhiều hơn? | Đề bài quy định PPO. Ngoài ra, chính sách của DQN rút từ max Q trong khi giao thức chấm lấy mẫu từ phân phối; bộ nhớ phát lại một triệu ảnh cần khoảng 7 GB. Nhóm chưa chạy DQN nên không khẳng định PPO cho kết quả cao hơn. | 4 |
| Số 8 lần của DQN lấy từ đâu? | Cấu hình gốc của Mnih và cộng sự (2015): mỗi 4 bước lấy một mini-batch 32 mẫu, nên trung bình mỗi mẫu được dùng 32/4 = 8 lần. | 4 |
| Số 69% đo ở đâu? | Trên 60 lượt đánh giá của mô hình 1 triệu bước: 25.117 bước kẹt trong 36.498 bước. Nhóm không đo trực tiếp trong lúc huấn luyện. | 3, 16 |
| Dùng chung thân mạng có làm critic lấn át actor không? | Có nguy cơ đó. Nhóm hạn chế bằng c_v = 0,25 và cắt chuẩn gradient ở 0,5. Nhóm chưa so với hai mạng riêng. | 5 |
| Công thức lệch ở slide 8 suy ra thế nào? | Ghi Z = 1 làm sai số TD tại bước T mất số hạng γV. GAE cộng các sai số TD với trọng số (γλ)^k, nên bước cách k bước bị lệch −γ(γλ)^k V. | 6, 8 |
| Vì sao phải lưu log xác suất cũ? | Đó là mẫu số của tỷ số ρ. Sau mini-batch đầu tiên mạng đã đổi nên không tính lại được. | 6, 7 |
| λ = 0,95 có ý nghĩa gì khi γ chỉ là 0,9? | Trọng số giảm theo γλ = 0,855 mỗi bước, tức giảm một nửa sau khoảng 4,4 bước. Lợi thế chủ yếu dựa vào vài bước kế tiếp. | 8 |
| Hết giờ là kết thúc hay cắt ngắn? | Là kết thúc (Z = 1), vì đồng hồ là luật của trò chơi. Chỉ giới hạn 200 bước do nhóm đặt mới là cắt ngắn. | 2, 8 |
| Phép cắt có bảo đảm KL nhỏ không? | Không. Nó chỉ bỏ động lực đẩy ρ ra ngoài khoảng cắt. Vì vậy nhóm theo dõi approxKL, nằm trong 0,004 đến 0,012 nat trên 1-1. | 9 |
| GPU chỉ chênh 50 so với 46, sao vẫn chọn γ = 0,9? | Đây là lựa chọn thực nghiệm: cấu hình này dẫn trước ở mốc 1 triệu bước trên cả hai phần cứng. C2 đạt 30/60 trên CPU và 46/60 trên GPU, nên một lần chạy đơn lẻ dao động lớn. | 14 |
| p = 0,04 có đủ để kết luận không? | Chưa. Kiểm định Fisher coi 120 lượt là độc lập, trong khi chỉ có hai seed huấn luyện. Gộp hai mốc thì p = 0,15. | 19 |
| Lỗi kẹt tự hết ở cả hai nhánh, vậy cắt lượt để làm gì? | Để đoạn thu bớt mẫu lặp. Lượt còn 257 bước so với 632 và 468, và đạt 0,80 lần đầu sớm hơn ở cả hai seed. | 19 |
| Sao chọn ngưỡng 200 bước? | Khoảng 13,3 giây trong game. Báo cáo chưa so các ngưỡng khác. Không nên dùng nếu màn có đoạn chờ dài hơn mức này. | 8 |
| Bằng chứng nào cho thấy 7-1 mất tính Markov? | Chưa có bằng chứng trực tiếp, đây là cách giải thích. Muốn kiểm chứng cần so với mạng có bộ nhớ. | 20, 21 |
| Mô hình 1-1 chơi thẳng màn khác được không? | Không: 0/20 trên 3-2, 5-1, 6-2, 7-1 và 8-1. Tập này khác năm màn đích ở slide 20. | 15 |
| Vì sao GPU chỉ nhanh hơn khoảng 1,5 lần? | Trình giả lập vẫn chạy trên CPU và chiếm phần lớn thời gian. | 12 |
| Các đường cong học ở đâu? | approxKL và tỷ lệ cắt ở slide 9; tỷ lệ chạm cờ, lợi tức và entropy của 1-1 ở slide 13; màn 5-1 ở slide 15; màn 1-2 ở slide 18; vị trí x của 1-1 có trong báo cáo. | 9, 13, 15, 18 |
| Kiểm thử và phân công thế nào? | 261/261 bài kiểm thử đạt; phân công theo bảng. | 11, 23 |
