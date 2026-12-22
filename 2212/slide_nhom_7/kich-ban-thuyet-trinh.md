# Kịch bản thuyết trình 10 phút, nhóm 7

Đề tài: Huấn luyện tác tử chơi Super Mario Bros từ điểm ảnh bằng PPO.
Slide: `main.pdf`, gồm 14 slide chính và 12 slide phụ lục (A1 đến A12) cho phần hỏi đáp.

## Phân vai và thời lượng

| Slide | Người nói | Nội dung | Thời lượng | Mốc kết thúc |
| :---: | --- | --- | :---: | :---: |
| 1 | Hiền Trang | Trang bìa | 0:14 | 0:14 |
| 2 | Hiền Trang | Thiết lập bài toán | 0:24 | 0:38 |
| 3 | Hiền Trang | Đặc điểm bài toán và quyết định thiết kế | 0:40 | 1:18 |
| 4 | Hiền Trang | Lựa chọn thuật toán | 0:40 | 1:58 |
| 5 | Hiền Trang | Kiến trúc mạng và các đánh đổi | 0:41 | 2:39 |
| 6 | Khánh Linh | Đoạn thu: kích thước và hệ quả | 0:35 | 3:14 |
| 7 | Khánh Linh | Xử lý lượt đứng yên: kết thúc hay cắt ngắn | 0:43 | 3:57 |
| 8 | Khánh Linh | Mục tiêu PPO và kiểm chứng việc dùng lại mẫu | 0:34 | 4:31 |
| 9 | Khánh Linh | Các lựa chọn theo kết quả thực nghiệm | 0:23 | 4:54 |
| 10 | Vân Anh | Chẩn đoán thất bại trên màn 1-2 | 0:44 | 5:38 |
| 11 | Vân Anh | Đối chứng: cắt ngắn lượt đứng yên | 0:50 | 6:28 |
| 12 | Vân Anh | Phạm vi và giới hạn của thiết kế | 0:33 | 7:02 |
| 13 | Vân Anh | Kết quả chính thức | 0:54 | 7:56 |
| 14 | Vân Anh | Kết luận | 0:37 | 8:33 |

Tổng khoảng **8:33** ở nhịp 160 âm tiết mỗi phút, đã tính 1 giây chuyển mỗi slide, 4 giây mỗi lần đổi người và 42 giây chiếu hai video. Phần nói: Hiền Trang 2:39, Khánh Linh 2:15, Vân Anh 3:39.

Nếu hết slide 12 mà đồng hồ đã quá 8:45, chỉ mở video 1-2 ở slide 13 để lấy lại khoảng 22 giây.

Cách đọc số: `1-1` đọc là "một một", `γ` đọc là "gamma", `x = 2.674` đọc là "x bằng hai nghìn sáu trăm bảy mươi tư".

Bảng trên slide đã đủ để người nghe tự đọc. Người nói chỉ nêu ý chung và một hoặc hai dòng đáng chú ý, không đọc từng dòng.

## Lời nói từng slide

### Hiền Trang: bài toán và lựa chọn thiết kế

#### Slide 1. Trang bìa

> Em chào thầy cô và các bạn. Nhóm em trình bày cách thiết kế và huấn luyện một tác tử chơi Super Mario Bros trực tiếp từ điểm ảnh bằng PPO.

#### Slide 2. Thiết lập bài toán

> Đây là đặc tả bài toán của nhóm. Em xin lưu ý ba điểm. Trong bảy tổ hợp nút, chỉ có một tổ hợp đi lùi. Cắt ngắn là giới hạn do nhóm thêm vào khi huấn luyện, không thuộc trò chơi. Và tiêu chí chấm là tỷ lệ chạm cờ, khác với lợi tức mà thuật toán tối ưu.

#### Slide 3. Đặc điểm bài toán và quyết định thiết kế

> Bốn đặc điểm sau chi phối toàn bộ thiết kế. Thứ nhất, trình giả lập là nút thắt: chuyển sang GPU chỉ nhanh hơn một phẩy năm lần, nên mỗi mẫu phải được dùng nhiều lần.
>
> Thứ hai, lượt kẹt lấn át dữ liệu. Ở mốc một triệu bước trên màn 1-2, các lượt kẹt chỉ chiếm hai mươi lăm phần trăm số lượt, nhưng tới sáu mươi chín phần trăm số bước. Thứ ba, phần thưởng tiến phải khiến hành động lùi gần như biến mất, đúng ở chỗ cần lùi. Các phần sau lần lượt giải quyết những điểm này.

#### Slide 4. Lựa chọn thuật toán

> Tiêu chí đầu tiên là số lần dùng lại mẫu. DQN dùng lại nhiều nhất, nhưng cần khoảng bảy gigabyte bộ nhớ, và chính sách rút ra từ giá trị lớn nhất, khác với cách chấm. A2C chỉ dùng mỗi mẫu một lần.
>
> Muốn dùng lại mẫu theo chính sách thì phải giới hạn mức thay đổi của chính sách. TRPO làm việc này bằng ràng buộc KL, nhưng không tương thích với thân mạng dùng chung. PPO dùng được bốn lần với tối ưu bậc một. Cái giá là KL không được chặn, nên nhóm phải đo.

#### Slide 5. Kiến trúc mạng và các đánh đổi

> Trong mạng này, chín mươi lăm phần trăm tham số nằm ở lớp kết nối đầy đủ, còn phần lớn phép tính nằm ở các lớp tích chập. Cả hai đều thuộc thân mạng, nên tách actor và critic sẽ gần như gấp đôi chi phí. Đổi lại, gradient của critic tác động tới actor, và nhóm hạn chế bằng hệ số nhỏ.
>
> Với mạng hồi quy, trạng thái ẩn lưu lúc thu sẽ cũ dần qua bốn epoch. Chồng khung tránh được điều đó, nhưng chỉ nhớ khoảng một phần tư giây. Mời Khánh Linh trình bày phần dữ liệu.

### Khánh Linh: dữ liệu và mục tiêu học

#### Slide 6. Đoạn thu: kích thước và hệ quả

> Mỗi đoạn thu gồm mười sáu môi trường, mỗi môi trường hai trăm năm mươi sáu bước. Trọng số của GAE còn dưới mười phần trăm sau mười lăm bước, nên việc dừng ở biên đoạn thu gần như không ảnh hưởng.
>
> Vấn đề nằm ở lượt kẹt. Một lượt kẹt chiếm trọn một môi trường trong hơn sáu đoạn thu liên tiếp. Vì dữ liệu tính theo bước, lượt càng dài thì càng chi phối gradient.

#### Slide 7. Xử lý lượt đứng yên: kết thúc hay cắt ngắn

> Có ba cách xử lý. Phạt đứng yên thì đổi hàm thưởng, mà lượt kẹt vẫn dài. Dừng lượt và ghi là kết thúc thì critic bị lệch: sai số đúng bằng giá trị tại điểm cắt, rồi lan ngược về các bước trước theo gamma lambda. Nó còn phụ thuộc vào một bộ đếm mà tác tử không nhìn thấy.
>
> Cắt ngắn và giữ bootstrap chỉ thay đổi phân bố dữ liệu. Nói cho công bằng, tại chính điểm kẹt, giá trị lúc đó gần bằng không nên hai cách gần như nhau. Khác biệt xuất hiện khi lượt bị cắt ở nơi critic đánh giá cao.

#### Slide 8. Mục tiêu PPO và kiểm chứng việc dùng lại mẫu

> Phép cắt chỉ làm mất gradient của những mẫu đã vượt ngưỡng theo hướng có lợi. Các mẫu còn lại vẫn thay đổi tham số chung, nên phép cắt không bảo đảm chính sách ở gần chính sách cũ.
>
> Vì vậy nhóm kiểm tra bằng số đo. Trên màn 1-1, với cả ba cấu hình, approxKL cao nhất khoảng 0,012 nat và khoảng mười ba phần trăm mẫu bị cắt. Như vậy, dùng lại mẫu bốn lần vẫn giữ được bước cập nhật nhỏ.

#### Slide 9. Các lựa chọn theo kết quả thực nghiệm

> Một số lựa chọn khác được quyết định bằng thực nghiệm. Nhóm giữ gamma bằng 0,9, giữ hàm thưởng gốc, và học chuyển giao từ màn đã vượt. Mỗi cấu hình mới chạy một lần, nên đây là căn cứ để chọn, chưa phải kết luận chung. Mời Vân Anh trình bày phần phân tích.

### Vân Anh: phân tích, kết quả và kết luận

#### Slide 10. Chẩn đoán thất bại trên màn 1-2

> Sau một triệu bước trên màn 1-2, mười lăm trên sáu mươi lượt kẹt tại cùng một điểm trên nóc ống. Muốn thoát, Mario phải lùi trái, nhưng xác suất của hành động này chỉ còn 0,12 phần trăm. Một nguyên nhân có thể là lùi lại bị trừ thưởng ngay, còn lợi ích chỉ đến sau nhiều bước.
>
> Đáng chú ý là entropy vẫn cao, vì sáu hành động còn lại được chọn khá đều. Nếu chỉ nhìn entropy trung bình, ta sẽ không thấy một hành động đã ngừng được thăm dò.

#### Slide 11. Đối chứng: cắt ngắn lượt đứng yên

> Nhóm kiểm tra việc cắt ngắn bằng một đối chứng chỉ đổi một yếu tố, trên hai seed. Nhánh có cắt đạt ngưỡng sớm hơn ở cả hai seed, và mỗi lượt chỉ còn hai trăm năm mươi bảy bước, đúng với mục đích sửa phân bố dữ liệu. Ở mốc ba triệu bước, nhánh này cũng cao hơn khoảng chín điểm phần trăm.
>
> Tuy vậy, đây mới là một xu hướng. Kiểm định thống kê coi một trăm hai mươi lượt là độc lập, trong khi mỗi nhánh thực chất chỉ có hai lần huấn luyện. Ở mốc hai triệu bước hai nhánh bằng nhau, và cuối cùng cả hai nhánh đều hết kẹt. Vì vậy nhóm chỉ kết luận rằng cắt ngắn giúp học nhanh hơn ở giai đoạn đầu.

#### Slide 12. Phạm vi và giới hạn của thiết kế

> Áp dụng cùng thiết kế cho các màn khác, ba màn vượt ngưỡng và hai màn thì không. Hai màn này ứng với hai giả định của thiết kế.
>
> Ở 7-1, búa bay ngẫu nhiên và kéo dài, nên bốn khung nhiều khả năng không đủ. Ở 4-2, Mario phải lùi lại để tìm đường, ngược với hướng được thưởng, nên tác tử không tìm ra lối đi. Đây là cách giải thích của nhóm, chưa có thí nghiệm kiểm chứng riêng.

#### Slide 13. Kết quả chính thức

> Trong lần chấm chính thức với seed 2026, cả ba màn nộp đều vượt ngưỡng, khi tất cả mẹo huấn luyện đã tắt.

[Mở video 1-2, khoảng 19 giây, nói trong lúc chiếu]

> Đây là màn 1-2. Mario đi qua đoạn ống thoát mà trước đó bị kẹt.

[Mở video 5-1, khoảng 22 giây, nói trong lúc chiếu]

> Và đây là 5-1, màn nhóm tự chọn ngoài danh sách.

#### Slide 14. Kết luận

> Nhóm rút ra ba điều. Khi trình giả lập là nút thắt, số lần dùng lại mẫu là tiêu chí chọn thuật toán. Khi học theo chính sách, lượt dài chi phối dữ liệu, nên cần sửa phân bố dữ liệu mà không đổi hàm thưởng. Và entropy trung bình không đủ để phát hiện một hành động đã mất thăm dò. Bước tiếp theo là chạy thêm seed, thử mạng hồi quy cho 7-1 và thưởng thăm dò cho 4-2. Em xin cảm ơn thầy cô và các bạn đã lắng nghe.

## Câu hỏi có thể gặp

| Câu hỏi | Ý trả lời | Mở slide |
| --- | --- | :---: |
| Sao không dùng DQN, vì DQN dùng lại mẫu nhiều hơn? | Đề bài quy định PPO. Ngoài ra, chính sách của DQN rút từ max Q trong khi giao thức chấm lấy mẫu từ phân phối; bộ nhớ phát lại một triệu ảnh cần khoảng 7 GB. Nhóm chưa chạy DQN nên không khẳng định PPO cho kết quả cao hơn. | 4 |
| Số 8 lần của DQN lấy từ đâu? | Cấu hình gốc của Mnih và cộng sự (2015): mỗi 4 bước lấy một mini-batch 32 mẫu, nên trung bình mỗi mẫu được dùng 32/4 = 8 lần. | 4 |
| Số 69% đo ở đâu? | Trên 60 lượt đánh giá của mô hình 1 triệu bước: 25.117 bước kẹt trong 36.498 bước. Nhóm không đo trực tiếp trong lúc huấn luyện. | 3, A7 |
| Dùng chung thân mạng có làm critic lấn át actor không? | Có nguy cơ đó. Nhóm hạn chế bằng c_v = 0,25 và cắt chuẩn gradient ở 0,5. Nhóm chưa so với hai mạng riêng. | 5 |
| Công thức lệch ở slide 7 suy ra thế nào? | Ghi Z = 1 làm sai số TD tại bước T mất số hạng γV. GAE cộng các sai số TD với trọng số (γλ)^k, nên bước cách k bước bị lệch −γ(γλ)^k V. | 7, A3 |
| Vì sao phải lưu log xác suất cũ? | Đó là mẫu số của tỷ số ρ. Sau mini-batch đầu tiên mạng đã đổi nên không tính lại được. | 6, A3 |
| λ = 0,95 có ý nghĩa gì khi γ chỉ là 0,9? | Trọng số giảm theo γλ = 0,855 mỗi bước, tức giảm một nửa sau khoảng 4,4 bước. Lợi thế chủ yếu dựa vào vài bước kế tiếp. | 7 |
| Hết giờ là kết thúc hay cắt ngắn? | Là kết thúc (Z = 1), vì đồng hồ là luật của trò chơi. Chỉ giới hạn 200 bước do nhóm đặt mới là cắt ngắn. | 2, 7 |
| Phép cắt có bảo đảm KL nhỏ không? | Không. Nó chỉ bỏ động lực đẩy ρ ra ngoài khoảng cắt. Vì vậy nhóm theo dõi approxKL, nằm trong 0,004 đến 0,012 nat trên 1-1. | 8 |
| GPU chỉ chênh 50 so với 46, sao vẫn chọn γ = 0,9? | Đây là lựa chọn thực nghiệm: cấu hình này dẫn trước ở mốc 1 triệu bước trên cả hai phần cứng. C2 đạt 30/60 trên CPU và 46/60 trên GPU, nên một lần chạy đơn lẻ dao động lớn. | 9 |
| p = 0,04 có đủ để kết luận không? | Chưa. Kiểm định Fisher coi 120 lượt là độc lập, trong khi chỉ có hai seed huấn luyện. Gộp hai mốc thì p = 0,15. | 11 |
| Lỗi kẹt tự hết ở cả hai nhánh, vậy cắt lượt để làm gì? | Để đoạn thu bớt mẫu lặp. Lượt còn 257 bước so với 632 và 468, và đạt 0,80 lần đầu sớm hơn ở cả hai seed. | 11 |
| Sao chọn ngưỡng 200 bước? | Khoảng 13,3 giây trong game. Báo cáo chưa so các ngưỡng khác. Không nên dùng nếu màn có đoạn chờ dài hơn mức này. | 7 |
| Bằng chứng nào cho thấy 7-1 mất tính Markov? | Chưa có bằng chứng trực tiếp, đây là cách giải thích. Muốn kiểm chứng cần so với mạng có bộ nhớ. | 12, A8 |
| Mô hình 1-1 chơi thẳng màn khác được không? | Không: 0/20 trên 3-2, 5-1, 6-2, 7-1 và 8-1. Tập này khác năm màn đích ở slide 12. | A6 |
| Vì sao GPU chỉ nhanh hơn khoảng 1,5 lần? | Trình giả lập vẫn chạy trên CPU và chiếm phần lớn thời gian. | A9 |
| Các đường cong học ở đâu? | approxKL và tỷ lệ cắt ở slide 8; tỷ lệ chạm cờ và lợi tức ở A2; entropy ở A4; màn 1-2 và 5-1 ở A5; vị trí x có trong báo cáo. | 8, A2 đến A5 |
| Kiểm thử và phân công thế nào? | 261/261 bài kiểm thử đạt; phân công theo bảng. | A10, A11 |
