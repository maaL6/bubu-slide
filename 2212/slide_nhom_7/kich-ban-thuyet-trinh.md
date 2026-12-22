# Kịch bản thuyết trình 10 phút, nhóm 7

Đề tài: Huấn luyện tác tử chơi Super Mario Bros từ điểm ảnh bằng PPO.
Slide: `main.pdf`, gồm 14 slide chính và 10 slide phụ lục (A1 đến A10) cho phần hỏi đáp.

## Phân vai và thời lượng

| Slide | Người nói | Nội dung | Thời lượng | Mốc kết thúc |
| :---: | --- | --- | :---: | :---: |
| 1 | Hiền Trang | Trang bìa | 0:19 | 0:19 |
| 2 | Hiền Trang | Bài toán và hệ thống | 0:58 | 1:17 |
| 3 | Hiền Trang | Màn 1-1: chọn hệ số chiết khấu | 0:46 | 2:03 |
| 4 | Hiền Trang | Màn 1-2: transfer learning từ 1-1 | 0:37 | 2:40 |
| 5 | Khánh Linh | Màn 1-2: 15 lượt hết giờ ở cùng một điểm | 0:32 | 3:13 |
| 6 | Khánh Linh | Màn 1-2: hành động cần thiết gần như biến mất | 0:45 | 3:58 |
| 7 | Khánh Linh | Cắt ngắn lượt đứng yên, giữ lại bootstrap | 0:55 | 4:53 |
| 8 | Khánh Linh | Ablation: nhánh có cắt đạt 0,80 sớm hơn | 0:30 | 5:23 |
| 9 | Khánh Linh | Ablation: khác biệt chỉ rõ ở mốc 3 triệu bước | 0:43 | 6:06 |
| 10 | Vân Anh | Cùng công thức trên năm màn đích | 0:41 | 6:47 |
| 11 | Vân Anh | Hai giới hạn của công thức | 0:49 | 7:36 |
| 12 | Vân Anh | Kết quả chính thức | 0:28 | 8:04 |
| 13 | Vân Anh | Demo trên seed 2026 | 0:43 | 8:47 |
| 14 | Vân Anh | Kết luận | 0:40 | 9:28 |

Tổng khoảng **9:28** ở nhịp 160 âm tiết mỗi phút, đã tính 1 giây chuyển mỗi slide, 4 giây mỗi lần đổi người và 42 giây chiếu hai video. Phần nói: Hiền Trang 2:32, Khánh Linh 3:17, Vân Anh 3:16.

Nếu hết slide 11 mà đồng hồ đã quá 8:00, chỉ mở video 1-2 ở slide 13 để lấy lại khoảng 22 giây.

Cách đọc số: `1-1` đọc là "một một", `γ` đọc là "gamma", `x = 2.674` đọc là "x bằng hai nghìn sáu trăm bảy mươi tư".

## Lời nói từng slide

### Phần 1. Hiền Trang

#### Slide 1. Trang bìa

> Kính chào thầy cô và các bạn. Nhóm 7 xin trình bày đề tài huấn luyện tác tử chơi Super Mario Bros từ điểm ảnh bằng PPO. Em là Hiền Trang, trình bày phần đầu. Tiếp theo là Khánh Linh và Vân Anh.

#### Slide 2. Bài toán và hệ thống

*Chỉ theo vòng trên hình: ảnh, bốn khung xám, CNN, hai đầu ra, rồi vòng cập nhật màu cam.*

> Tác tử chỉ nhìn thấy ảnh màn hình, không đọc RAM hay tọa độ. Một ảnh tĩnh không cho biết vận tốc, nên nhóm chồng bốn khung xám liên tiếp để xấp xỉ tính Markov. Bốn khung đi qua mạng CNN dùng chung, rồi tách thành Actor chọn một trong bảy tổ hợp nút, và Critic ước lượng giá trị trạng thái. Phần thưởng ưu tiên đi sang phải và phạt chết gấp đôi. GAE và PPO-Clip do nhóm tự cài đặt.
>
> Một màn được tính là vượt qua khi chạm cờ ít nhất 16 trên 20 lượt, với seed 2026 và tắt mọi mẹo huấn luyện. Câu hỏi của nhóm là: khi đã qua được màn 1-1, cần gì để tác tử qua các màn khác, và nó dừng lại ở đâu?

#### Slide 3. Màn 1-1: chọn hệ số chiết khấu

*Chỉ vào chấm đỏ 0,69M, sau đó sang cột số bên phải.*

> Ở màn 1-1, nhóm so ba cấu hình trong 1 triệu bước. Đường xanh là gamma 0,9: vượt ngưỡng ở khoảng 0,69 triệu bước và đạt 55 trên 60 lượt. Hai cấu hình gamma 0,99 chỉ đạt 30 và 33 lượt.
>
> Theo nhóm, gamma 0,99 nhìn xa 100 bước thay vì 10 bước, nên phương sai của ước lượng lợi thế lớn hơn và học chậm hơn. Trên GPU, khoảng cách này chỉ còn 50 so với 46, nên nhóm xem đây là lựa chọn thực nghiệm cho cấu hình nền.

#### Slide 4. Màn 1-2: transfer learning từ 1-1

> Sang màn hầm ngầm 1-2, nhóm so hai cách khởi tạo. Học từ đầu chững lại rất sớm: 50 trên 60 lượt dừng quanh x bằng 978 và không lượt nào chạm cờ. Khi nạp trọng số từ 1-1, Mario đi xa gần gấp đôi và bắt đầu chạm cờ, nhưng mới được 7 trên 60 lượt.
>
> Vậy 53 lượt thua còn lại dừng ở đâu? Mời Khánh Linh phân tích tiếp.

### Phần 2. Khánh Linh

#### Slide 5. Màn 1-2: 15 lượt hết giờ ở cùng một điểm

*Chỉ vào cột đỏ, rồi sang mũi tên trên khung hình NES.*

> Cảm ơn Trang. Biểu đồ này cho thấy vị trí kết thúc của 60 lượt. Các lượt chết, màu xám, nằm rải rác. Riêng 15 lượt hết giờ đều dừng đúng một điểm, x bằng 2.674. Đó là nóc của ống thoát cuối màn. Muốn thoát, Mario phải lùi sang trái, xuống đất, rồi mới vào được miệng ống. Nhưng Mario cứ đứng đó khoảng hai nghìn bước cho tới hết giờ.

#### Slide 6. Màn 1-2: hành động cần thiết gần như biến mất

> Vì sao chính sách không lùi? Nhóm đo phân bố hành động trên hơn 25 nghìn bước kẹt. Các nút đi phải chiếm gần 75%, còn lùi trái chỉ 0,12%, tức khoảng hai lần bấm trong cả lượt kẹt.
>
> Điều đáng chú ý là entropy ở đây vẫn cao, 1,67 nat, gần mức tối đa của sáu nút còn lại. Nếu chỉ nhìn entropy, ta sẽ tưởng chính sách vẫn thăm dò tốt, trong khi đúng hành động cần thiết lại gần như biến mất. Nguyên nhân có thể là phần thưởng đã phạt mọi bước lùi trước đó.

#### Slide 7. Cắt ngắn lượt đứng yên, giữ lại bootstrap

*Nói ý "vì sao cần cắt" ở cột phải trước, sau đó mới quay sang sơ đồ hai cờ bên trái.*

> Lượt kẹt còn làm hỏng dữ liệu học. PPO học từ đoạn thu 256 bước, nên một lượt kẹt lấp đầy hơn sáu đoạn liên tiếp bằng mẫu lặp. Vì vậy, khi huấn luyện, nhóm cắt lượt nếu Mario không tiến thêm trong 200 bước. Mô phỏng cho thấy cách này bỏ được hơn 57% số bước mà vẫn giữ đủ các lượt chạm cờ.
>
> Khi cắt, phải phân biệt hai cờ. Nếu Mario chết hoặc chạm cờ, Z bằng 1 và giá trị kế tiếp bằng 0. Nếu chỉ bị cắt vì đứng yên, U bằng 1 nhưng Mario vẫn còn sống, nên phải giữ bootstrap từ trạng thái cuối. Gán nhầm hai cờ này sẽ dạy Critic rằng đứng yên cũng tệ như chết.

#### Slide 8. Ablation: nhánh có cắt đạt 0,80 sớm hơn

> Để kiểm chứng, nhóm chạy ablation từ cùng một checkpoint, cùng GPU và siêu tham số, chỉ bật hoặc tắt việc cắt lượt, trên hai seed. Nhánh có cắt, màu xanh, đạt ngưỡng 0,80 sớm hơn ở cả hai seed, nhờ số bước mỗi lượt giảm còn 257. Tuy nhiên, nếu tính mốc giữ vững trên ngưỡng thì hai seed chưa thống nhất.

#### Slide 9. Ablation: khác biệt chỉ rõ ở mốc 3 triệu bước

*Dừng một nhịp trước câu "cần nói rõ": đây là chỗ dễ bị hỏi lại.*

> Về tỷ lệ chạm cờ, hai nhánh hòa nhau ở mốc 2 triệu bước. Đến 3 triệu, nhánh có cắt đạt 93,3%, so với 84,2%. Với hai seed, nhóm chỉ kết luận đây là một xu hướng nhất quán.
>
> Cũng cần nói rõ: ở mốc 3 triệu, lỗi kẹt trên nóc ống đã hết ở cả hai nhánh. Cắt lượt giúp học nhanh hơn lúc đầu, còn lỗi kẹt tự hết khi học thêm. Công thức này có dùng được cho màn khác không? Mời Vân Anh trình bày tiếp.

### Phần 3. Vân Anh

#### Slide 10. Cùng công thức trên năm màn đích

*Đi từ trên xuống dưới theo ba màu.*

> Cảm ơn Linh. Áp dụng transfer learning và cắt lượt đứng yên, nhóm thu được ba kết cục. Màn 5-1, 1-2 và 3-2 đều đạt từ 95% trở lên; lối đi ở đây chủ yếu sang phải, giống màn nguồn. Màn 7-1 dừng ở 73%. Màn 4-2 không có lượt nào chạm cờ nên nhóm dừng sớm.
>
> Nhóm cũng thử zero-shot, cho mô hình 1-1 chơi thẳng năm màn lạ. Cả năm màn đều 0 trên 20. Vì vậy vẫn phải fine-tune trên từng màn đích.

#### Slide 11. Hai giới hạn của công thức

> Hai màn chưa qua cho thấy hai giới hạn khác nhau. Ở 7-1, Hammer Bros ném búa theo quỹ đạo ngẫu nhiên. Bốn khung chỉ dài khoảng 0,27 giây, không đủ để đoán cả quỹ đạo, nên trạng thái mất tính Markov. Đây là cách giải thích của nhóm, chưa có thí nghiệm tách riêng.
>
> Ở 4-2, cả 60 lượt dừng tại cùng một điểm. Mario chui vào dưới khối trần thấp nên không nhảy qua được ống. Muốn qua phải lùi lại rồi leo lên phía trên, ngược với thiên kiến đi phải từ màn nguồn. Đây là negative transfer, và giống lỗi nóc ống ở 1-2: tác tử không chịu lùi.

#### Slide 12. Kết quả chính thức

> Để tránh chọn mô hình theo tập chấm, nhóm chọn checkpoint trên 60 lượt phát triển, khóa lại, rồi mới chạy seed 2026 đúng một lần. Kết quả là 19, 20 và 19 trên 20 lượt, đều vượt ngưỡng 16. Vì chỉ có 20 lượt nên khoảng tin cậy còn rộng, nhóm báo cáo kèm cả tập phát triển.

#### Slide 13. Demo trên seed 2026

*Mở video 1-2 ngay khi chuyển slide và nói đè lên video. Video 1-2 dài 19 giây, video 5-1 dài 22 giây.*

> Đây là video chấm chính thức của màn 1-2. Mời thầy cô chú ý đoạn cuối: Mario đi thẳng vào miệng ống, không nhảy lên nóc như mô hình 1 triệu bước.

*Mở video 5-1.*

> Ở màn 5-1, tác tử phải né đạn Bullet Bill và nhiều quái cùng lúc. Màn này nằm ngoài danh sách của đề, và tác tử đạt 19 trên 20 lượt.

#### Slide 14. Kết luận

> Quay lại câu hỏi đầu bài. Để qua màn khác, tác tử cần trọng số từ màn nguồn, fine-tune trên màn đích, và dữ liệu không bị lượt kẹt làm loãng. Cách này hiệu quả khi lối đi chủ yếu sang phải. Nó dừng lại khi cần nhớ quá bốn khung, hoặc cần lùi lại.
>
> Hạn chế chính là ablation mới có hai seed, và 3-2, 5-1 chưa được so với học từ đầu. Bước tiếp theo là thêm seed, thêm bộ nhớ và thưởng thăm dò. Em xin cảm ơn thầy cô và các bạn đã lắng nghe.

## Câu hỏi có thể gặp

| Câu hỏi | Ý trả lời | Mở slide |
| --- | --- | :---: |
| GPU chỉ chênh 50 so với 46, sao vẫn chọn γ = 0,9? | Đây là lựa chọn thực nghiệm. C1 dẫn trước ở mốc 1M trên cả hai phần cứng. C2 đạt 30/60 trên CPU và 46/60 trên GPU, nên từng lần chạy đơn lẻ dao động lớn. | A6 |
| Sao biết C2, C3 chậm không phải do PPO mất ổn định? | approxKL chủ yếu ở 0,006 đến 0,011 nat, tỷ lệ cắt 0,05 đến 0,13, giống nhau ở cả ba cấu hình. | A2 |
| p = 0,04 có đủ để kết luận không? | Chưa. Kiểm định Fisher coi 120 lượt là độc lập, trong khi chỉ có 2 seed huấn luyện. Gộp hai mốc thì p = 0,15. | 9 |
| Lỗi kẹt tự hết ở cả hai nhánh, vậy cắt lượt để làm gì? | Để đoạn thu bớt mẫu lặp. Lượt ngắn còn 257 bước so với 632 và 468, và đạt 0,80 lần đầu sớm hơn ở cả hai seed. | 8 |
| Sao chọn ngưỡng 200 bước? | 200 bước là khoảng 13,3 giây trong game. Báo cáo chưa có thí nghiệm so các ngưỡng khác. Không nên dùng nếu màn có đoạn chờ dài hơn mức này. | 7 |
| Bằng chứng nào cho thấy 7-1 mất tính Markov? | Chưa có bằng chứng trực tiếp, đây là cách giải thích. Muốn kiểm chứng cần so với mạng có bộ nhớ. Hai cấu hình đã thử khác nhau ở ba yếu tố nên chưa tách được. | A6 |
| Zero-shot thử trên những màn nào? | 3-2, 5-1, 6-2, 7-1, 8-1. Tập này khác năm màn đích ở slide 10 (5-1, 1-2, 3-2, 7-1, 4-2). | 10 |
| Vì sao GPU chỉ nhanh hơn khoảng 1,5 lần? | Trình giả lập NES chạy trên CPU chiếm phần lớn thời gian. | A7 |
| Đủ sáu đường cong học chưa? | Tỷ lệ chạm cờ ở slide 3; approxKL và tỷ lệ cắt ở A2; lợi tức và vị trí x ở A3; entropy ở A4. | A2 đến A4 |
| Kiểm thử và phân công thế nào? | 261/261 bài kiểm thử đạt; phân công theo bảng. | A8, A9 |
