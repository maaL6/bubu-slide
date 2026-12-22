# Kịch bản thuyết trình 10 phút, nhóm 7

Đề tài: Huấn luyện tác tử chơi Super Mario Bros từ điểm ảnh bằng PPO.
Slide: `main.pdf`, gồm 15 slide, không có phụ lục.

## Phân vai và thời lượng

| Slide | Người nói | Nội dung | Thời lượng | Mốc kết thúc |
| :---: | --- | --- | :---: | :---: |
| 1 | Hiền Trang | Trang bìa | 0:14 | 0:14 |
| 2 | Hiền Trang | Thiết lập bài toán | 0:25 | 0:40 |
| 3 | Hiền Trang | Đặc điểm bài toán và quyết định thiết kế | 0:32 | 1:12 |
| 4 | Hiền Trang | Lựa chọn thuật toán | 0:36 | 1:48 |
| 5 | Hiền Trang | Kiến trúc mạng và các đánh đổi | 0:31 | 2:20 |
| 6 | Hiền Trang | Đoạn thu: kích thước và hệ quả | 0:31 | 2:51 |
| 7 | Khánh Linh | Xử lý lượt đứng yên: kết thúc hay cắt ngắn | 0:42 | 3:33 |
| 8 | Khánh Linh | Mục tiêu PPO và kiểm chứng việc dùng lại mẫu | 0:40 | 4:14 |
| 9 | Khánh Linh | Cài đặt: siêu tham số và kiểm thử | 0:32 | 4:46 |
| 10 | Khánh Linh | Các lựa chọn theo kết quả thực nghiệm | 0:44 | 5:29 |
| 11 | Vân Anh | Chẩn đoán thất bại trên màn 1-2 | 0:55 | 6:24 |
| 12 | Vân Anh | Đối chứng trên màn 1-2: cắt ngắn lượt đứng yên | 0:34 | 6:58 |
| 13 | Vân Anh | Phạm vi và giới hạn của thiết kế | 0:46 | 7:44 |
| 14 | Vân Anh | Kết quả chính thức và chi phí huấn luyện | 0:54 | 8:38 |
| 15 | Vân Anh | Kết luận và phân công | 0:40 | 9:19 |

Tổng khoảng **9:19** ở nhịp 160 âm tiết mỗi phút, đã tính 1 giây chuyển mỗi slide, 4 giây mỗi lần đổi người và 42 giây chiếu hai video. Phần nói: Hiền Trang 2:51, Khánh Linh 2:38, Vân Anh 3:50.

Nếu bị chậm, chỉ lướt qua slide 9, bỏ đoạn thứ hai ở slide 7, hoặc chỉ mở video 1-2 ở slide 14.

Cách đọc số: `1-1` đọc là "một một", `γ` đọc là "gamma", `x = 2.674` đọc là "x bằng hai nghìn sáu trăm bảy mươi tư".

Bảng trên slide đã đủ để người nghe tự đọc. Người nói chỉ nêu ý chung và một hoặc hai dòng đáng chú ý, không đọc từng dòng.

## Lời nói từng slide

### Hiền Trang: bài toán và lựa chọn thiết kế

#### Slide 1. Trang bìa

> Em chào thầy cô và các bạn. Nhóm em trình bày cách thiết kế và huấn luyện một tác tử chơi Super Mario Bros trực tiếp từ điểm ảnh bằng PPO.

#### Slide 2. Thiết lập bài toán

> Đây là đặc tả bài toán. Em xin lưu ý ba điểm. Cắt ngắn là giới hạn do nhóm thêm vào khi huấn luyện, không thuộc trò chơi. Critic chỉ dùng để ước lượng lợi thế, còn lợi thế là trọng số cập nhật actor. Và tiêu chí chấm là tỷ lệ chạm cờ, khác với lợi tức mà thuật toán tối ưu.

#### Slide 3. Đặc điểm bài toán và quyết định thiết kế

> Bốn đặc điểm sau chi phối toàn bộ thiết kế. Trình giả lập là nút thắt, chuyển sang GPU chỉ nhanh hơn một phẩy năm lần, nên mỗi mẫu phải được dùng nhiều lần. Lượt kẹt lấn át dữ liệu: trên màn 1-2, chúng chỉ chiếm hai mươi lăm phần trăm số lượt nhưng tới sáu mươi chín phần trăm số bước. Và phần thưởng tiến phải khiến hành động lùi gần như biến mất, đúng ở chỗ cần lùi.

#### Slide 4. Lựa chọn thuật toán

> Tiêu chí đầu tiên là số lần dùng lại mẫu. DQN dùng lại nhiều nhất, nhưng tốn bộ nhớ, và chính sách rút ra từ giá trị lớn nhất, khác với cách chấm. A2C chỉ dùng mỗi mẫu một lần.
>
> Muốn dùng lại mẫu thì phải giới hạn mức thay đổi của chính sách. TRPO ràng buộc KL, nhưng không tương thích với thân mạng dùng chung. PPO dùng được bốn lần với tối ưu bậc một. Cái giá là KL không được chặn, nên nhóm phải đo.

#### Slide 5. Kiến trúc mạng và các đánh đổi

> Chín mươi lăm phần trăm tham số nằm ở lớp kết nối đầy đủ, thuộc thân mạng, nên tách actor và critic sẽ gần như gấp đôi chi phí. Đổi lại, gradient của critic tác động tới actor, và nhóm hạn chế bằng hệ số nhỏ.
>
> Với mạng hồi quy, trạng thái ẩn lưu lúc thu sẽ cũ dần qua bốn epoch. Chồng khung tránh được điều đó, nhưng chỉ nhớ khoảng một phần tư giây.

#### Slide 6. Đoạn thu: kích thước và hệ quả

> Mỗi đoạn thu gồm mười sáu môi trường, mỗi môi trường hai trăm năm mươi sáu bước. Trọng số của GAE còn dưới mười phần trăm sau mười lăm bước, nên việc dừng ở biên gần như không ảnh hưởng.
>
> Vấn đề nằm ở lượt kẹt. Một lượt chiếm trọn một môi trường trong hơn sáu đoạn thu liên tiếp, và vì dữ liệu tính theo bước, nó chi phối gradient. Mời Khánh Linh trình bày cách xử lý.

### Khánh Linh: mục tiêu học, cài đặt và lựa chọn

#### Slide 7. Xử lý lượt đứng yên: kết thúc hay cắt ngắn

> Phạt đứng yên thì đổi hàm thưởng, mà lượt kẹt vẫn dài. Ghi là kết thúc thì giá trị kế tiếp bị gán bằng không, nên lợi thế bị lệch, tỷ lệ với giá trị tại điểm cắt, rồi lan ngược về các bước trước. Cắt ngắn và giữ bootstrap chỉ thay đổi phân bố dữ liệu, nên nhóm chọn cách này.
>
> Nói cho công bằng, tại chính điểm kẹt, giá trị lúc đó gần bằng không nên hai cách gần như nhau. Khác biệt xuất hiện khi lượt bị cắt ở nơi critic đánh giá cao.

#### Slide 8. Mục tiêu PPO và kiểm chứng việc dùng lại mẫu

> Hình bên trái cho thấy khi tỷ số đã vượt ngưỡng theo hướng có lợi, đồ thị nằm ngang và mẫu đó không còn tạo gradient. Nhưng các mẫu còn lại vẫn thay đổi tham số chung, nên chính sách mới không chắc ở gần chính sách cũ.
>
> Mỗi đoạn thu được cập nhật ba mươi hai lần, nên nhóm kiểm tra bằng số đo. Trên màn 1-1, với cả ba cấu hình, approxKL cao nhất khoảng 0,012 nat và khoảng mười ba phần trăm mẫu bị cắt. Dùng lại mẫu bốn lần vẫn giữ được bước cập nhật nhỏ.

#### Slide 9. Cài đặt: siêu tham số và kiểm thử

> Siêu tham số dùng chung cho cả ba màn nộp, và nhóm không dừng sớm theo KL. Phần cài đặt đạt toàn bộ hai trăm sáu mươi mốt bài kiểm thử. Đáng chú ý nhất là lỗi đầu tiên: trình giả lập dùng lại vùng nhớ ảnh, nên nếu không sao chép, phép lấy cực đại sẽ so một khung với chính nó. Hai lỗi còn lại liên quan tới mốc xa nhất và tới đường cong học khi huấn luyện tiếp.

#### Slide 10. Các lựa chọn theo kết quả thực nghiệm

> Trên màn 1-1, gamma 0,9 vượt ngưỡng ở khoảng 0,69 triệu bước, còn gamma 0,99 học chậm hơn dù bước cập nhật có độ lớn tương đương. Khác biệt vì vậy nhiều khả năng đến từ phương sai của lợi thế. Đổi hàm thưởng cho kết quả tương đương, nên nhóm giữ hàm thưởng gốc. Trên màn 1-2, học từ đầu dừng lại rất sớm, còn học chuyển giao đi xa gấp đôi.
>
> Mỗi cấu hình mới chạy một lần, nên đây là căn cứ để chọn, chưa phải kết luận chung. Mời Vân Anh phân tích các thất bại.

### Vân Anh: phân tích, kết quả và kết luận

#### Slide 11. Chẩn đoán thất bại trên màn 1-2

> Nhìn vào vị trí kết thúc, các lượt chết nằm rải rác, nhưng cả mười lăm lượt hết giờ đều dừng ở cùng một tọa độ, trên nóc ống thoát. Muốn thoát, Mario phải lùi trái, nhưng xác suất của hành động này chỉ còn 0,12 phần trăm. Một nguyên nhân có thể là lùi lại bị trừ thưởng ngay, còn lợi ích chỉ đến sau nhiều bước.
>
> Đáng chú ý là entropy vẫn cao, vì sáu hành động còn lại được chọn khá đều. Nếu chỉ nhìn entropy trung bình, ta sẽ không thấy vấn đề này. Khi mô phỏng cắt hai trăm bước trên chính các lượt này, tổng số bước giảm hơn một nửa mà không mất lượt chạm cờ nào.

#### Slide 12. Đối chứng trên màn 1-2: cắt ngắn lượt đứng yên

> Nhóm kiểm tra việc cắt ngắn bằng một đối chứng chỉ đổi một yếu tố, trên hai seed. Hai đường màu xanh, có cắt, đạt ngưỡng sớm hơn, và mỗi lượt chỉ còn hai trăm năm mươi bảy bước, đúng với mục đích sửa phân bố dữ liệu. Ở mốc ba triệu bước, nhánh này cao hơn khoảng chín điểm phần trăm.
>
> Tuy vậy, đây mới là một xu hướng, vì mỗi nhánh chỉ có hai lần huấn luyện, và cuối cùng cả hai nhánh đều hết kẹt.

#### Slide 13. Phạm vi và giới hạn của thiết kế

> Áp dụng cùng thiết kế, ba màn vượt ngưỡng và hai màn thì không. Màn 5-1 ở mốc một triệu bước mới chạm cờ một lượt, nhưng đạt năm mươi chín trên sáu mươi ở mốc năm triệu. Nếu không huấn luyện tiếp, mô hình 1-1 không qua được màn nào trong năm màn đã thử.
>
> Ở 7-1, búa bay ngẫu nhiên và kéo dài, nên bốn khung nhiều khả năng không đủ. Nhóm đã thử tăng hệ số entropy và thêm thưởng cờ, nhưng kết quả không tốt hơn. Ở 4-2, cả sáu mươi lượt dừng trước cùng một ống cao, vì phải lùi lại để tìm đường, ngược với hướng được thưởng.

#### Slide 14. Kết quả chính thức và chi phí huấn luyện

> Trong lần chấm chính thức, cả ba màn nộp đều vượt ngưỡng, khi tất cả mẹo huấn luyện đã tắt. Màn tốn nhất là 5-1, gần mười ba giờ.

[Mở video 1-2, khoảng 19 giây, nói trong lúc chiếu]

> Đây là màn 1-2. Mario đi qua đoạn ống thoát mà trước đó bị kẹt.

[Mở video 5-1, khoảng 22 giây, nói trong lúc chiếu]

> Và đây là 5-1, màn nhóm tự chọn ngoài danh sách.

#### Slide 15. Kết luận và phân công

> Nhóm rút ra ba điều. Khi trình giả lập là nút thắt, số lần dùng lại mẫu là tiêu chí chọn thuật toán. Khi học theo chính sách, lượt dài chi phối dữ liệu, nên cần sửa phân bố dữ liệu mà không đổi hàm thưởng. Và entropy trung bình không đủ để phát hiện một hành động đã mất thăm dò.
>
> Bước tiếp theo là chạy thêm seed, thử mạng hồi quy cho 7-1 và thưởng thăm dò cho 4-2. Phân công của nhóm ở bảng bên dưới. Em xin cảm ơn thầy cô và các bạn đã lắng nghe.

## Câu hỏi có thể gặp

| Câu hỏi | Ý trả lời | Mở slide |
| --- | --- | :---: |
| Sao không dùng DQN, vì DQN dùng lại mẫu nhiều hơn? | Đề bài quy định PPO. Ngoài ra, chính sách của DQN rút từ max Q trong khi giao thức chấm lấy mẫu từ phân phối; bộ nhớ phát lại một triệu ảnh cần khoảng 7 GB. Nhóm chưa chạy DQN nên không khẳng định PPO cho kết quả cao hơn. | 4 |
| Số 8 lần của DQN lấy từ đâu? | Cấu hình gốc của Mnih và cộng sự (2015): mỗi 4 bước lấy một mini-batch 32 mẫu, nên trung bình mỗi mẫu được dùng 32/4 = 8 lần. | 4 |
| Số 69% đo ở đâu? | Trên 60 lượt đánh giá của mô hình 1 triệu bước: 25.117 bước kẹt trong 36.498 bước. Nhóm không đo trực tiếp trong lúc huấn luyện. | 3, 11 |
| Dùng chung thân mạng có làm critic lấn át actor không? | Có nguy cơ đó. Nhóm hạn chế bằng c_v = 0,25 và cắt chuẩn gradient ở 0,5. Nhóm chưa so với hai mạng riêng. | 5 |
| Công thức lệch ở slide 7 suy ra thế nào? | Ghi Z = 1 làm sai số TD tại bước T mất số hạng γV. GAE cộng các sai số TD với trọng số (γλ)^k, nên bước cách k bước bị lệch −γ(γλ)^k V. | 7 |
| Vì sao phải lưu log xác suất cũ? | Đó là mẫu số của tỷ số ρ. Sau mini-batch đầu tiên mạng đã đổi nên không tính lại được. | 2, 6, 8 |
| λ = 0,95 có ý nghĩa gì khi γ chỉ là 0,9? | Trọng số giảm theo γλ = 0,855 mỗi bước, tức giảm một nửa sau khoảng 4,4 bước. Lợi thế chủ yếu dựa vào vài bước kế tiếp. | 6, 7 |
| Hết giờ là kết thúc hay cắt ngắn? | Là kết thúc (Z = 1), vì đồng hồ là luật của trò chơi. Chỉ giới hạn 200 bước do nhóm đặt mới là cắt ngắn. | 2, 7 |
| Phép cắt có bảo đảm KL nhỏ không? | Không. Nó chỉ bỏ động lực đẩy ρ ra ngoài khoảng cắt. Vì vậy nhóm theo dõi approxKL, nằm trong 0,004 đến 0,012 nat trên 1-1. | 8 |
| GPU chỉ chênh 50 so với 46, sao vẫn chọn γ = 0,9? | Đây là lựa chọn thực nghiệm: cấu hình này dẫn trước ở mốc 1 triệu bước trên cả hai phần cứng. C2 đạt 30/60 trên CPU và 46/60 trên GPU, nên một lần chạy đơn lẻ dao động lớn. | 10 |
| p = 0,04 có đủ để kết luận không? | Chưa. Kiểm định Fisher coi 120 lượt là độc lập, trong khi chỉ có hai seed huấn luyện. Gộp hai mốc thì p = 0,15. | 12 |
| Lỗi kẹt tự hết ở cả hai nhánh, vậy cắt lượt để làm gì? | Để đoạn thu bớt mẫu lặp. Lượt còn 257 bước so với 632 và 468, và đạt 0,80 lần đầu sớm hơn ở cả hai seed. | 12 |
| Sao chọn ngưỡng 200 bước? | Khoảng 13,3 giây trong game. Báo cáo chưa so các ngưỡng khác. Không nên dùng nếu màn có đoạn chờ dài hơn mức này. | 7 |
| Bằng chứng nào cho thấy 7-1 mất tính Markov? | Chưa có bằng chứng trực tiếp, đây là cách giải thích. Muốn kiểm chứng cần so với mạng có bộ nhớ. | 13 |
| Mô hình 1-1 chơi thẳng màn khác được không? | Không: 0/20 trên 3-2, 5-1, 6-2, 7-1 và 8-1. Tập này khác năm màn đích ở slide 13. | 13 |
| Vì sao GPU chỉ nhanh hơn khoảng 1,5 lần? | Trình giả lập vẫn chạy trên CPU và chiếm phần lớn thời gian. | 3, 14 |
| Các đường cong học ở đâu? | approxKL và tỷ lệ cắt ở slide 8; tỷ lệ chạm cờ, lợi tức và entropy của 1-1 ở slide 10; màn 1-2 ở slide 12; màn 5-1 ở slide 13; vị trí x của 1-1 có trong báo cáo. | 8, 10, 12, 13 |
| Kiểm thử và phân công thế nào? | 261/261 bài kiểm thử đạt; phân công theo bảng. | 9, 15 |
