# Kịch bản thuyết trình 10 phút, nhóm 7

Đề tài: Huấn luyện tác tử chơi Super Mario Bros từ điểm ảnh bằng PPO.
Slide: `main.pdf`, gồm 14 slide chính và 12 slide phụ lục (A1 đến A12) cho phần hỏi đáp.

## Phân vai và thời lượng

| Slide | Người nói | Nội dung | Thời lượng | Mốc kết thúc |
| :---: | --- | --- | :---: | :---: |
| 1 | Hiền Trang | Trang bìa | 0:14 | 0:14 |
| 2 | Hiền Trang | Mô hình hóa bài toán | 0:49 | 1:04 |
| 3 | Hiền Trang | Chính sách, hàm giá trị và khung actor-critic | 0:37 | 1:40 |
| 4 | Hiền Trang | Lựa chọn thuật toán | 0:42 | 2:22 |
| 5 | Hiền Trang | Kiến trúc mạng | 0:40 | 3:02 |
| 6 | Khánh Linh | Mẫu dữ liệu và đoạn thu | 0:43 | 3:45 |
| 7 | Khánh Linh | Ước lượng lợi thế và ranh giới lượt | 0:55 | 4:40 |
| 8 | Khánh Linh | Hàm mục tiêu PPO | 0:46 | 5:26 |
| 9 | Khánh Linh | Các lựa chọn theo kết quả thực nghiệm | 0:23 | 5:49 |
| 10 | Vân Anh | Chẩn đoán thất bại trên màn 1-2 | 0:44 | 6:33 |
| 11 | Vân Anh | Đối chứng: cắt ngắn lượt đứng yên | 0:34 | 7:06 |
| 12 | Vân Anh | Phạm vi và giới hạn của thiết kế | 0:28 | 7:34 |
| 13 | Vân Anh | Kết quả chính thức | 0:54 | 8:28 |
| 14 | Vân Anh | Kết luận | 0:28 | 8:56 |

Tổng khoảng **8:56** ở nhịp 160 âm tiết mỗi phút, đã tính 1 giây chuyển mỗi slide, 4 giây mỗi lần đổi người và 42 giây chiếu hai video. Phần nói: Hiền Trang 3:02, Khánh Linh 2:47, Vân Anh 3:08.

Nếu hết slide 12 mà đồng hồ đã quá 8:45, chỉ mở video 1-2 ở slide 13 để lấy lại khoảng 22 giây.

Cách đọc số: `1-1` đọc là "một một", `γ` đọc là "gamma", `x = 2.674` đọc là "x bằng hai nghìn sáu trăm bảy mươi tư".

Bảng trên slide đã đủ để người nghe tự đọc. Người nói chỉ nêu ý chung và một hoặc hai dòng đáng chú ý, không đọc từng dòng.

## Lời nói từng slide

### Hiền Trang: thiết lập bài toán và lựa chọn thiết kế

#### Slide 1. Trang bìa

> Em chào thầy cô và các bạn. Nhóm em trình bày cách thiết kế và huấn luyện một tác tử chơi Super Mario Bros trực tiếp từ điểm ảnh bằng PPO.

#### Slide 2. Mô hình hóa bài toán

> Trước hết, nhóm đưa trò chơi về một bài toán quyết định. Tác tử chỉ thấy màn hình, nên đây là bài toán quan sát một phần. Một ảnh tĩnh không cho biết Mario đang bay lên hay rơi xuống, vì vậy nhóm ghép bốn ảnh liên tiếp làm trạng thái.
>
> Các thành phần còn lại nằm trong bảng. Tập hành động là tập nhỏ nhất có nút lùi. Phần thưởng chủ yếu dựa vào tiến độ, vì nếu chỉ thưởng khi chạm cờ thì tín hiệu quá thưa. Em xin lưu ý hai dòng cuối: kết thúc là luật của trò chơi, còn cắt ngắn là giới hạn do nhóm đặt ra. Hai trường hợp này sẽ được xử lý khác nhau khi tính lợi thế.

#### Slide 3. Chính sách, hàm giá trị và khung actor-critic

> Chính sách là một phân phối xác suất trên bảy hành động, do actor xuất ra. Critic ước lượng giá trị của trạng thái. Từ đó ta tính được lợi thế, tức là hành động vừa chọn tốt hơn mức trung bình bao nhiêu, và dùng nó làm trọng số để cập nhật actor.
>
> Nhóm cần cả hai. Nếu chỉ có actor, tín hiệu học có phương sai lớn. Nếu chỉ có critic, chính sách sẽ tất định, trong khi giao thức chấm lại lấy mẫu từ một phân phối.

#### Slide 4. Lựa chọn thuật toán

> Vì sao là PPO? Bài toán có ba yêu cầu. Mẫu rất đắt vì phải chạy giả lập, nên cần dùng lại. Chính sách phải ngẫu nhiên. Và actor với critic nên dùng chung mạng xử lý ảnh.
>
> DQN dùng lại mẫu tốt nhất nhưng học chính sách tham lam. A2C chỉ dùng mỗi mẫu một lần. TRPO kiểm soát bước cập nhật chặt hơn, nhưng không tương thích với mạng dùng chung. PPO đáp ứng cả ba, đổi lại chỉ hạn chế KL một cách gián tiếp, nên nhóm phải theo dõi chỉ số này khi huấn luyện.

#### Slide 5. Kiến trúc mạng

> Mạng gồm ba lớp tích chập và một lớp kết nối đầy đủ, rồi tách thành hai đầu. Phần dùng chung chiếm gần như toàn bộ tham số, nên tách thành hai mạng riêng sẽ gần như gấp đôi chi phí.
>
> Nhóm chọn chồng khung thay cho mạng hồi quy, vì bốn khung đủ cho vận tốc và các mẫu vẫn xáo trộn được. Mạng sâu hơn như IMPALA chưa cần thiết, vì mạng này đã vượt ngưỡng ở bốn màn. Giới hạn của lựa chọn này sẽ xuất hiện ở màn 7-1. Mời Khánh Linh trình bày cách học từ dữ liệu.

### Khánh Linh: dữ liệu và thuật toán học

#### Slide 6. Mẫu dữ liệu và đoạn thu

> Mỗi ô trong lưới là một mẫu. Ngoài trạng thái, hành động và phần thưởng, mẫu còn lưu hai cờ, log xác suất và giá trị tại lúc thu. Log xác suất cũ bắt buộc phải lưu, vì sau khi cập nhật thì mạng đã khác.
>
> Mười sáu môi trường chạy song song tạo ra hơn bốn nghìn mẫu mỗi đoạn. Chạy song song cũng làm các mẫu ít tương quan hơn, vai trò mà bộ nhớ phát lại đảm nhận ở DQN. Mỗi đoạn được học bốn lượt rồi bỏ, vì PPO học theo chính sách hiện tại.

#### Slide 7. Ước lượng lợi thế và ranh giới lượt

> Lợi thế được tính bằng GAE. Tham số lambda cân bằng giữa sai số TD một bước, vốn bị chệch, và Monte Carlo, vốn có phương sai lớn. Điểm quan trọng nằm ở giá trị kế tiếp. Khi lượt kết thúc thật, tương lai bằng không. Khi lượt bị cắt ngắn, trò chơi vẫn còn tiếp, nên phải lấy ước lượng của critic.
>
> Điều này quyết định cách xử lý lượt đứng yên. Mario có thể đứng một chỗ khoảng một nghìn bảy trăm bước và làm đầy bộ đệm bằng các mẫu gần giống nhau. Nếu phạt thì ta đã đổi bài toán. Nếu coi là kết thúc thì critic sẽ học sai, vì bộ đếm không có trong ảnh. Nhóm chọn cắt ngắn và giữ bootstrap: dữ liệu thay đổi, còn mục tiêu học thì không.

#### Slide 8. Hàm mục tiêu PPO

> Hàm mục tiêu gồm ba số hạng cho actor, critic và entropy. Phần cốt lõi là phép cắt. Khi xác suất của một hành động đã thay đổi quá hai mươi phần trăm theo hướng có lợi, đồ thị nằm ngang và mẫu đó không đẩy chính sách đi xa hơn. Nhờ vậy nhóm dùng lại được mỗi mẫu trong bốn epoch.
>
> Hệ số của critic được đặt nhỏ vì hai đầu dùng chung thân mạng, còn thưởng entropy giữ cho chính sách tiếp tục thăm dò. Khi huấn luyện trên màn 1-1, approxKL và tỷ lệ cắt đều ở mức thấp, tức là bước cập nhật không quá lớn.

#### Slide 9. Các lựa chọn theo kết quả thực nghiệm

> Một số lựa chọn khác được quyết định bằng thực nghiệm. Nhóm giữ gamma bằng 0,9, giữ hàm thưởng gốc, và học chuyển giao từ màn đã vượt. Mỗi cấu hình mới chạy một lần, nên đây là căn cứ để chọn, chưa phải kết luận chung. Mời Vân Anh trình bày phần phân tích.

### Vân Anh: phân tích, kết quả và kết luận

#### Slide 10. Chẩn đoán thất bại trên màn 1-2

> Sau một triệu bước trên màn 1-2, mười lăm trên sáu mươi lượt kẹt tại cùng một điểm trên nóc ống. Muốn thoát, Mario phải lùi trái, nhưng xác suất của hành động này chỉ còn 0,12 phần trăm. Một nguyên nhân có thể là lùi lại bị trừ thưởng ngay, còn lợi ích chỉ đến sau nhiều bước.
>
> Đáng chú ý là entropy vẫn cao, vì sáu hành động còn lại được chọn khá đều. Nếu chỉ nhìn entropy trung bình, ta sẽ không thấy một hành động đã ngừng được thăm dò.

#### Slide 11. Đối chứng: cắt ngắn lượt đứng yên

> Nhóm kiểm tra việc cắt ngắn bằng một đối chứng chỉ đổi một yếu tố, trên hai seed. Nhánh có cắt đạt ngưỡng sớm hơn ở cả hai seed. Ở mốc ba triệu bước, nhánh này cũng cao hơn khoảng chín điểm phần trăm.
>
> Tuy vậy, đây mới là một xu hướng. Ở mốc hai triệu bước hai nhánh bằng nhau, và cuối cùng cả hai nhánh đều hết kẹt. Vì vậy nhóm chỉ kết luận rằng cắt ngắn giúp học nhanh hơn ở giai đoạn đầu.

#### Slide 12. Phạm vi và giới hạn của thiết kế

> Áp dụng cùng thiết kế cho các màn khác, ba màn vượt ngưỡng và hai màn thì không. Hai màn này ứng với hai giả định của thiết kế.
>
> Ở 7-1, búa bay ngẫu nhiên và kéo dài, nên bốn khung nhiều khả năng không đủ. Ở 4-2, Mario phải lùi lại để tìm đường, ngược với hướng được thưởng, nên tác tử không tìm ra lối đi.

#### Slide 13. Kết quả chính thức

> Trong lần chấm chính thức với seed 2026, cả ba màn nộp đều vượt ngưỡng, khi tất cả mẹo huấn luyện đã tắt.

[Mở video 1-2, khoảng 19 giây, nói trong lúc chiếu]

> Đây là màn 1-2. Mario đi qua đoạn ống thoát mà trước đó bị kẹt.

[Mở video 5-1, khoảng 22 giây, nói trong lúc chiếu]

> Và đây là 5-1, màn nhóm tự chọn ngoài danh sách.

#### Slide 14. Kết luận

> Tóm lại, mỗi thành phần trong thiết kế đều xuất phát từ một đặc điểm của bài toán. Thiết kế này đủ cho các màn đi thẳng sang phải, và gặp giới hạn khi cần nhớ lâu hoặc cần đi ngược hướng được thưởng. Bước tiếp theo là thêm mạng hồi quy, thưởng thăm dò và chạy nhiều seed hơn. Em xin cảm ơn thầy cô và các bạn đã lắng nghe.

## Câu hỏi có thể gặp

| Câu hỏi | Ý trả lời | Mở slide |
| --- | --- | :---: |
| Sao không dùng DQN, vì DQN dùng lại mẫu nhiều hơn? | Đề bài quy định PPO. Ngoài ra, DQN cho chính sách tham lam, trong khi giao thức chấm lấy mẫu từ phân phối; bộ nhớ phát lại một triệu ảnh cần khoảng 7 GB. Nhóm chưa chạy DQN nên không khẳng định PPO cho kết quả cao hơn. | 4 |
| Dùng chung thân mạng có làm critic lấn át actor không? | Có nguy cơ đó. Nhóm hạn chế bằng c_v = 0,25 và cắt chuẩn gradient ở 0,5. Nhóm chưa so với hai mạng riêng. | 5, 8 |
| Vì sao phải lưu log xác suất cũ? | Đó là mẫu số của tỷ số ρ. Sau mini-batch đầu tiên mạng đã đổi nên không tính lại được. | 6 |
| λ = 0,95 có ý nghĩa gì khi γ chỉ là 0,9? | Trọng số giảm theo γλ = 0,855 mỗi bước, tức giảm một nửa sau khoảng 4,4 bước. Lợi thế chủ yếu dựa vào vài bước kế tiếp. | 7 |
| Hết giờ là kết thúc hay cắt ngắn? | Là kết thúc (Z = 1), vì đồng hồ là luật của trò chơi. Chỉ giới hạn 200 bước do nhóm đặt mới là cắt ngắn. | 2, 7 |
| Phép cắt có bảo đảm KL nhỏ không? | Không. Nó chỉ bỏ động lực đẩy ρ ra ngoài khoảng cắt. Vì vậy nhóm theo dõi approxKL, nằm trong 0,004 đến 0,012 nat trên 1-1. | 8, A3 |
| GPU chỉ chênh 50 so với 46, sao vẫn chọn γ = 0,9? | Đây là lựa chọn thực nghiệm: cấu hình này dẫn trước ở mốc 1 triệu bước trên cả hai phần cứng. C2 đạt 30/60 trên CPU và 46/60 trên GPU, nên một lần chạy đơn lẻ dao động lớn. | 9 |
| p = 0,04 có đủ để kết luận không? | Chưa. Kiểm định Fisher coi 120 lượt là độc lập, trong khi chỉ có hai seed huấn luyện. Gộp hai mốc thì p = 0,15. | 11 |
| Lỗi kẹt tự hết ở cả hai nhánh, vậy cắt lượt để làm gì? | Để đoạn thu bớt mẫu lặp. Lượt còn 257 bước so với 632 và 468, và đạt 0,80 lần đầu sớm hơn ở cả hai seed. | 11 |
| Sao chọn ngưỡng 200 bước? | Khoảng 13,3 giây trong game. Báo cáo chưa so các ngưỡng khác. Không nên dùng nếu màn có đoạn chờ dài hơn mức này. | 7 |
| Bằng chứng nào cho thấy 7-1 mất tính Markov? | Chưa có bằng chứng trực tiếp, đây là cách giải thích. Muốn kiểm chứng cần so với mạng có bộ nhớ. | 12, A8 |
| Mô hình 1-1 chơi thẳng màn khác được không? | Không: 0/20 trên 3-2, 5-1, 6-2, 7-1 và 8-1. Tập này khác năm màn đích ở slide 12. | A6 |
| Vì sao GPU chỉ nhanh hơn khoảng 1,5 lần? | Trình giả lập vẫn chạy trên CPU và chiếm phần lớn thời gian. | A9 |
| Các đường cong học ở đâu? | Tỷ lệ chạm cờ và lợi tức ở A2; approxKL và tỷ lệ cắt ở A3; entropy ở A4; màn 1-2 và 5-1 ở A5; vị trí x có trong báo cáo. | A2 đến A5 |
| Kiểm thử và phân công thế nào? | 261/261 bài kiểm thử đạt; phân công theo bảng. | A10, A11 |
