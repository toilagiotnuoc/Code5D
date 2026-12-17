# V7 · Nguồn âm thanh công khai cho lần thử trên máy

Các bản ghi nhiễu dưới đây thay thế bốn bản thu thiếu của nhóm. Không dùng kết quả để xác nhận số liệu v6. Bản MP3 công khai của từng nguồn được giải mã bằng FFmpeg, trộn xuống mono 16 kHz, PCM 16 bit. Không kéo dài hoặc lặp nối file.

| Tệp ở noise | Bản thu và tác giả | Giấy phép | Thời lượng |
|---|---|---|---|
| quat.wav | [Electric Fan 04 – unfa](https://freesound.org/people/unfa/sounds/170867/) | [CC0](https://creativecommons.org/publicdomain/zero/1.0/) | 61,34 giây |
| tv.wav | [Living Room Tone – MihlaliPhuthuma](https://freesound.org/people/MihlaliPhuthuma/sounds/766171/) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) | 216,245 giây |
| quat_train.wav | [room big fan – Yuval](https://freesound.org/people/Yuval/sounds/210098/) | [CC0](https://creativecommons.org/publicdomain/zero/1.0/) | 85,435 giây |
| tv_train.wav | [Living room ambiance with TV – Annerie](https://freesound.org/people/Annerie/sounds/268129/) | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) | 27,456 giây |

Hai tệp train chỉ dùng cho im lặng huấn luyện của nhóm chính. Mỗi tệp còn lại chia đôi theo thời gian cho dev và test. Từng môi trường có ít bản ghi nên các đoạn nhiễu có thể chồng lấn trong cùng tập. Tiếng TV thu trong phòng có thể lẫn âm thanh khác. Giữ thông tin tác giả và giấy phép khi sử dụng lại. Bản TV dùng cho dev/test có điều kiện phi thương mại.

Nguồn lệnh là [vkyc-data của nmnhut](https://github.com/nmnhut/vkyc-data/tree/main/recordings). Danh sách GitHub và mã Git blob nằm trong recordings.json. Tệp unpack.py xác minh từng ZIP trước khi giải nén các WAV và bỏ thư mục invalid. Lớp im lặng nhân tạo vẫn được tạo theo thiết kế V7.

Chạy từ thư mục DSP501 bằng Python với các thư viện của Code5D. Dùng python V7-real/unpack.py rồi python V7-real/run_real.py full. Chế độ pilot chỉ kiểm tra phần dữ liệu sẵn có vào thời điểm chạy. Chế độ full yêu cầu 19 thư mục lệnh và dùng cấu hình huấn luyện của Code5D. Mỗi chế độ có manifest.json ghi mã kiểm tra nguồn, số tệp và tham số.
