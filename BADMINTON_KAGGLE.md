# Lab20 trên Kaggle

Import `notebooks/n20_badminton_kaggle.ipynb` vào Kaggle Notebooks rồi chạy **Run All**. Dùng CPU (Accelerator None). Notebook chứa toàn bộ mã cần chạy, tự sinh dữ liệu và dùng các gói Python có sẵn nếu đã cài. Cuối phiên, tải `lab20_badminton_results.zip` trong Output và gửi lại.

## Đề cương thí nghiệm

Mô hình logistic regression của Badminton Vision AI Day18 báo độ tin cậy của phép chiếu sân. Nguồn là mẫu sân và nhiễu tổng hợp tự sinh bằng NumPy/OpenCV. Hình học trong `badminton/geometry.py` được tái sử dụng từ repo Day18 của Nguyễn Bá Thanh, commit `017aaea`. Gói này không dùng ảnh trận đấu, checkpoint bên thứ ba hay nhãn nhận diện cầu.

Nhóm camera 101–120 dùng train (960 mẫu trước lọc hình học), 201–208 dùng val (288) và 301–308 giữ cho test (288). Các nhóm đều mới so với Lab18. Mẫu có sai số RMS điểm sân ≤ 0,20 m là nhãn dương. Nếu RANSAC không tạo được phép chiếu hợp lệ, pipeline tự từ chối và gán nhãn âm cho mục tiêu sử dụng phép chiếu trong app. Các mẫu đó bị loại khỏi bước học mô hình, đồng thời vẫn nằm trong số đo val/test của pipeline.

| Cấu hình | Yếu tố thay đổi | Giả thuyết cần kiểm trên val |
|---|---|---|
| base | Gradient descent, LR 0,12 cố định, 301 epoch, L2 0,015 | Đường cong cho biết mức hội tụ chuẩn |
| cosine | LR giảm theo cosine đến 0,012 | Giảm bước cuối có thể giúp val loss ổn định hoặc có thể hội tụ chậm hơn |
| momentum | Trung bình gradient theo momentum 0,85 | Quán tính thay đổi tốc độ hội tụ và có thể ảnh hưởng điểm cuối |
| l2 | L2 tăng lên 0,10 | Trọng số nhỏ hơn có thể giảm phụ thuộc vào đặc trưng nhiễu, hoặc gây underfit |

Cả bốn chạy trên cùng nhóm dữ liệu và ba seed khởi tạo ghép cặp. Chuẩn hóa học từ train. Với từng run, chọn ngưỡng tối đa F1 trên val, phá hòa bằng precision rồi ngưỡng cao hơn. So sánh F1 và precision theo từng cặp seed, báo khoảng min–max của ba hiệu. Precision quan trọng vì tin nhầm phép chiếu xấu có thể làm sai thống kê theo mét. Chốt kỹ thuật ngoài baseline có F1 val trung bình tốt nhất, phá hòa bằng precision. Nếu kỹ thuật đứng đầu vẫn thua baseline hoặc dao động mạnh, báo đúng kết quả. Chọn run của kỹ thuật đó trên val trước khi mở test.

## Chạy lại từ mã nguồn

```bash
python -m pip install numpy opencv-python-headless matplotlib tzdata
python -m badminton.experiment val --output lab20_badminton_results
python -m badminton.experiment test --output lab20_badminton_results
python -m badminton.build_notebook
```

Notebook xuất log train từng epoch và từng LR thực tế, `eval_val.json`, kết quả ghép cặp, hình loss và lỗi val, ngưỡng chốt, log test, điểm test và dữ liệu dự đoán từng mẫu. Hình lỗi có biên thật màu xanh, đường khớp màu vàng và quan sát nhiễu màu đỏ. Tệp JSON tham số và CSV dự đoán chi tiết trong ZIP hỗ trợ hậu kiểm. Khi đưa kết quả về fork, lấy các log đúng quy định trong `SUBMISSION.md` và điền báo cáo từ số đã đo.

Đối chiếu thêm hai nội dung sau khi train. Thứ nhất, đường cong loss và ít nhất hai ví dụ val hỗ trợ giả thuyết nào. Thứ hai, thay đổi F1 có đi kèm thay đổi precision hay không. Phạm vi đánh giá là camera tổng hợp. Mức tổng quát hóa trên camera thật cần dữ liệu độc lập.

