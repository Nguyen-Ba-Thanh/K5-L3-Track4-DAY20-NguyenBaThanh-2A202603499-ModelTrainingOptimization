# Nguyễn Bá Thanh · Lab N20 · Badminton Vision AI

## 1. Bài toán và dữ liệu

Mô hình phân loại một phép chiếu sân đã khớp có đủ tin cậy để diễn giải thống kê di chuyển theo mét hay cần rà lại. Người dùng là người chơi hoặc huấn luyện viên xem lại trận cầu. Tin nhầm phép chiếu xấu có thể làm sai vị trí và quãng đường, nên dùng **F1** làm chỉ số chính và **precision** của nhãn “phép chiếu tốt” làm chỉ số phụ. Báo thêm recall để đọc tác động của ngưỡng.

Bộ sinh dùng mẫu sân 30 giao điểm và hình học từ [Badminton Vision AI Day18, commit 017aaea](https://github.com/Nguyen-Ba-Thanh/K5-L3-Track4-DAY18-NguyenBaThanh-2A202603499-2DPerceptionVisionApp/commit/017aaea8f7d1aa9e6bc94f9e3e62cd3d76640df6). Toàn bộ ví dụ tạo bằng NumPy và OpenCV, không có ảnh người thật, dữ liệu bên thứ ba hay trọng số pretrained. Phần mã của tác giả từ Lab18 được tái sử dụng nội bộ cho bài tập. So với Lab18, Lab20 bổ sung nhóm camera mới, seed khởi tạo, lịch LR, momentum, so sánh L2 và quy trình test giữ riêng.

| Split | Nhóm camera | Số ví dụ | Số phép khớp hợp lệ |
|---|---|---:|---:|
| Train | 101–120 | 960 | 845 |
| Val | 201–208 | 288 | 254 |
| Test | 301–308 | 288 | Xem dữ liệu [dự đoán test](runs/momentum_s0/test_predictions.csv) |

Các mẫu cùng một nhóm camera luôn ở cùng split. Nhãn dương yêu cầu phép khớp hợp lệ và sai số RMS 30 điểm trên sân ≤ 0,20 m. Phép khớp bị RANSAC từ chối không đưa vào bước học logistic regression và được tính là âm trong phép đo toàn pipeline. Cả ba split dùng cùng một quy tắc nhãn.

## 2. Baseline

Logistic regression nhận bốn đặc trưng của phép chiếu, chuẩn hóa theo train. Mô hình học 301 epoch bằng gradient descent toàn batch với **LR thực tế cố định 0,12**, L2 0,015 và khởi tạo trọng số theo seed. Batch gồm 845 phép khớp train hợp lệ. Tọa độ điểm được sinh ở khung 640 × 360. Kaggle chạy CPU, Python 3.13.18, NumPy 2.1.3 và OpenCV 4.14.0.

`base_s0` đạt F1 **0,91759**, precision **0,85124** trên val, mất khoảng **0,0508 giây** cho một run gồm train, chọn ngưỡng và ghi đầu ra. Thời gian này không gồm sinh dữ liệu hoặc thời gian khởi động Kaggle. Lệnh `python -m badminton.experiment val --output lab20_badminton_results` chạy lại baseline cùng các đối chứng. [LR và loss theo epoch](runs/base_s0/results.csv) · [Số đo val](runs/base_s0/eval_val.json)

## 3. Chẩn đoán

Với `base_s0`, BCE train giảm từ **0,66306** xuống **0,35952**, còn BCE val giảm từ **0,66644** xuống **0,37562**. Đến epoch 150, BCE val đã là 0,38121, sau đó giảm chậm. Hai đường cùng đi xuống, chưa thấy dấu hiệu overfit rõ trong 301 epoch. Cosine kiểm tra liệu giảm LR cuối kỳ có lợi hay chỉ làm chậm phần cải thiện còn lại. Momentum kiểm tra tác động của việc lấy trung bình gradient theo thời gian. L2 mạnh hơn kiểm tra việc giảm phụ thuộc vào những dấu hiệu dễ nhiễu như tỷ lệ inlier.

![Đường cong BCE và learning rate](figures/training_curves.png)

- **201/9, false negative, điểm 0,348.** Quan sát đỏ lệch khỏi góc phải xa. Dù nhãn hình học đạt yêu cầu, mô hình cho điểm dưới ngưỡng 0,39 của baseline.
- **201/25, false positive, điểm 0,827.** Điểm quan sát vẫn đồng thuận khá tốt với phép chiếu vàng, trong khi mép sân lệch sang phải so với đường xanh, rõ hơn ở nửa gần.
- **201/31, false positive, điểm 0,805.** Các quan sát tập trung ở một số phần sân. Đường biên gần theo phép khớp bị lệch dù mô hình chấm điểm cao. Hai false positive minh họa giới hạn của sai số khớp và độ phủ khi điểm quan sát bị lệch có hệ thống.

![Ba lỗi trên val của baseline. Xanh là sân thật, vàng là phép khớp, đỏ là điểm quan sát.](figures/baseline_val_errors.png)

## 4. Thí nghiệm

Giữ nguyên dữ liệu, số epoch và khởi tạo trong từng cặp seed. Mỗi kỹ thuật thay đổi một yếu tố. Dùng cùng quy tắc chọn ngưỡng trên val cho mọi run. Thời gian trong bảng lấy từ `run.json` của từng run, tính bằng giây.

| Run | Thay đổi so với baseline | Giả thuyết kiểm | F1 val | Precision val | Giây | Kết quả cùng seed |
|---|---|---|---:|---:|---:|---|
| base_s0 | GD, LR cố định 0,12 và L2 0,015 | Mốc đối chiếu | 0.91759 | 0.85124 | 0.05080 | Mốc cùng seed |
| base_s1 | GD, LR cố định 0,12 và L2 0,015 | Mốc đối chiếu | 0.91593 | 0.84490 | 0.05081 | Mốc cùng seed |
| base_s2 | GD, LR cố định 0,12 và L2 0,015 | Mốc đối chiếu | 0.91556 | 0.84774 | 0.04941 | Mốc cùng seed |
| cosine_s0 | Cosine 0,12 → 0,012 | Bước học nhỏ cuối kỳ giúp ổn định | 0.91556 | 0.84774 | 0.05340 | ΔF1 -0.00204 |
| cosine_s1 | Cosine 0,12 → 0,012 | Bước học nhỏ cuối kỳ giúp ổn định | 0.91556 | 0.84774 | 0.05265 | ΔF1 -0.00037 |
| cosine_s2 | Cosine 0,12 → 0,012 | Bước học nhỏ cuối kỳ giúp ổn định | 0.91556 | 0.84774 | 0.05657 | ΔF1 +0.00000 |
| momentum_s0 | Momentum 0,85 | Trung bình gradient có thể giúp hội tụ | 0.91759 | 0.85124 | 0.05101 | ΔF1 +0.00000 |
| momentum_s1 | Momentum 0,85 | Trung bình gradient có thể giúp hội tụ | 0.91759 | 0.85124 | 0.04913 | ΔF1 +0.00167 |
| momentum_s2 | Momentum 0,85 | Trung bình gradient có thể giúp hội tụ | 0.91759 | 0.85124 | 0.05166 | ΔF1 +0.00204 |
| l2_s0 | L2 0,015 → 0,10 | Phạt trọng số lớn có thể cải thiện tổng quát | 0.91556 | 0.84774 | 0.05075 | ΔF1 -0.00204 |
| l2_s1 | L2 0,015 → 0,10 | Phạt trọng số lớn có thể cải thiện tổng quát | 0.91556 | 0.84774 | 0.04837 | ΔF1 -0.00037 |
| l2_s2 | L2 0,015 → 0,10 | Phạt trọng số lớn có thể cải thiện tổng quát | 0.91556 | 0.84774 | 0.05832 | ΔF1 +0.00000 |

Cosine và L2 cho F1 thấp hơn baseline ở seed 0 và 1, bằng ở seed 2. Ở seed 0, BCE val cuối với cosine là 0,37987 và với L2 là 0,38224, cao hơn baseline 0,37562. Kết quả phù hợp với khả năng giảm LR cuối hoặc siết L2 làm giảm mức khớp trong ngân sách epoch này. Momentum đạt BCE val 0,37540 ở seed 0 và F1 ổn định hơn qua ba seed. Đây là các quan sát trong một bộ dữ liệu tổng hợp, nên diễn giải cơ chế ở mức giả thuyết.

## 5. So sánh công bằng

Baseline: base
Cấu hình chốt: momentum

| Metric | Δ seed 0 | Δ seed 1 | Δ seed 2 | Δ trung bình | Khoảng min–max |
|---|---:|---:|---:|---:|---|
| F1 | +0,00000 | +0,00167 | +0,00204 | +0,00123 | [0,00000; +0,00204] |
| Precision | +0,00000 | +0,00634 | +0,00350 | +0,00328 | [0,00000; +0,00634] |

Hiệu là momentum trừ baseline trên cùng seed. Cả hai khoảng đều chạm 0. Momentum có xu hướng nhỉnh hơn trên val ở hai seed và hòa ở seed còn lại. Ba cặp seed và mức chênh nhỏ chưa đủ để kết luận cải thiện ổn định. Momentum có F1 trung bình cao nhất trong ba kỹ thuật, nên được chốt theo quy tắc đã định. Ba run momentum có cùng F1 và precision, nên chọn seed 0 theo quy tắc phá hòa. [Hiệu F1](runs/compare_base_vs_momentum_val_f1.json) · [Hiệu precision](runs/compare_base_vs_momentum_val_precision.json)

## 6. Ngưỡng

Quét ngưỡng từ 0,05 đến 0,95 trên val. Chọn F1 cao nhất, phá hòa theo precision cao hơn rồi ngưỡng lớn hơn. Mốc tham chiếu của logistic regression là 0,50.

| Ngưỡng trên val | Precision | Recall | F1 | FP | FN |
|---|---:|---:|---:|---:|---:|
| 0,50 | 0,85153 | 0,94203 | 0,89450 | 34 | 12 |
| **0,39** | **0,85124** | **0,99517** | **0,91759** | **36** | **1** |

Ngưỡng 0,39 giảm bỏ sót phép chiếu tốt nhưng chấp nhận thêm hai phép chiếu xấu trên val. Dùng ngưỡng này để tái lập kết quả lab. Nếu dùng cho tư vấn kỹ thuật thực tế, cần đo mức tin nhầm trên camera thật và cân nhắc ngưỡng theo chi phí của lỗi này. [Ngưỡng chốt](runs/momentum_s0/threshold.json)

![Precision, recall và F1 theo ngưỡng trên val](runs/momentum_s0/threshold.png)

## 7. Test (một lần)

Đo chính thức **1 lần** ngày **04/12/2026 lúc 19:34:00 giờ Việt Nam**, dùng `momentum_s0` và ngưỡng **0,39**. Trên 288 mẫu từ tám nhóm camera mới, F1 **0,92444**, precision **0,86667**, recall **0,99048**, accuracy **0,88194**. Ma trận nhầm lẫn gồm **208 TP, 32 FP, 2 FN và 46 TN**. F1 test cao hơn val khoảng 0,00685. Cả hai tập cùng sinh bằng một quy trình nhưng có nhóm camera khác nhau, nên mức chênh này có thể đến từ thành phần mẫu. [Log lượt test](runs/TEST_LOG.txt) · [Kết quả test](runs/momentum_s0/eval_test.json) · [Từng dự đoán](runs/momentum_s0/test_predictions.csv)

Trong 34 lỗi, ảnh bên dưới minh họa ba false positive. Mẫu 301/7 có các đường khớp trông gần đường thật nhưng vẫn vượt mốc sai số theo mét. Mẫu 301/17 lệch rõ ở biên gần trong khi các quan sát còn lại đồng thuận. Mẫu 301/22 có đường biên gần bị kéo xiên, với điểm số 0,393 sát ngưỡng chốt. Kết quả test được dùng để báo cáo sau khi chốt lựa chọn trên val.

![Ba lỗi test tại các mẫu 301/7, 301/17 và 301/22](figures/final_test_errors.png)

## 8. Hạn chế và bước tiếp

Bộ dữ liệu mô phỏng nhiễu, điểm thiếu và độ trôi hệ thống bằng hình học. Nó chưa bao quát hết chuyển cảnh, rung camera, che vạch và nhiễu từ detector thật. Ba seed chỉ thay đổi khởi tạo trọng số, nên mức dao động này chưa phản ánh việc thay đổi nguồn camera. Lỗi tin nhầm vẫn chiếm 32 trong 34 lỗi test và ảnh hưởng trực tiếp đến cách diễn giải thống kê theo mét. Ưu tiên tiếp theo là thu thập các camera thật độc lập, đánh dấu giao điểm chuẩn và đo precision hoặc tỷ lệ chấp nhận sai theo từng nguồn trước khi cập nhật app Day18.

## 9. Cách chạy lại

Import [notebook Kaggle](notebooks/n20_badminton_kaggle.ipynb), chọn CPU và chạy từ trên xuống. Phần train xuất 12 run, log LR, biểu đồ và so sánh ghép cặp. Cell cuối dùng cấu hình đã chốt trên val để đo test, rồi nén kết quả. [Hướng dẫn Kaggle](BADMINTON_KAGGLE.md)

```bash
python -m pip install numpy==2.1.3 opencv-python-headless matplotlib tzdata
python -m badminton.experiment val --output lab20_badminton_results
python -m badminton.experiment test --output lab20_badminton_results
python -X utf8 verify.py
```

Các lệnh val/test trên dùng để tái lập thí nghiệm trong thư mục mới khi cần. Kết quả chính thức và bằng chứng nộp bài được giữ sẵn trong `runs/`. Log test trong hồ sơ ghi đúng lượt đã dùng để báo cáo.
