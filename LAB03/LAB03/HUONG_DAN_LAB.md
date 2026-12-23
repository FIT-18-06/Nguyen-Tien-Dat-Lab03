# FIT4112 · LAB03 · Classification · Chương 5 theo đề cương
Đại học Đại Nam · Lê Công Hiếu · Smart Retail

Chuẩn bị 5 phút. Mở từng notebook trong Colab, tải ZIP khi được hỏi. Dùng cùng phiên hoặc tải gói đã cập nhật sang phiên thứ hai. Sửa TODO trong hộp mã và chạy ô ghi tệp. Kiểm tra bằng pytest. Mỗi bài 4 điểm, cấu trúc và kết quả 1 điểm, giải thích 1 điểm.

## Bài 1 · Chọn nút gốc cho cây quyết định · 35 phút

1 biểu thị cao hoặc có, 0 là thấp hoặc không. Response là nhãn. Ví dụ nhóm thuần nhất có entropy 0. Tính xác suất theo tần số, dùng log cơ số 2 và so ba độ lợi. Vì sao có thể chọn hơn một nút gốc?

Cần xuất trong results/ — information_gain.png, decision_tree.png. Xem thêm các bảng và tệp được tạo ở ô ứng dụng.

## Bài 2 · Chọn mô hình phản hồi ưu đãi · 50 phút

Q=(4,4). Ví dụ khoảng cách từ (1,1) đến (1,2) là 1. Dùng thứ tự gốc khi C và F đồng khoảng cách. So K=1,3,5. Đọc F1 validation để chọn mô hình. Nếu bỏ sót khách tốn kém, nên ưu tiên chỉ số nào? Vì sao GaussianNB chỉ là xấp xỉ với Is_Member?

Cần xuất trong results/ — knn_scatter.png, confusion_matrix.png. Xem thêm các bảng và tệp được tạo ở ô ứng dụng.

Nộp bài 10 phút. Tải hai notebook đã lưu, thay đúng tệp trong notebooks/. Đổi submitted thành true trong submission.json. Nộp cả src, results và submission.json tại đúng thư mục. Không đưa mật khẩu vào mã.
