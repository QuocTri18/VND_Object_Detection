"""VNDCash v2.0 Core Package - Định nghĩa hằng số dùng chung cho toàn bộ 5 Stack."""

__version__ = "2.0.0"

# 9 mệnh giá hợp lệ theo thứ tự class_id (0 -> 8)
CLASS_NAMES = [
    "1000",
    "2000",
    "5000",
    "10000",
    "20000",
    "50000",
    "100000",
    "200000",
    "500000",
]

# Ánh xạ tên thư mục gốc từ v1 sang class_id của YOLOv11
DENOM_FOLDER_TO_ID = {
    "001000": 0,
    "002000": 1,
    "005000": 2,
    "010000": 3,
    "020000": 4,
    "050000": 5,
    "100000": 6,
    "200000": 7,
    "500000": 8,
}

# Các thư mục ngoại lai từ dataset v1 cần bỏ qua khi gán nhãn tự động
EXCLUDED_FOLDERS = {"000000", "000200", "000500", "multi_note"}

# Ánh xạ class_id sang giá trị số nguyên phục vụ chế độ Máy tính tiền (Cash Counter)
ID_TO_VALUE = {
    0: 1000,
    1: 2000,
    2: 5000,
    3: 10000,
    4: 20000,
    5: 50000,
    6: 100000,
    7: 200000,
    8: 500000,
}
