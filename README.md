# 🏥 ECG Viewer & AI Analyzer

<p align="left">
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-2.15-FF6F00?style=flat-square&logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/Dataset-PTB--XL-blue?style=flat-square" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" />
</p>

Ứng dụng web hiển thị và phân tích trí tuệ nhân tạo cho tín hiệu ECG dựa trên dataset PTB-XL của PhysioNet.

## 📋 Tính năng nổi bật

- 📈 **Hiển thị đa kênh:** Xem toàn bộ 12 đạo trình hoặc từng kênh riêng lẻ.
- 🚀 **Phân tích AI:** Tích hợp mô hình Deep Learning (CNN) chẩn đoán tự động.
- 🔍 **Bộ lọc thông minh:** Tìm kiếm bản ghi theo độ tuổi, giới tính và mã bệnh.
- 🛠 **Xử lý tín hiệu:** Tự động chuẩn hóa và phân đoạn tín hiệu cho AI.

## 🚀 Cài đặt & Chạy

### Bước 1: Clone hoặc tải dự án

```bash
cd ecg_app
```

### Bước 2: Cài đặt dependencies

```bash
pip install -r requirements.txt
```

### Bước 3: Tải dữ liệu PTB-XL

1. Tải dataset từ [PhysioNet PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/)
2. Copy các file/thư mục sau vào thư mục `data/`:
   - `ptbxl_database.csv`
   - `records100/` (độ phân giải thấp, 100Hz) hoặc
   - `records500/` (độ phân giải cao, 500Hz)

Cấu trúc thư mục sau khi copy:

```
ecg_app/
├── app.py
├── requirements.txt
├── README.md
└── data/
    ├── ptbxl_database.csv
    ├── records100/
    │   ├── 00000/
    │   ├── 01000/
    │   └── ...
    └── records500/  (optional, cho độ phân giải cao)
```

### Bước 4: Chạy ứng dụng

```bash
streamlit run app.py
```

Trình duyệt sẽ tự động mở tại `http://localhost:8501`

### Bước 5: Kích hoạt tính năng AI (Tùy chọn)

Để sử dụng tính năng "Phân tích AI", bạn cần nạp mô hình đã huấn luyện:
1. Sử dụng file `MLECG_optimized.ipynb` chạy trên Google Colab để huấn luyện mô hình.
2. Tải file `best_ecg_model.h5` về.
3. Lưu vào thư mục `models/` và đổi tên thành `ecg_model.h5`.
4. App sẽ tự động xuất hiện nút **"🚀 Chạy phân tích AI"**.

## 🌐 Deploy lên Internet

### Deploy với Streamlit Cloud (Miễn phí)

1. **Push code lên GitHub:**
   ```bash
   git init
   git add .
   git commit -m "Initial commit"
   git remote add origin https://github.com/username/ecg-app.git
   git push -u origin main
   ```

2. **Lưu ý về dữ liệu:**
   - Dataset PTB-XL rất lớn (~2GB)
   - Chỉ upload một số bản ghi mẫu để demo
   - Hoặc sử dụng external storage (S3, GCS)

3. **Truy cập [share.streamlit.io](https://share.streamlit.io/):**
   - Đăng nhập bằng GitHub
   - Chọn "New app" → Chọn repository
   - Deploy!

## 📁 Cấu trúc dự án

```
ecg_app/
├── app.py              # File chính của ứng dụng
├── requirements.txt    # Dependencies
├── README.md          # Tài liệu
├── models/            # Thư mục chứa model AI
│   └── ecg_model.h5   # File model (cần tự thêm)
└── data/              # Thư mục chứa dữ liệu
    ├── .gitkeep
    ├── ptbxl_database.csv
    └── records100/    # hoặc records500
```

## 🔧 Cấu hình

Bạn có thể tùy chỉnh ứng dụng bằng cách chỉnh sửa `app.py`:

- Thay đổi màu sắc biểu đồ
- Thêm các bộ lọc mới
- Tích hợp model AI để phân tích ECG
- Thêm chức năng export PDF

## 📚 Tài liệu tham khảo

- [PTB-XL Dataset](https://physionet.org/content/ptb-xl/1.0.3/)
- [WFDB Python Package](https://wfdb.readthedocs.io/)
- [Streamlit Documentation](https://docs.streamlit.io/)

## 📝 License

MIT License
