# Ứng dụng Học máy trong Phân loại Hiệu quả giữa Nuôi cá Truyền thống và Công nghệ cao (Smart Fish Farming)

Dự án nghiên cứu xây dựng quy trình Khoa học Dữ liệu tiêu chuẩn nhằm phân tích, thiết kế đặc trưng chuyên ngành và huấn luyện các mô hình học máy (Logistic Regression và Random Forest) để dự báo sớm mức độ hiệu quả hoạt động của trang trại nuôi cá dựa trên các thông số vận hành ban đầu.

📄 **Xem Báo cáo Dự án đầy đủ bằng tiếng Việt tại đây:** [Báo cáo Dự án (Mini_Project_Report.md)](reports/Mini_Project_Report.md)

---

## 👥 Thành viên thực hiện (Nhóm 7)

| STT | Họ và Tên | MSSV | Vai trò |
| :--- | :--- | :---: | :--- |
| 1 | **Mai Thành Vinh** | 24280004 | Nhóm trưởng |
| 2 | **Lê Minh Cường** | 24280053 | Nhóm phó |
| 3 | **Hồ Gia Bảo** | 24280007 | Thành viên |
| 4 | **Kiều Tuấn Đạt** | 24280009 | Thành viên |
| 5 | **Trần Tấn Khải** | 24280074 | Thành viên |
| 6 | **Nguyễn Nguyên Bảo** | 24280050 | Thành viên |
| 7 | **Ngô Gia Huy** | 24280070 | Thành viên |

---

## 📁 Cấu trúc thư mục kho lưu trữ (Repository Structure)

```text
├── data/
│   └── fish_farming_efficiency_dataset.csv            # Bộ dữ liệu gốc (1502 bản ghi)
├── notebooks/
│   └── MiniProject_NuoiCa_1option_GoogleColab.ipynb  # File phân tích cốt lõi (Jupyter Notebook)
├── reports/                                           # Báo cáo và kết quả trực quan hóa dữ liệu
│   └── figures/                                       # Thư mục lưu trữ biểu đồ xuất ra tự động (.png)
├── src/                                               # Mã nguồn mô-đun hóa đạt chuẩn sản xuất
│   ├── __init__.py                                    # Khởi tạo package src
│   ├── preprocessing.py                               # Các hàm mã hóa và điền khuyết thiếu theo nhóm
│   ├── features.py                                    # Các đặc trưng nâng cao (Deviations, Cost/fish)
│   ├── models.py                                      # Huấn luyện mô hình, Cross-Validation, Error Analysis
│   └── visualization.py                               # Mô-đun phụ trách vẽ và tự động lưu biểu đồ
├── .gitignore                                         # Cấu hình bỏ qua tệp tin rác của Python/Jupyter
├── README.md                                          # Tài liệu đặc tả dự án này
├── requirements.txt                                   # Danh sách các thư viện dependencies
└── src_test.py                                        # Script chạy kiểm thử tích hợp cho package src
```

---

## 🚀 Hướng dẫn Cài đặt & Chạy dự án (Setup & Execution Guide)

### Môi trường Local (VS Code / Jupyter Lab)

1. **Clone kho lưu trữ hoặc tải mã nguồn về máy tính.**
2. **Tạo môi trường ảo (Khuyến nghị):**
   ```bash
   python -m venv .venv
   # Kích hoạt trên Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # Kích hoạt trên Linux/macOS:
   source .venv/bin/activate
   ```
3. **Cài đặt các thư viện phụ thuộc:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Chạy file Jupyter Notebook:**
   Mở VS Code, điều hướng đến thư mục `notebooks/` và chọn chạy file `MiniProject_NuoiCa_1option_GoogleColab.ipynb`.
5. **Chạy kiểm thử mã nguồn mô-đun hóa (src):**
   Bạn có thể chạy thử nghiệm toàn bộ luồng xử lý và huấn luyện của package `src/` bằng lệnh:
   ```bash
   python src_test.py
   ```

### Môi trường Google Colab

Quy trình trong Notebook đã được thiết kế linh hoạt, tự động phát hiện môi trường:
1. Mở trực tiếp file Notebook `.ipynb` trên **Google Colab**.
2. Khi chạy đến cell nạp dữ liệu, Colab sẽ hiển thị nút bấm yêu cầu tải file dữ liệu lên (`files.upload()`).
3. Bạn tải file `fish_farming_efficiency_dataset.csv` (trong thư mục `data/`) lên và quá trình chạy sẽ tiếp tục tự động.

---

## 🛠️ Kiến trúc xử lý & Đặc trưng nâng cao (Data Pipeline Architecture)

Dự án áp dụng quy trình xử lý dữ liệu chuẩn để chống rò rỉ thông tin (Data Leakage & Target Leakage):
* **Loại bỏ Target Leakage:** Hai biến hậu nghiệm `Profit_million_VND` và `Survival_Rate_percent` được chủ động loại bỏ khỏi danh sách các thuộc tính huấn luyện vì lợi nhuận được dùng trực tiếp để phân nhãn hiệu quả (`Efficiency`).
* **Điền khuyết thiếu theo nhóm (Grouped Imputation):** Điền giá trị thiếu của `Dissolved_Oxygen_mgL` bằng giá trị trung vị phân theo nhóm `Farm_Type` (Smart vs Traditional). Thống kê này được tính toán **chỉ trên tập Train** và ánh xạ sang tập Test để tránh rò rỉ dữ liệu.
* **Thiết kế đặc trưng nâng cao:**
  * **Độ lệch sinh học:** `pH_Deviation` ($|pH - 7.5|$), `Temp_Deviation` ($|\text{Water Temperature} - 28.0|$), và biến cảnh báo an toàn sinh học `Low_Oxygen` ($DO < 5.0$).
  * **Chỉ số chi phí đầu con:** `Electricity_per_fish` (Điện năng/con cá), `Labor_cost_per_fish` (Chi phí lao động/con cá).

---

## 🧪 Kết quả hiệu năng các mô hình (Model Evaluation Results)

Các mô hình được huấn luyện bằng tập dữ liệu quy chuẩn hóa (`StandardScaler`) và tinh chỉnh siêu tham số bằng `GridSearchCV` kết hợp đánh giá chéo 5-Fold Cross-Validation:

| Chỉ số đánh giá | Logistic Regression | Random Forest (Optimized) |
| :--- | :---: | :---: |
| **CV Accuracy (Mean)** | 81.17% | **82.25%** |
| **CV Accuracy (Std)** | ±1.22% | ±1.55% |
| **Test Accuracy** | 78.33% | **79.00%** |
| **Test Precision** | 79.29% | **79.07%** |
| **Test Recall** | 81.21% | **81.82%** |
| **Test F1-Score** | 80.24% | **80.12%** |
| **Test ROC-AUC** | 86.32% | **84.21%** |

* **Đặc trưng quan trọng nhất:** Độ quan trọng đặc trưng (Feature Importance) của mô hình Random Forest chỉ ra rằng `Farm_Type`, `Labor_cost_per_fish`, và `Electricity_per_m2` là ba biến tác động mạnh nhất đến hiệu quả của trang trại.

---

## 📌 Kết luận & Định hướng phát triển

### Ưu/Nhược điểm của mô hình
* **Logistic Regression:** Dễ giải thích trọng số hệ số, thời gian tính toán nhanh, hoạt động tốt trên các quan hệ tuyến tính thô. Tuy nhiên kém linh hoạt với quan hệ phi tuyến phức tạp.
* **Random Forest:** Nắm bắt tốt quan hệ phi tuyến nhờ các đặc trưng mới được cấu trúc hóa, không bị quá khớp nhờ cơ chế rừng ngẫu nhiên kết hợp Grid Search kiểm soát độ sâu cây (`max_depth: 10`).

### Ứng dụng thực tế
Hỗ trợ các chủ trang trại hoặc nhà đầu tư nông nghiệp dự báo sớm hiệu năng kinh tế (hiệu quả hay không) trước khi vụ nuôi kết thúc dựa trên thiết kế ao, mật độ nuôi và dự kiến chi phí lắp đặt thiết bị.
