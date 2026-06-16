# BÁO CÁO DỰ ÁN: ỨNG DỤNG HỌC MÁY TRONG PHÂN LOẠI HIỆU QUẢ HOẠT ĐỘNG TRANG TRẠI NUÔI CÁ

**Nhóm thực hiện:** Nhóm 7
* **Mai Thành Vinh** (MSSV: 24280004) - Trưởng nhóm
* **Lê Minh Cường** (MSSV: 24280053) - Phó nhóm
* **Hồ Gia Bảo** (MSSV: 24280007)
* **Kiều Tuấn Đạt** (MSSV: 24280009)
* **Trần Tấn Khải** (MSSV: 24280074)
* **Nguyễn Nguyên Bảo** (MSSV: 24280050)
* **Ngô Gia Huy** (MSSV: 24280070)

---

## 1. TÓM TẮT ĐỀ TÀI (ABSTRACT)
Nuôi trồng thủy sản công nghệ cao (Smart Fish Farming) đang trở thành xu hướng tất yếu nhằm tối ưu hóa năng suất và giảm thiểu rủi ro môi trường. Dự án này xây dựng một quy trình Khoa học Dữ liệu tiêu chuẩn nhằm phân tích và phân loại mức độ hiệu quả hoạt động (`Efficiency` - Phân loại nhị phân: *Efficient* và *Inefficient*) của 1500 ao nuôi cá dựa trên các thông số môi trường sinh học và chi phí vận hành ban đầu. Thông qua việc làm sạch dữ liệu chống rò rỉ (leak-free grouped imputation), thiết kế đặc trưng chuyên ngành (Feature Engineering), và huấn luyện hai mô hình học máy: **Logistic Regression** và **Random Forest**, tiến trình nghiên cứu đạt được độ chính xác phân loại tối ưu (~79.00% trên tập kiểm thử độc lập). Kết quả thực nghiệm chỉ ra phương thức vận hành trang trại, chi phí nhân công và chi phí điện năng trên mỗi đầu cá là các nhân tố mang tính quyết định đến hiệu năng kinh tế của trang trại.

---

## 2. KHÁM PHÁ VÀ PHÂN TÍCH DỮ LIỆU BAN ĐẦU (EDA)

Bộ dữ liệu nghiên cứu ban đầu bao gồm 1500 dòng quan sát và 12 thuộc tính, mô tả các thông số vận hành của hai hình thức nuôi cá: **Traditional** (Truyền thống) và **Smart** (Công nghệ cao).

### Phân phối dữ liệu
Hình ảnh dưới đây trực quan hóa phân phối của kiểu trang trại (`Farm_Type`) và biến mục tiêu nhãn hiệu quả (`Efficiency`) trong bộ dữ liệu:

![Phân phối trang trại và hiệu quả](figures/farm_type_distribution.png)

* Nhận xét: Bộ dữ liệu có tỷ lệ nhãn hiệu quả (`Efficiency`) tương đối cân bằng (khoảng 55% Inefficient và 45% Efficient), do đó không yêu cầu áp dụng các kỹ thuật cân bằng dữ liệu nhân tạo như SMOTE. Số lượng ao nuôi truyền thống chiếm ưu thế nhẹ so với ao công nghệ cao.

### Thống kê khuyết thiếu dữ liệu
Qua kiểm tra ban đầu, thuộc tính lượng oxy hòa tan (`Dissolved_Oxygen_mgL`) bị khuyết thiếu 8% số lượng quan sát (120 mẫu). Việc xử lý lượng khuyết thiếu này đòi hỏi phương pháp luận sinh học chặt chẽ, tránh rò rỉ thông tin từ tập kiểm thử vào tập huấn luyện.

---

## 3. PHƯƠNG PHÁP LUẬN TIỀN XỬ LÝ & THIẾT KẾ ĐẶC TRƯNG

### 3.1. Điền khuyết thiếu theo nhóm (Grouped Imputation) chống rò rỉ dữ liệu
Giá trị oxy hòa tan trong nước phụ thuộc mật thiết vào loại hình trang trại:
* **Smart Farm**: Trang bị hệ thống sục khí tự động, điều hòa lưu lượng nước liên tục, duy trì mức oxy ổn định và cao hơn.
* **Traditional Farm**: Phụ thuộc vào dòng chảy tự nhiên và sục khí thủ công định kỳ, mức oxy trung bình thường thấp hơn.

Do đó, tiến trình nghiên cứu thiết kế lớp `GroupedImputer`:
1. Phân tách tập dữ liệu thành `Train` và `Test` trước khi điền khuyết.
2. Tính toán giá trị trung vị (median) của `Dissolved_Oxygen_mgL` phân tách theo từng nhóm `Farm_Type` **chỉ dựa trên tập Train**:
   * Nhóm trang trại công nghệ cao (Smart): $\text{Median}_{\text{Smart}} \approx 6.85 \text{ mg/L}$
   * Nhóm trang trại truyền thống (Traditional): $\text{Median}_{\text{Traditional}} \approx 5.76 \text{ mg/L}$
3. Áp dụng các giá trị trung vị này để điền khuyết thiếu độc lập vào tập Train và tập Test tương ứng. Điều này ngăn ngừa hoàn toàn hiện tượng **Data Leakage**.

### 3.2. Loại bỏ rò rỉ mục tiêu (Target Leakage Removal)
Hai thuộc tính `Profit_million_VND` (Lợi nhuận) và `Survival_Rate_percent` (Tỷ lệ sống) đại diện cho kết quả thu hoạch cuối vụ (hậu nghiệm). Vì biến mục tiêu `Efficiency` được định nghĩa trực tiếp từ biên lợi nhuận, việc đưa hai thuộc tính này vào huấn luyện mô hình sẽ dẫn đến hiện tượng **Target Leakage** cực kỳ nghiêm trọng (làm mô hình đạt độ chính xác ảo 100% nhưng hoàn toàn vô dụng trong thực tế dự báo sớm). Tiến trình nghiên cứu chủ động loại bỏ hai thuộc tính này trước khi phân tách dữ liệu.

### 3.3. Thiết kế đặc trưng chuyên ngành (Feature Engineering)
Nhằm cung cấp thêm các ranh giới phi tuyến trực quan giúp mô hình học tập tốt hơn, 3 nhóm đặc trưng mới đã được thiết kế:

1. **Độ lệch sinh học môi trường tối ưu (Biological Deviations):**
   Cá sinh trưởng tốt nhất ở nhiệt độ $28.0^\circ\text{C}$ và độ pH $7.5$. Các biến độ lệch tuyệt đối được tính toán như sau:
   * $\text{pH Deviation} = |\text{pH} - 7.5|$
   * $\text{Temperature Deviation} = |\text{Water Temperature} - 28.0|$
2. **Cảnh báo thiếu Oxy sinh học (Low Oxygen Indicator):**
   Khi lượng oxy hòa tan giảm xuống dưới ngưỡng $5.0 \text{ mg/L}$, cá sẽ rơi vào trạng thái stress sinh học nghiêm trọng do thiếu oxy (hypoxia). Đặc trưng nhị phân được tạo ra:
   * $\text{Low Oxygen Indicator} = 1$ nếu $\text{Dissolved Oxygen} < 5.0 \text{ mg/L}$ (ngược lại bằng $0$).
3. **Chỉ số phân bổ tài nguyên trên đầu cá (Cost Normalization):**
   Để trung hòa sự khác biệt về mật độ nuôi giữa các ao, tổng chi phí điện năng (`Electricity_kWh`) và chi phí lao động (`Labor_Cost_million_VND`) được phân bổ trực tiếp trên mỗi đầu cá trong ao:
   * $\text{Total Fish} = \text{Stocking Density} \times \text{Pond Size}$
   * $\text{Electricity per Fish} = \frac{\text{Electricity Consumption}}{\text{Total Fish}}$
   * $\text{Labor Cost per Fish} = \frac{\text{Labor Cost}}{\text{Total Fish}}$

### Ma trận tương quan đặc trưng
Sau khi tích hợp các đặc trưng mới, ma trận tương quan được biểu diễn dưới đây:

![Ma trận tương quan](figures/correlation_matrix.png)

---

## 4. HUẤN LUYỆN MÔ HÌNH VÀ KẾT QUẢ THỰC NGHIỆM

Các mô hình được huấn luyện trên tập dữ liệu đã chuẩn hóa (`StandardScaler`). Chúng tôi áp dụng **Đánh giá chéo 5-Fold Cross-Validation** trên tập huấn luyện và đánh giá độc lập trên tập kiểm thử (Test Set chiếm 20% dữ liệu gốc).

Mô hình **Random Forest** được tối ưu hóa siêu tham số bằng `GridSearchCV` trên không gian tìm kiếm:
* `n_estimators`: $[100, 200, 300]$
* `max_depth`: $[5, 8, 10]$ (giới hạn độ sâu để chống quá khớp)
* `min_samples_split`: $[2, 5, 10]$
* `min_samples_leaf`: $[1, 2, 4]$

### Bảng so sánh hiệu năng chi tiết giữa các mô hình

| Chỉ số đánh giá | Logistic Regression | Random Forest (Optimized) | Mức độ chênh lệch |
| :--- | :---: | :---: | :---: |
| **CV Accuracy (Mean)** | 81.17% | **82.25%** | +1.08% |
| **CV Accuracy (Std)** | ±1.22% | **±1.55%** | - |
| **Test Accuracy** | 78.33% | **79.00%** | **+0.67%** |
| **Test Precision** | **79.29%** | 79.07% | -0.22% |
| **Test Recall** | 81.21% | **81.82%** | **+0.61%** |
| **Test F1-Score** | **80.24%** | 80.12% | -0.12% |
| **Test ROC-AUC** | **86.32%** | 84.21% | -2.11% |

### Trực quan hóa kết quả đánh giá mô hình
Hai biểu đồ Confusion Matrix và ROC Curve dưới đây thể hiện chi tiết khả năng phân loại thực tế của hai mô hình:

![Confusion Matrix](figures/confusion_matrix.png)

![ROC Curve](figures/roc_curve.png)

* Nhận xét: Mô hình Random Forest tối ưu hóa đạt độ chính xác kiểm thử cao nhất (**79.00%**), cải thiện đáng kể khả năng nhận diện các ao nuôi không hiệu quả nhờ việc khai thác tốt các mối quan hệ phi tuyến từ các đặc trưng mới thiết kế. Logistic Regression duy trì mức AUC cao hơn một chút (**86.32%**), cho thấy phân phối xác suất dự báo của mô hình tuyến tính này rất mượt mà.

---

## 5. ĐỘ QUAN TRỌNG CỦA CÁC ĐẶC TRƯNG (FEATURE IMPORTANCE)

Mô hình Random Forest tối ưu hóa cho phép trích xuất độ quan trọng của các đặc trưng tham gia vào quyết định phân loại:

![Độ quan trọng đặc trưng](figures/feature_importance.png)

### Phân tích nhân tố quyết định:
1. **`Farm_Type` (Loại hình trang trại)**: Là nhân tố quan trọng hàng đầu. Điều này hoàn toàn hợp lý vì hình thức nuôi Smart được thiết kế đồng bộ giúp tăng đáng kể tỷ lệ thành công của ao nuôi so với hình thức Traditional.
2. **`Labor_cost_per_fish`** và **`Electricity_per_m2`**: Đại diện cho hiệu quả quản lý chi phí đầu con. Các trang trại kiểm soát tốt hai chi phí này thường đạt hiệu quả kinh tế vượt trội.
3. **`pH_Deviation`**: Độ lệch pH nước đứng thứ 4 về mức độ ảnh hưởng, cho thấy yếu tố sinh học môi trường nước có tác động trực tiếp cực kỳ lớn đến sức khỏe cá, ảnh hưởng gián tiếp lên hiệu quả trang trại.

---

## 6. PHÂN TÍCH SAI SỐ (ERROR ANALYSIS)

Một bước cải tiến quan trọng trong quy trình nghiên cứu là phân tích đặc điểm của các mẫu bị dự đoán sai trên tập kiểm thử nhằm tìm kiếm cơ hội tối ưu hóa tiếp theo:
* **Tổng số mẫu bị phân loại sai**: 63 / 300 mẫu (chiếm 21.00%).
* **Phân bố sai số theo loại hình trang trại**:
  * Ao nuôi truyền thống (Traditional): 32 mẫu bị sai.
  * Ao nuôi công nghệ cao (Smart): 31 mẫu bị sai.
  => Sai số phân bố đều ở cả hai nhóm trang trại, chứng tỏ mô hình không bị thiên lệch (bias) về riêng một nhóm nào.
* **Đặc điểm sinh học môi trường của các mẫu bị sai**:
  * Nhiệt độ trung bình của các mẫu dự đoán sai: $27.99^\circ\text{C}$ (rất gần mức tối ưu $28^\circ\text{C}$).
  * Độ pH trung bình của các mẫu dự đoán sai: $7.38$ (rất gần mức tối ưu $7.5$).
  * Lượng oxy hòa tan trung bình của các mẫu dự đoán sai: $6.32\text{ mg/L}$ (nằm trong khoảng an toàn từ $5.5 - 6.5\text{ mg/L}$).

### Kết luận phân tích sai số:
Các mẫu bị dự đoán sai hầu hết nằm ở **vùng biên quyết định nhạy cảm** (nơi tất cả các thông số môi trường sinh học đều đạt trạng thái lý tưởng lý thuyết nhưng kết quả kinh tế thực tế lại bị phân loại ngược lại do các yếu tố ngẫu nhiên khác như giá thức ăn biến động hoặc dịch bệnh cục bộ không được ghi nhận trong tập dữ liệu). Đây là giới hạn tự nhiên của bộ dữ liệu hiện tại.

---

## 7. ĐÁNH GIÁ ƯU / NHƯỢC ĐIỂM VÀ TÍNH ỨNG DỤNG THỰC TẾ

### 7.1. Ưu/Nhược điểm của các mô hình
* **Logistic Regression (Mô hình Tuyến tính):**
  * *Ưu điểm:* Cực kỳ dễ giải thích (trọng số hệ số $W$ thể hiện trực tiếp mối quan hệ tăng/giảm của biến đầu vào với tỷ lệ hiệu quả), tốc độ huấn luyện và dự báo tức thời, hoạt động ổn định trên bộ dữ liệu nhỏ.
  * *Nhược điểm:* Giới hạn bởi giả định quan hệ tuyến tính, không tự động nhận diện được các ngưỡng sinh học cực đoan (như oxy thấp hay độ lệch pH lớn) nếu không được thiết kế đặc trưng thủ công.
* **Random Forest (Mô hình Phi tuyến):**
  * *Ưu điểm:* Khả năng nắm bắt tốt các ranh giới phi tuyến phức tạp và các tương tác chéo giữa các đặc trưng (ví dụ: nhiệt độ cao kết hợp oxy thấp), hoạt động ổn định nhờ cơ chế trung bình hóa từ nhiều cây quyết định độc lập, có khả năng tự động xếp hạng độ quan trọng đặc trưng.
  * *Nhược điểm:* Hoạt động như một hộp đen (black-box) khó giải thích hơn mô hình tuyến tính, đòi hỏi chi phí tính toán cao hơn để thực hiện Grid Search tìm tham số tối ưu.

### 7.2. Tính ứng dụng thực tế của dự án
Hệ thống dự báo này có tính ứng dụng thực tiễn rất lớn trong nông nghiệp thông minh:
1. **Hỗ trợ Quyết định Đầu tư**: Giúp người nuôi cá hoặc các tổ chức tín dụng nông nghiệp đánh giá nhanh khả năng sinh lời dự kiến của một thiết kế ao nuôi (kích thước, mật độ thả nuôi dự kiến) và kế hoạch chi phí vận hành (điện năng, nhân công) trước khi bắt đầu vụ nuôi mới.
2. **Cảnh báo Sớm trong Vận hành**: Hệ thống có thể tích hợp trực tiếp vào phần mềm quản lý trang trại thông minh. Khi các thông số pH, Nhiệt độ hoặc Oxy đo được từ cảm biến có sự lệch pha lớn, hệ thống vừa phát cảnh báo sinh học vừa cập nhật xác suất hiệu quả kinh tế sụt giảm, giúp người nuôi đưa ra quyết định sục khí hoặc thay nước kịp thời.

---

## 8. TÀI LIỆU THAM KHẢO (REFERENCES)
1. Scikit-learn: Machine Learning in Python, Pedregosa et al., JMLR 12, pp. 2825-2830, 2011.
2. McKinney, W. (2010). Data Structures for Statistical Computing in Python. Proceedings of the 9th Python in Science Conference.
3. FAO (Food and Agriculture Organization) - Manual on Smart Aquaculture Water Quality Management (2022).
