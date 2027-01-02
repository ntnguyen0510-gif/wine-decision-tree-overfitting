# Phân loại nguồn gốc rượu vang bằng Decision Tree và phân tích Overfitting

Đề tài xây dựng mô hình **Decision Tree** phân loại nguồn gốc rượu vang trên bộ dữ liệu `load_wine()` (`scikit-learn`), khảo sát hiện tượng **overfitting / underfitting**, so sánh cây chưa cắt tỉa với **pre-pruning** (`max_depth`, `min_samples_leaf`) và **post-pruning** (`ccp_alpha`), cùng kiểm chứng bổ sung tiêu chí tách nút (`gini` vs `entropy`).

## 1. Cơ sở lý thuyết ngắn gọn

- **Gini impurity** tại nút $t$ với tỉ lệ lớp $p_k$:
  $$G(t) = 1 - \sum_{k=1}^{K} p_k^2$$
- **Entropy** tại nút $t$ (dùng ở phần so sánh bổ sung):
  $$H(t) = -\sum_{k=1}^{K} p_k \log_2 p_k$$
- **Cost-Complexity Pruning (post-pruning):** cắt bỏ các nhánh con để tối thiểu hóa hàm phạt:
  $$R_\alpha(T) = R(T) + \alpha |T|$$
  trong đó $R(T)$ là tổng impurity có trọng số của các lá, $|T|$ là số lá, và $\alpha$ (`ccp_alpha`) điều khiển mức độ phạt độ phức tạp.
- **Stratified Cross-Validation:** giữ nguyên tỉ lệ 3 lớp trong mỗi fold, hạn chế lệch phân bố lớp khi tập dữ liệu nhỏ.
- **Macro-F1 & Phương sai CV:** `Macro-F1` lấy trung bình không trọng số F1 của từng lớp (đánh giá công bằng khi 3 lớp hơi lệch: `59 / 71 / 48`). Phương sai CV (phương sai mẫu `ddof=1`) đo độ ổn định của mô hình giữa các fold.

## 2. Khám phá dữ liệu (EDA) & Thiết lập thực nghiệm

- **Nguồn dữ liệu:** [`sklearn.datasets.load_wine()`](https://scikit-learn.org/stable/datasets/toy_dataset.html)
- **Kiểm tra chất lượng dữ liệu:** `178` mẫu, `13` đặc trưng số liên tục, **`0` giá trị thiếu**, **`0` dòng trùng lặp**.
- **Phân bố lớp:** `class_0`: `59` (`33.1%`), `class_1`: `71` (`39.9%`), `class_2`: `48` (`27.0%`).
- **Nhận xét tương quan:** các cặp `total_phenols`–`flavanoids`–`od280/od315` tương quan dương mạnh; thang đo các đặc trưng rất khác nhau (`nonflavanoid_phenols` `0.13–0.66` so với `proline` `278–1680`), nhưng Decision Tree bất biến với phép co giãn đơn điệu nên không cần chuẩn hóa.
- **Bảng thống kê đầy đủ 13 đặc trưng:** xem [`outputs/eda_summary.csv`](outputs/eda_summary.csv).

![EDA phân bố lớp và tương quan đặc trưng](outputs/00_eda.png)

### Thiết lập chống rò rỉ dữ liệu (leak-free)
- Chia holdout: `80%` train (`142` mẫu) / `20%` test (`36` mẫu) theo `stratify=y, random_state=42`.
- Toàn bộ khảo sát & chọn siêu tham số dùng **`RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)`** (tổng `50` fold) **chỉ trên tập train**; tập test chỉ đánh giá sau cùng.
- Khoảng cách overfitting được đo bằng `GapAcc = Train Acc - CV Acc`.
- **Môi trường tái lập** (ghi nhận trong `outputs/results.json`): Python `3.14.2`, `scikit-learn` `1.10.0`, `numpy` `2.4.1`, `matplotlib` `3.10.8`.

## 3. Khảo sát `max_depth` (`min_samples_leaf=1`)

| `max_depth` | Train Acc | CV Acc | Var(CV Acc) | CV Macro-F1 | Var(CV F1) | GapAcc |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.6685 | 0.6393 | 0.00146 | 0.5023 | 0.00081 | 0.0291 |
| 2 | 0.9391 | 0.8925 | 0.00262 | 0.8960 | 0.00251 | 0.0466 |
| **3** | 0.9944 | **0.9136** | 0.00264 | **0.9161** | **0.00250** | 0.0808 |
| 4 | 0.9991 | 0.9121 | 0.00353 | 0.9144 | 0.00327 | 0.0870 |
| 5 | 0.9996 | 0.9093 | 0.00356 | 0.9114 | 0.00337 | 0.0903 |
| None | 1.0000 | 0.9101 | 0.00346 | 0.9124 | 0.00328 | 0.0899 |

- `max_depth=1` bị **underfitting** nặng (`CV Macro-F1 = 0.5023`).
- `max_depth=3` đạt cân bằng bias–variance tốt nhất (`CV Macro-F1 = 0.9161`, `Var(F1) = 0.00250`).
- Từ `max_depth >= 4`, `Train Acc` tiệm cận `1.0` nhưng `CV F1` giảm nhẹ và phương sai tăng rõ rệt (`0.00250 → 0.00328`). Các mức `max_depth = 6, 8, 10` (đã khảo sát đầy đủ trong `outputs/results.json`) cho kết quả trùng hoàn toàn với `None` vì cây tự dừng ở độ sâu `4`.

![Khảo sát max_depth](outputs/01_max_depth.png)

## 4. Khảo sát `min_samples_leaf` (`max_depth=None`)

| `min_samples_leaf` | Train Acc | CV Acc | Var(CV Acc) | CV Macro-F1 | Var(CV F1) | GapAcc |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 1.0000 | 0.9101 | 0.00346 | 0.9124 | 0.00328 | 0.0899 |
| 2 | 0.9852 | 0.9022 | 0.00350 | 0.9043 | 0.00336 | 0.0830 |
| **3** | 0.9775 | **0.9158** | 0.00358 | **0.9183** | 0.00330 | 0.0617 |
| 4 | 0.9762 | 0.9136 | 0.00351 | 0.9161 | 0.00320 | 0.0626 |
| 5 | 0.9747 | 0.9151 | 0.00348 | 0.9171 | 0.00334 | 0.0596 |
| 8 | 0.9593 | 0.9003 | 0.00510 | 0.9015 | 0.00507 | 0.0590 |
| 10 | 0.9451 | 0.8842 | 0.00423 | 0.8866 | 0.00430 | 0.0609 |
| 15 | 0.9310 | 0.8876 | 0.00326 | 0.8903 | 0.00330 | 0.0434 |
| 20 | 0.9303 | 0.8869 | 0.00328 | 0.8896 | 0.00331 | 0.0434 |

- `min_samples_leaf=3..5` loại bỏ các lá đơn mẫu (`samples=1`), giảm `GapAcc` từ `0.0899` xuống `0.0596–0.0626` và đẩy `CV Macro-F1` lên đỉnh `0.9183`.
- Khi `min_samples_leaf >= 8`, cây quá thô: `CV F1` giảm và phương sai tăng vọt ở mức `8–10`.

![Khảo sát min_samples_leaf](outputs/02_min_samples_leaf.png)

## 5. Khảo sát `ccp_alpha` & So sánh 4 mô hình chính

Quy tắc chọn tham số trên tập train:
- **Pre-pruned:** chọn `(max_depth, min_samples_leaf)` đạt `CV Macro-F1` cao nhất (phá hòa theo phương sai thấp hơn, cây đơn giản hơn) → `max_depth=3, min_samples_leaf=3`.
- **Post-pruned (moderate):** chọn `ccp_alpha` lớn nhất với độ giảm `CV Macro-F1 <= 0.005` so với đỉnh `0.9124` → `ccp_alpha = 0.01372` (`4` lá).
- **Post-pruned (1-SE):** chọn `ccp_alpha` lớn nhất thỏa `CV Macro-F1 >= max_F1 - std / sqrt(50) = 0.9043` → `ccp_alpha = 0.07300` (`3` lá). Lưu ý: các fold của `RepeatedStratifiedKFold` không hoàn toàn độc lập nên `std / sqrt(50)` chặt hơn `std / sqrt(5) = 0.8868`, nhưng cả hai ngưỡng đều chọn cùng `ccp_alpha = 0.07300`. Danh sách ứng viên `ccp_alpha` được trích từ `cost_complexity_pruning_path(X_train, y_train)` (tập test không bao giờ được chạm vào).

| Mô hình | Depth | Số lá | Số nút | Train Acc | CV Acc | Var(CV Acc) | CV Macro-F1 | Var(CV F1) | GapAcc | Test Acc | Test Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unpruned** (`depth=None, leaf=1`) | 4 | 8 | 15 | 1.0000 | 0.9101 | 0.00346 | 0.9124 | 0.00328 | 0.0899 | 0.9444 | 0.9457 |
| **Pre-pruned** (`depth=3, leaf=3`) | 3 | 6 | 11 | 0.9775 | **0.9158** | 0.00358 | **0.9183** | 0.00330 | **0.0617** | **0.9444** | **0.9475** |
| **Post-pruned (moderate)** (`α=0.0137`) | 3 | **4** | 7 | 0.9986 | 0.9087 | **0.00340** | 0.9110 | **0.00322** | 0.0899 | **0.9444** | **0.9475** |
| **Post-pruned (1-SE)** (`α=0.0730`) | 2 | 3 | 5 | 0.9676 | 0.9045 | 0.00399 | 0.9062 | 0.00398 | 0.0632 | 0.8611 | 0.8716 |

![Khảo sát ccp_alpha và so sánh mô hình](outputs/03_ccp_and_comparison.png)

### Minh họa cấu trúc cây chưa cắt tỉa vs Post-pruned moderate
Cây chưa cắt tỉa tạo **4 lá chỉ chứa 1 mẫu** (`samples = 1`, kích thước các lá: `[1, 1, 1, 1, 7, 38, 44, 49]`) để đạt `Train Acc = 100%`. Cắt tỉa vừa phải (`ccp_alpha = 0.01372`) giảm **một nửa số lá (`8 → 4`, kích thước các lá: `[8, 39, 44, 51]`)**, đạt phương sai CV **thấp nhất trong 4 mô hình so sánh** (`VarF1 = 0.00322`), giữ nguyên `Test Acc = 0.9444` và tăng nhẹ `Test Macro-F1` (`0.9457 → 0.9475`). Do trên các fold train nhỏ hơn (`~113` mẫu) `α = 0.01372` chỉ cắt nhẹ (trung bình `6.44` lá so với `6.70` lá của `Unpruned`), khoảng cách `GapAcc` trung bình CV vẫn là `0.0899`.

![So sánh cây chưa cắt tỉa và sau cắt tỉa](outputs/04_trees.png)

## 6. Đánh giá chi tiết từng lớp & Feature Importance

| Mô hình | Lớp | Precision | Recall | F1-score | Support |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Unpruned** | `class_0` | 1.0000 | 0.9167 | 0.9565 | 12 |
| **Unpruned** | `class_1` | 0.8750 | 1.0000 | 0.9333 | 14 |
| **Unpruned** | `class_2` | 1.0000 | 0.9000 | 0.9474 | 10 |
| **Pre-pruned** | `class_0` | 1.0000 | 0.8333 | 0.9091 | 12 |
| **Pre-pruned** | `class_1` | 0.8750 | 1.0000 | 0.9333 | 14 |
| **Pre-pruned** | `class_2` | 1.0000 | 1.0000 | 1.0000 | 10 |
| **Post-pruned (moderate)** | `class_0` | 1.0000 | 0.8333 | 0.9091 | 12 |
| **Post-pruned (moderate)** | `class_1` | 0.8750 | 1.0000 | 0.9333 | 14 |
| **Post-pruned (moderate)** | `class_2` | 1.0000 | 1.0000 | 1.0000 | 10 |
| **Post-pruned (1-SE)** | `class_0` | 0.7692 | 0.8333 | 0.8000 | 12 |
| **Post-pruned (1-SE)** | `class_1` | 0.8462 | 0.7857 | 0.8148 | 14 |
| **Post-pruned (1-SE)** | `class_2` | 1.0000 | 1.0000 | 1.0000 | 10 |

- Trên cây `Pre-pruned`, 3 đặc trưng quyết định gần như toàn bộ mô hình là **`color_intensity` (`0.442`)**, **`flavanoids` (`0.434`)** và **`proline` (`0.118`)**; `malic_acid` chỉ đóng góp `0.007`.
- Khi cắt quá mạnh (`1-SE`, `3` lá), nhánh `proline` bị mất khiến mô hình nhầm qua lại giữa `class_0` và `class_1` (`5` lỗi trên `36` mẫu test).

![Confusion Matrix và Feature Importance](outputs/05_eval_and_importance.png)

## 7. Kiểm chứng bổ sung: `gini` vs `entropy`

| Mô hình | Depth | Số lá | CV Macro-F1 | Var(CV F1) | Test Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Unpruned (gini)` | 4 | 8 | 0.9124 | **0.00328** | 0.9457 |
| `Pre-pruned (gini)` | 3 | 6 | **0.9183** | 0.00330 | 0.9475 |
| `Unpruned (entropy)` | 4 | 8 | 0.9008 | 0.00335 | 0.9710 |
| `Pre-pruned (entropy)` | 3 | 7 | 0.9067 | 0.00358 | 1.0000 |

Trên `50` fold `RepeatedStratifiedKFold`, **`gini` vượt trội hơn `entropy`** (~`+0.0116` F1) và ổn định hơn ở cả hai cấu hình (lưu ý: cặp `(max_depth=3, min_samples_leaf=3)` được tinh chỉnh theo `gini`, chưa tinh chỉnh riêng cho `entropy`). Việc `entropy` tình cờ đạt `0.9710`–`1.0000` trên tập test `36` mẫu minh họa rõ rủi ro của **small-sample variance** — lý do phải chọn mô hình bằng **CV**, không nhìn điểm `test` để chọn.

## 8. Kết luận & Hạn chế

### Kết luận
1. **Cây chưa cắt tỉa (`Unpruned`)** bị overfitting rõ rệt (`Train Acc = 100%`, `GapAcc = 0.0899`, tạo `4` lá `samples=1`).
2. **`Pre-pruned` (`max_depth=3, min_samples_leaf=3`)** là mô hình tổng thể tốt nhất: đạt `CV Acc = 0.9158`, `CV Macro-F1 = 0.9183`, giảm `GapAcc` **~31%** (`0.0899 → 0.0617`) và đạt `Test Macro-F1 = 0.9475`.
3. **`Post-pruned (moderate)` (`ccp_alpha = 0.01372`)** là phương án tối giản tốt nhất trên tập train (`4` lá, phương sai `VarF1 = 0.00322` thấp nhất trong 4 mô hình so sánh), trong khi **`Post-pruned (1-SE)` (`0.07300`)** cắt quá mạnh dẫn đến underfitting (`Test Acc = 0.8611`).

### Hạn chế
- Bộ dữ liệu `load_wine()` nhỏ (`178` mẫu), riêng tập test chỉ có `36` mẫu nên điểm holdout dao động mạnh theo `random_state` (đã khắc phục một phần nhờ `5x10` Repeated Stratified CV).
- Kết quả chỉ xét họ mô hình đơn cây Decision Tree (đúng phạm vi đề tài); trong thực tế có thể mở rộng sang Random Forest / Gradient Boosting để giảm phương sai sâu hơn.

## 9. Cấu trúc dự án & Cách chạy

```text
wine-decision-tree-overfitting/
├── main.py                      # Pipeline đầy đủ: EDA, CV, pruning, ablation, vẽ biểu đồ
├── test_main.py                 # Kiểm tra nhanh tính đúng đắn dữ liệu, metric và tệp đầu ra
├── requirements.txt             # scikit-learn, numpy, matplotlib
└── outputs/
    ├── 00_eda.png
    ├── 01_max_depth.png
    ├── 02_min_samples_leaf.png
    ├── 03_ccp_and_comparison.png
    ├── 04_trees.png
    ├── 05_eval_and_importance.png
    ├── comparison.csv
    ├── eda_summary.csv
    └── results.json
```

```bash
pip install -r requirements.txt
python main.py
python test_main.py
```
