# Phân loại nguồn gốc rượu vang bằng Decision Tree và phân tích Overfitting

Đề tài khảo sát hiện tượng **overfitting / underfitting** của mô hình **Decision Tree** trên bộ dữ liệu rượu vang `load_wine()` của `scikit-learn`, so sánh cây chưa cắt tỉa với **pre-pruning** (`max_depth`, `min_samples_leaf`) và **post-pruning** (`ccp_alpha`), đánh giá bằng **Repeated Stratified Cross-Validation**.

## 1. Bộ dữ liệu & Thiết lập thực nghiệm

- **Nguồn dữ liệu:** [`sklearn.datasets.load_wine()`](https://scikit-learn.org/stable/datasets/toy_dataset.html)
- **Quy mô:** `178` mẫu, `13` đặc trưng hóa học, `3` lớp nguồn gốc rượu vang (`class_0`: `59`, `class_1`: `71`, `class_2`: `48`).
- **Chia dữ liệu (chống rò rỉ):** `80%` train (`142` mẫu) / `20%` test (`36` mẫu) theo `stratify=y, random_state=42`.
- **Cross-Validation:** `RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)` (tổng `50` fold) chạy **chỉ trên tập train** để khảo sát và chọn siêu tham số. Phương sai CV là phương sai mẫu (`ddof=1`).
- **Chỉ số đánh giá:** `Accuracy`, `Macro-F1`, phương sai cross-validation (`Var(Acc)`, `Var(F1)`), và khoảng cách overfitting (`GapAcc = Train Acc - CV Acc`).

## 2. Khảo sát `max_depth` (`min_samples_leaf=1`)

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
- Từ `max_depth >= 4`, `Train Acc` tiệm cận `1.0` nhưng `CV F1` giảm nhẹ và phương sai tăng rõ rệt (`0.00250 → 0.00328`).

![Khảo sát max_depth](outputs/01_max_depth.png)

## 3. Khảo sát `min_samples_leaf` (`max_depth=None`)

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

- `min_samples_leaf=3..5` loại bỏ các lá chỉ chứa 1 mẫu (nguồn gốc overfitting trên cây chưa cắt tỉa), kéo `GapAcc` giảm từ `0.0899` xuống còn `0.0596–0.0626` và cải thiện `CV Macro-F1` lên đến `0.9183`.
- Khi `min_samples_leaf >= 8`, cây trở nên quá thô: `CV F1` giảm và phương sai tăng vọt ở mức `8–10`.

![Khảo sát min_samples_leaf](outputs/02_min_samples_leaf.png)

## 4. Khảo sát Cost-Complexity Pruning (`ccp_alpha`) & So sánh mô hình

Chọn siêu tham số hoàn toàn trên tập train bằng `RepeatedStratifiedKFold (5x10)`:
- **Pre-pruned:** chọn `(max_depth, min_samples_leaf)` đạt `CV Macro-F1` cao nhất → `max_depth=3, min_samples_leaf=3`.
- **Post-pruned (ccp):** áp dụng **quy tắc 1-SE** (`CV Macro-F1 >= max_F1 - std / sqrt(50) = 0.9043`) và chọn `ccp_alpha` lớn nhất thỏa điều kiện → `ccp_alpha = 0.07300`.

| Mô hình | Depth | Số lá | Số nút | Train Acc | CV Acc | Var(CV Acc) | CV Macro-F1 | Var(CV F1) | GapAcc | Test Acc | Test Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unpruned** (`depth=None, leaf=1`) | 4 | 8 | 15 | 1.0000 | 0.9101 | 0.00346 | 0.9124 | 0.00328 | 0.0899 | 0.9444 | 0.9457 |
| **Pre-pruned** (`depth=3, leaf=3`) | 3 | 6 | 11 | 0.9775 | **0.9158** | 0.00358 | **0.9183** | 0.00330 | **0.0617** | **0.9444** | **0.9475** |
| **Post-pruned (ccp)** (`α=0.0730`) | 2 | 3 | 5 | 0.9676 | 0.9045 | 0.00399 | 0.9062 | 0.00398 | 0.0632 | 0.8611 | 0.8716 |

> Lưu ý thêm từ `outputs/results.json`: ở mức cắt tỉa vừa phải (`ccp_alpha = 0.01372`), cây giảm từ `8` lá xuống `4` lá mà `CV Macro-F1` vẫn đạt `0.9110` (`Var(F1) = 0.00322`). Khi áp dụng quy tắc 1-SE với `50` fold, `ccp_alpha = 0.07300` cắt mạnh xuống `3` lá và bắt đầu bị **underfitting** trên tập test.

![Khảo sát ccp_alpha và so sánh mô hình](outputs/03_ccp_and_comparison.png)

## 5. Minh họa cấu trúc cây chưa cắt tỉa vs có cắt tỉa

Cây chưa cắt tỉa tạo ra **4 lá chỉ có 1 mẫu** (`samples = 1`) nhằm đạt `Train Acc = 100%`, còn cây cắt tỉa loại bỏ các nhánh nhiễu này.

![So sánh cây quyết định](outputs/04_trees.png)

## 6. Kết luận

- Trên `load_wine()`, **Decision Tree chưa cắt tỉa** đạt `Train Acc = 100%` nhưng chứa nhiều lá đơn mẫu (`samples = 1`), tạo khoảng cách `GapAcc = 0.0899` so với CV.
- **Pre-pruning (`max_depth=3, min_samples_leaf=3`)** là mô hình tốt nhất: cây gọn hơn (`6` lá thay vì `8`), giảm `GapAcc` **~31%** (`0.0899 → 0.0617`), đồng thời đạt `CV Acc = 0.9158`, `CV Macro-F1 = 0.9183` và `Test Macro-F1 = 0.9475`.
- **Cắt tỉa quá tay** (`ccp_alpha = 0.07300`, chỉ còn `3` lá) làm tăng phương sai CV (`0.00398`) và giảm mạnh hiệu năng trên tập test (`0.8611` Accuracy) — minh họa rõ đánh đổi giữa overfitting và underfitting.

## 7. Cấu trúc dự án & Cách chạy

```text
wine-decision-tree-overfitting/
├── main.py              # Script huấn luyện, CV, vẽ biểu đồ, xuất JSON/CSV
├── test_main.py         # Kiểm tra nhanh tính đúng đắn pipeline và tệp đầu ra
├── requirements.txt     # scikit-learn, numpy, matplotlib
└── outputs/
    ├── 01_max_depth.png
    ├── 02_min_samples_leaf.png
    ├── 03_ccp_and_comparison.png
    ├── 04_trees.png
    ├── comparison.csv
    └── results.json
```

```bash
pip install -r requirements.txt
python main.py
python test_main.py
```
