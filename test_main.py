"""Kiểm tra nhanh tính đúng đắn của pipeline và các tệp đầu ra."""

import json
from pathlib import Path

from main import OUTPUT_DIR, run_experiment


def test_pipeline_outputs() -> None:
    results_path = OUTPUT_DIR / "results.json"
    if not results_path.exists():
        run_experiment(OUTPUT_DIR)

    data = json.loads(results_path.read_text(encoding="utf-8"))
    assert data["dataset"]["n_samples"] == 178
    assert data["dataset"]["n_features"] == 13
    assert data["dataset"]["missing_values"] == 0
    assert data["dataset"]["duplicate_rows"] == 0
    assert data["dataset"]["n_train"] + data["dataset"]["n_test"] == 178
    assert len(data["dataset"]["feature_summary"]) == 13
    assert len(data["model_comparison"]) == 4
    assert len(data["criterion_comparison"]) == 4

    by_name = {m["model"]: m for m in data["model_comparison"]}
    unpruned = by_name["Unpruned"]

    for m in data["model_comparison"]:
        assert 0.0 <= m["cv_acc_mean"] <= 1.0
        assert 0.0 <= m["cv_f1_mean"] <= 1.0
        assert m["cv_acc_var"] >= 0.0
        assert m["cv_f1_var"] >= 0.0
        assert 0.0 <= m["test_acc"] <= 1.0
        assert 0.0 <= m["test_f1"] <= 1.0
        assert m["n_leaves"] <= unpruned["n_leaves"]

    for fname in [
        "00_eda.png",
        "01_max_depth.png",
        "02_min_samples_leaf.png",
        "03_ccp_and_comparison.png",
        "04_trees.png",
        "05_eval_and_importance.png",
        "comparison.csv",
        "eda_summary.csv",
        "results.json",
    ]:
        assert (Path(OUTPUT_DIR) / fname).stat().st_size > 0, f"Missing or empty: {fname}"


if __name__ == "__main__":
    test_pipeline_outputs()
    print("All checks passed.")
