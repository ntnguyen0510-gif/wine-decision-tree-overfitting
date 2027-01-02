"""Phân loại nguồn gốc rượu vang (load_wine) bằng Decision Tree và phân tích Overfitting."""

from __future__ import annotations

import csv
import json
import platform
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.datasets import load_wine
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

RANDOM_STATE = 42
N_SPLITS = 5
N_REPEATS = 10
OUTPUT_DIR = Path(__file__).parent / "outputs"
SCORING = {"acc": "accuracy", "f1": "f1_macro"}

MAX_DEPTH_VALUES = [1, 2, 3, 4, 5, 6, 8, 10, None]
MIN_SAMPLES_LEAF_VALUES = [1, 2, 3, 4, 5, 8, 10, 15, 20]
MODERATE_CCP_TOL = 0.005


def compute_eda(X: np.ndarray, y: np.ndarray, feature_names: list[str], class_names: list[str]) -> dict:
    """Thống kê EDA cơ bản trên toàn bộ tập dữ liệu (không rò rỉ nhãn khi fit mô hình)."""
    unique, counts = np.unique(y, return_counts=True)
    class_distribution = {class_names[int(u)]: int(c) for u, c in zip(unique, counts)}
    feature_summary = [
        {
            "feature": name,
            "mean": float(np.mean(X[:, i])),
            "std": float(np.std(X[:, i], ddof=1)),
            "min": float(np.min(X[:, i])),
            "max": float(np.max(X[:, i])),
        }
        for i, name in enumerate(feature_names)
    ]
    return {
        "missing_values": int(np.isnan(X).sum()),
        "duplicate_rows": int(X.shape[0] - np.unique(X, axis=0).shape[0]),
        "class_distribution": class_distribution,
        "feature_summary": feature_summary,
    }


def write_eda_csv(feature_summary: list[dict], out_path: Path) -> None:
    fields = ["feature", "mean", "std", "min", "max"]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in feature_summary:
            writer.writerow({k: (f"{row[k]:.4f}" if isinstance(row[k], float) else row[k]) for k in fields})


def plot_eda(X: np.ndarray, eda: dict, feature_names: list[str], out_path: Path) -> None:
    short_names = [n.replace("od280/od315_of_diluted_wines", "od280/od315").replace("nonflavanoid_phenols", "nonflav_phenols") for n in feature_names]
    classes = list(eda["class_distribution"].keys())
    counts = list(eda["class_distribution"].values())
    total = sum(counts)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1, 1.55]})

    bars = ax1.bar(classes, counts, color=["#1f77b4", "#ff7f0e", "#2ca02c"], width=0.58)
    ax1.set_title("Phân bố 3 lớp nguồn gốc rượu vang", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Số mẫu")
    ax1.set_ylim(0, max(counts) * 1.2)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.6)
    for bar, c in zip(bars, counts):
        ax1.text(bar.get_x() + bar.get_width() / 2, c + 1.5, f"{c}\n({c / total * 100:.1f}%)", ha="center", va="bottom", fontsize=9.5)

    corr = np.corrcoef(X, rowvar=False)
    im = ax2.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax2.set_title("Ma trận tương quan giữa 13 đặc trưng hóa học", fontsize=11, fontweight="bold")
    ax2.set_xticks(range(len(short_names)), short_names, rotation=45, ha="right", fontsize=8)
    ax2.set_yticks(range(len(short_names)), short_names, fontsize=8)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_cv(
    clf: DecisionTreeClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv: RepeatedStratifiedKFold,
) -> dict[str, float]:
    """Đánh giá một cấu hình cây bằng Repeated Stratified K-Fold CV (phương sai mẫu ddof=1)."""
    scores = cross_validate(
        clf,
        X_train,
        y_train,
        cv=cv,
        scoring=SCORING,
        return_train_score=True,
    )
    train_acc = scores["train_acc"]
    val_acc = scores["test_acc"]
    train_f1 = scores["train_f1"]
    val_f1 = scores["test_f1"]
    return {
        "train_acc_mean": float(np.mean(train_acc)),
        "cv_acc_mean": float(np.mean(val_acc)),
        "cv_acc_std": float(np.std(val_acc, ddof=1)),
        "cv_acc_var": float(np.var(val_acc, ddof=1)),
        "train_f1_mean": float(np.mean(train_f1)),
        "cv_f1_mean": float(np.mean(val_f1)),
        "cv_f1_std": float(np.std(val_f1, ddof=1)),
        "cv_f1_var": float(np.var(val_f1, ddof=1)),
        "acc_gap": float(np.mean(train_acc) - np.mean(val_acc)),
        "f1_gap": float(np.mean(train_f1) - np.mean(val_f1)),
    }


def fit_and_score_holdout(
    name: str,
    params: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    cv: RepeatedStratifiedKFold,
) -> tuple[DecisionTreeClassifier, dict]:
    clf = DecisionTreeClassifier(random_state=RANDOM_STATE, **params)
    cv_metrics = evaluate_cv(clf, X_train, y_train, cv)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    return clf, {
        "model": name,
        "params": params,
        **cv_metrics,
        "test_acc": float(accuracy_score(y_test, y_pred)),
        "test_f1": float(f1_score(y_test, y_pred, average="macro")),
        "tree_depth": int(clf.get_depth()),
        "n_leaves": int(clf.get_n_leaves()),
        "n_nodes": int(clf.tree_.node_count),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
        "feature_importances": [float(v) for v in clf.feature_importances_],
    }


def plot_hyperparam_survey(
    results: list[dict],
    param_key: str,
    xlabel: str,
    title: str,
    out_path: Path,
) -> None:
    labels = ["None" if r[param_key] is None else str(r[param_key]) for r in results]
    x = np.arange(len(labels))

    train_acc = np.array([r["train_acc_mean"] for r in results])
    cv_acc = np.array([r["cv_acc_mean"] for r in results])
    cv_acc_std = np.array([r["cv_acc_std"] for r in results])
    train_f1 = np.array([r["train_f1_mean"] for r in results])
    cv_f1 = np.array([r["cv_f1_mean"] for r in results])
    cv_f1_std = np.array([r["cv_f1_std"] for r in results])
    cv_acc_var = np.array([r["cv_acc_var"] for r in results])
    cv_f1_var = np.array([r["cv_f1_var"] for r in results])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 7.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})

    ax1.plot(x, train_acc, "o--", color="#1f77b4", label="Train Accuracy")
    ax1.plot(x, cv_acc, "o-", color="#1f77b4", linewidth=2, label="CV Accuracy (±1 std)")
    ax1.fill_between(x, cv_acc - cv_acc_std, cv_acc + cv_acc_std, color="#1f77b4", alpha=0.15)

    ax1.plot(x, train_f1, "s--", color="#ff7f0e", label="Train Macro-F1")
    ax1.plot(x, cv_f1, "s-", color="#ff7f0e", linewidth=2, label="CV Macro-F1 (±1 std)")
    ax1.fill_between(x, cv_f1 - cv_f1_std, cv_f1 + cv_f1_std, color="#ff7f0e", alpha=0.15)

    ax1.set_ylabel("Điểm số")
    ax1.set_ylim(0.45, 1.04)
    ax1.set_title(title, fontsize=12, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="lower right", ncol=2, fontsize=9)

    width = 0.36
    ax2.bar(x - width / 2, cv_acc_var, width, color="#1f77b4", alpha=0.85, label="Var(CV Accuracy)")
    ax2.bar(x + width / 2, cv_f1_var, width, color="#ff7f0e", alpha=0.85, label="Var(CV Macro-F1)")
    ax2.set_ylabel("Phương sai CV")
    ax2.set_xlabel(xlabel)
    ax2.set_ylim(0, max(float(cv_acc_var.max()), float(cv_f1_var.max())) * 1.28)
    ax2.set_xticks(x, labels)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax2.legend(loc="upper center", ncol=2, fontsize=9, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_ccp_and_comparison(
    ccp_results: list[dict],
    moderate_alpha: float,
    se_alpha: float,
    models: list[dict],
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1, 1.25]})

    alphas = [r["ccp_alpha"] for r in ccp_results]
    ax1.plot(alphas, [r["train_f1_mean"] for r in ccp_results], "o--", color="#2ca02c", label="Train Macro-F1")
    ax1.plot(alphas, [r["cv_f1_mean"] for r in ccp_results], "o-", color="#1f77b4", linewidth=2, label="CV Macro-F1")
    ax1.plot(alphas, [r["cv_acc_mean"] for r in ccp_results], "s-", color="#ff7f0e", alpha=0.85, label="CV Accuracy")
    ax1.axvline(moderate_alpha, color="#9467bd", linestyle="--", label=f"Moderate α={moderate_alpha:.4f}")
    ax1.axvline(se_alpha, color="#d62728", linestyle="--", label=f"1-SE α={se_alpha:.4f}")
    ax1.set_title("Khảo sát Cost-Complexity Pruning (ccp_alpha)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("ccp_alpha")
    ax1.set_ylabel("Điểm số")
    ax1.set_ylim(0.5, 1.04)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="lower left", fontsize=8.2)

    short_labels = [m["model"].replace("Post-pruned ", "Post\n") for m in models]
    x = np.arange(len(models))
    w = 0.19
    ax2.bar(x - 1.5 * w, [m["cv_acc_mean"] for m in models], w, label="CV Accuracy")
    ax2.bar(x - 0.5 * w, [m["cv_f1_mean"] for m in models], w, label="CV Macro-F1")
    ax2.bar(x + 0.5 * w, [m["test_acc"] for m in models], w, label="Test Accuracy")
    ax2.bar(x + 1.5 * w, [m["test_f1"] for m in models], w, label="Test Macro-F1")
    ax2.set_title("So sánh cây chưa cắt tỉa vs có cắt tỉa", fontsize=11, fontweight="bold")
    ax2.set_xticks(x, short_labels, fontsize=8.5)
    ax2.set_ylabel("Điểm số")
    ax2.set_ylim(0.80, 1.055)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, fontsize=8)

    for i, m in enumerate(models):
        ax2.text(
            i,
            1.01,
            f"d={m['tree_depth']}, lá={m['n_leaves']}\nVarF1={m['cv_f1_var']:.4f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#333333",
        )

    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_tree_pair(
    unpruned: DecisionTreeClassifier,
    pruned: DecisionTreeClassifier,
    pruned_title: str,
    feature_names: list[str],
    class_names: list[str],
    out_path: Path,
) -> None:
    short_names = [n.replace("od280/od315_of_diluted_wines", "od280/od315") for n in feature_names]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.5))
    plot_tree(
        unpruned,
        feature_names=short_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        fontsize=7,
        ax=ax1,
    )
    ax1.set_title(
        f"Chưa cắt tỉa (depth={unpruned.get_depth()}, lá={unpruned.get_n_leaves()})",
        fontsize=12,
        fontweight="bold",
    )
    plot_tree(
        pruned,
        feature_names=short_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        fontsize=8,
        ax=ax2,
    )
    ax2.set_title(pruned_title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_eval_and_importance(
    cm_models: list[dict],
    importance_model: dict,
    feature_names: list[str],
    class_names: list[str],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.2))
    cm_axes = [axes[0, 0], axes[0, 1], axes[1, 0]]

    for ax, m in zip(cm_axes, cm_models):
        cm = np.array(m["confusion_matrix"])
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(14, int(cm.max())))
        ax.set_title(f"{m['model']} (Test Acc={m['test_acc']:.4f})", fontsize=10.5, fontweight="bold")
        ax.set_xticks(range(len(class_names)), class_names, fontsize=9)
        ax.set_yticks(range(len(class_names)), class_names, fontsize=9)
        ax.set_xlabel("Dự đoán")
        ax.set_ylabel("Thực tế")
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "#222222",
                    fontsize=12,
                    fontweight="bold",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax_imp = axes[1, 1]
    imps = np.array(importance_model["feature_importances"])
    order = np.argsort(imps)
    nonzero_order = [i for i in order if imps[i] > 0]
    labels = [feature_names[i].replace("od280/od315_of_diluted_wines", "od280/od315") for i in nonzero_order]
    vals = imps[nonzero_order]
    bars = ax_imp.barh(labels, vals, color="#2ca02c", alpha=0.88)
    ax_imp.set_title(f"Feature Importance ({importance_model['model']})", fontsize=10.5, fontweight="bold")
    ax_imp.set_xlabel("Mức giảm Gini trung bình")
    ax_imp.set_xlim(0, max(vals) * 1.22)
    ax_imp.grid(True, axis="x", linestyle=":", alpha=0.6)
    for bar, v in zip(bars, vals):
        ax_imp.text(v + 0.008, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_comparison_csv(models: list[dict], out_path: Path) -> None:
    fields = [
        "model",
        "tree_depth",
        "n_leaves",
        "n_nodes",
        "train_acc_mean",
        "cv_acc_mean",
        "cv_acc_var",
        "acc_gap",
        "train_f1_mean",
        "cv_f1_mean",
        "cv_f1_var",
        "f1_gap",
        "test_acc",
        "test_f1",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for m in models:
            writer.writerow(
                {
                    k: (
                        f"{m[k]:.5f}"
                        if k in {"cv_acc_var", "cv_f1_var"}
                        else f"{m[k]:.4f}"
                        if isinstance(m[k], float)
                        else m[k]
                    )
                    for k in fields
                }
            )


def run_experiment(output_dir: Path = OUTPUT_DIR) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"

    wine = load_wine()
    X, y = wine.data, wine.target
    feature_names = list(wine.feature_names)
    class_names = list(wine.target_names)
    eda = compute_eda(X, y, feature_names, class_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
    n_total_folds = N_SPLITS * N_REPEATS

    # 1. Khảo sát max_depth (min_samples_leaf=1)
    depth_results = [
        {
            "max_depth": d,
            **evaluate_cv(
                DecisionTreeClassifier(max_depth=d, min_samples_leaf=1, random_state=RANDOM_STATE),
                X_train,
                y_train,
                cv,
            ),
        }
        for d in MAX_DEPTH_VALUES
    ]

    # 2. Khảo sát min_samples_leaf (max_depth=None)
    leaf_results = [
        {
            "min_samples_leaf": leaf,
            **evaluate_cv(
                DecisionTreeClassifier(max_depth=None, min_samples_leaf=leaf, random_state=RANDOM_STATE),
                X_train,
                y_train,
                cv,
            ),
        }
        for leaf in MIN_SAMPLES_LEAF_VALUES
    ]

    # 3. Grid search pre-pruning (max_depth x min_samples_leaf) trên tập train
    grid_results = []
    for d in MAX_DEPTH_VALUES:
        for leaf in MIN_SAMPLES_LEAF_VALUES:
            metrics = evaluate_cv(
                DecisionTreeClassifier(max_depth=d, min_samples_leaf=leaf, random_state=RANDOM_STATE),
                X_train,
                y_train,
                cv,
            )
            grid_results.append({"max_depth": d, "min_samples_leaf": leaf, **metrics})

    # Ưu tiên CV Macro-F1 cao nhất -> phương sai thấp hơn -> cây đơn giản hơn
    best_pre = max(
        grid_results,
        key=lambda r: (
            round(r["cv_f1_mean"], 6),
            -round(r["cv_f1_var"], 6),
            r["min_samples_leaf"],
            -(r["max_depth"] if r["max_depth"] is not None else 10**6),
        ),
    )

    # 4. Post-pruning (cost-complexity pruning): chọn mức vừa phải (ΔF1 <= 0.005) và mức 1-SE
    base_tree = DecisionTreeClassifier(random_state=RANDOM_STATE).fit(X_train, y_train)
    ccp_path = base_tree.cost_complexity_pruning_path(X_train, y_train)
    ccp_alphas = sorted({float(a) for a in ccp_path.ccp_alphas if a >= 0})

    ccp_results = [
        {
            "ccp_alpha": alpha,
            "n_leaves_full_train": int(
                DecisionTreeClassifier(ccp_alpha=alpha, random_state=RANDOM_STATE).fit(X_train, y_train).get_n_leaves()
            ),
            **evaluate_cv(
                DecisionTreeClassifier(ccp_alpha=alpha, random_state=RANDOM_STATE),
                X_train,
                y_train,
                cv,
            ),
        }
        for alpha in ccp_alphas
    ]
    peak_ccp = max(ccp_results, key=lambda r: r["cv_f1_mean"])
    moderate_post = max(
        (r for r in ccp_results if r["cv_f1_mean"] >= peak_ccp["cv_f1_mean"] - MODERATE_CCP_TOL),
        key=lambda r: r["ccp_alpha"],
    )
    se_threshold = peak_ccp["cv_f1_mean"] - peak_ccp["cv_f1_std"] / np.sqrt(n_total_folds)
    se_post = max(
        (r for r in ccp_results if r["cv_f1_mean"] >= se_threshold),
        key=lambda r: r["ccp_alpha"],
    )

    # 5. So sánh 4 mô hình chính
    unpruned_clf, unpruned_res = fit_and_score_holdout(
        "Unpruned",
        {"max_depth": None, "min_samples_leaf": 1, "ccp_alpha": 0.0},
        X_train,
        y_train,
        X_test,
        y_test,
        cv,
    )
    pre_clf, pre_res = fit_and_score_holdout(
        "Pre-pruned",
        {
            "max_depth": best_pre["max_depth"],
            "min_samples_leaf": best_pre["min_samples_leaf"],
        },
        X_train,
        y_train,
        X_test,
        y_test,
        cv,
    )
    mod_clf, mod_res = fit_and_score_holdout(
        "Post-pruned (moderate)",
        {"ccp_alpha": moderate_post["ccp_alpha"]},
        X_train,
        y_train,
        X_test,
        y_test,
        cv,
    )
    se_clf, se_res = fit_and_score_holdout(
        "Post-pruned (1-SE)",
        {"ccp_alpha": se_post["ccp_alpha"]},
        X_train,
        y_train,
        X_test,
        y_test,
        cv,
    )
    models = [unpruned_res, pre_res, mod_res, se_res]

    # 6. So sánh tiêu chí tách nút gini vs entropy
    criterion_comparison = []
    for crit in ["gini", "entropy"]:
        for label, params in [
            ("Unpruned", {"criterion": crit, "max_depth": None, "min_samples_leaf": 1}),
            (
                "Pre-pruned",
                {
                    "criterion": crit,
                    "max_depth": best_pre["max_depth"],
                    "min_samples_leaf": best_pre["min_samples_leaf"],
                },
            ),
        ]:
            _, res = fit_and_score_holdout(f"{label} ({crit})", params, X_train, y_train, X_test, y_test, cv)
            criterion_comparison.append(res)

    # 7. Vẽ biểu đồ & lưu kết quả
    plot_eda(X, eda, feature_names, output_dir / "00_eda.png")
    plot_hyperparam_survey(
        depth_results,
        "max_depth",
        "max_depth (min_samples_leaf=1)",
        "Ảnh hưởng của max_depth đến Overfitting (5x10 Repeated Stratified CV)",
        output_dir / "01_max_depth.png",
    )
    plot_hyperparam_survey(
        leaf_results,
        "min_samples_leaf",
        "min_samples_leaf (max_depth=None)",
        "Ảnh hưởng của min_samples_leaf đến Overfitting (5x10 Repeated Stratified CV)",
        output_dir / "02_min_samples_leaf.png",
    )
    plot_ccp_and_comparison(
        ccp_results,
        moderate_post["ccp_alpha"],
        se_post["ccp_alpha"],
        models,
        output_dir / "03_ccp_and_comparison.png",
    )
    plot_tree_pair(
        unpruned_clf,
        mod_clf,
        f"Post-pruned moderate (α={moderate_post['ccp_alpha']:.4f}, depth={mod_res['tree_depth']}, lá={mod_res['n_leaves']})",
        feature_names,
        class_names,
        output_dir / "04_trees.png",
    )
    plot_eval_and_importance(
        [unpruned_res, pre_res, se_res],
        pre_res,
        feature_names,
        class_names,
        output_dir / "05_eval_and_importance.png",
    )

    payload = {
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "dataset": {
            "name": "scikit-learn load_wine()",
            "n_samples": int(X.shape[0]),
            "n_features": int(X.shape[1]),
            "n_train": int(X_train.shape[0]),
            "n_test": int(X_test.shape[0]),
            "feature_names": feature_names,
            "class_names": class_names,
            **eda,
        },
        "cv": {
            "method": "RepeatedStratifiedKFold",
            "n_splits": N_SPLITS,
            "n_repeats": N_REPEATS,
            "total_folds": n_total_folds,
            "random_state": RANDOM_STATE,
            "variance_ddof": 1,
        },
        "max_depth_survey": depth_results,
        "min_samples_leaf_survey": leaf_results,
        "ccp_alpha_survey": ccp_results,
        "best_pre_pruned": best_pre,
        "peak_ccp_alpha": peak_ccp,
        "moderate_ccp_tol": MODERATE_CCP_TOL,
        "moderate_post_pruned": moderate_post,
        "ccp_1se_threshold": float(se_threshold),
        "best_post_pruned": se_post,
        "model_comparison": models,
        "criterion_comparison": criterion_comparison,
    }
    (output_dir / "results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_comparison_csv(models, output_dir / "comparison.csv")
    write_eda_csv(eda["feature_summary"], output_dir / "eda_summary.csv")
    return payload


def main() -> None:
    payload = run_experiment()
    print("=== TỔNG HỢP SO SÁNH MÔ HÌNH (5x10 Repeated Stratified CV) ===")
    print(f"{'Model':<24} {'Depth':>5} {'Lá':>4} {'CV Acc':>8} {'VarAcc':>8} {'CV F1':>8} {'VarF1':>8} {'GapAcc':>7} {'TestAcc':>8} {'TestF1':>8}")
    for m in payload["model_comparison"]:
        print(
            f"{m['model']:<24} {m['tree_depth']:>5} {m['n_leaves']:>4} "
            f"{m['cv_acc_mean']:>8.4f} {m['cv_acc_var']:>8.5f} "
            f"{m['cv_f1_mean']:>8.4f} {m['cv_f1_var']:>8.5f} "
            f"{m['acc_gap']:>7.4f} {m['test_acc']:>8.4f} {m['test_f1']:>8.4f}"
        )
    print("\n=== SO SÁNH TIÊU CHÍ TÁCH NÚT (GINI vs ENTROPY) ===")
    for m in payload["criterion_comparison"]:
        print(f"{m['model']:<24} depth={m['tree_depth']} lá={m['n_leaves']} CV F1={m['cv_f1_mean']:.4f} VarF1={m['cv_f1_var']:.5f} TestF1={m['test_f1']:.4f}")
    print(f"\nBest Pre-pruned: max_depth={payload['best_pre_pruned']['max_depth']}, min_samples_leaf={payload['best_pre_pruned']['min_samples_leaf']}")
    print(f"Moderate Post-pruned (ΔF1<={payload['moderate_ccp_tol']}): ccp_alpha={payload['moderate_post_pruned']['ccp_alpha']:.5f}")
    print(f"1-SE Post-pruned (F1>={payload['ccp_1se_threshold']:.4f}): ccp_alpha={payload['best_post_pruned']['ccp_alpha']:.5f}")
    print(f"Saved outputs to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
