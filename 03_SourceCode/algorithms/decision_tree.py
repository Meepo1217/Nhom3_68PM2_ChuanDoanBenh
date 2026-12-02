import sys
from pathlib import Path

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from algorithms.base import REPORTS_DIR, load_processed_data, train_and_evaluate_pipeline
from hyperparams import MODEL_INIT_PARAMS, MODEL_PARAM_GRIDS

MODEL_NAME = "4_DecisionTree"


def train(data: dict | None = None):
    data = data or load_processed_data()
    best_pipe, record = train_and_evaluate_pipeline(
        model_name=MODEL_NAME,
        classifier=DecisionTreeClassifier(**MODEL_INIT_PARAMS["dt"]),
        param_grid=MODEL_PARAM_GRIDS["dt"],
        data=data,
    )

    dt_clf = best_pipe.named_steps["classifier"]
    feature_cols = data["feature_cols"]
    dt_imp = dt_clf.feature_importances_

    df_imp = pd.DataFrame({
        "Trieu_Chung": feature_cols,
        "Feature_Importance": np.round(dt_imp, 6),
        "Ty_Le (%)": np.round(dt_imp * 100, 2),
    }).sort_values(by="Feature_Importance", ascending=False)
    imp_path = REPORTS_DIR / "feature_importance_decision_tree.csv"
    df_imp.to_csv(imp_path, index=False, encoding="utf-8-sig")

    rules_text = export_text(
        dt_clf,
        feature_names=feature_cols,
        class_names=[str(c) for c in data["class_names"]],
        max_depth=50,
    )
    rules_path = REPORTS_DIR / "luat_cay_quyet_dinh.txt"
    rules_path.write_text(rules_text, encoding="utf-8")

    print(
        f"  -> Cấu trúc DT: sâu {dt_clf.get_depth()} tầng | {dt_clf.get_n_leaves()} lá | "
        f"dùng {int(np.sum(dt_imp > 0))}/{len(feature_cols)} triệu chứng"
    )
    print(f"  -> Đã lưu luật cây & MDI tại: {rules_path.name}, {imp_path.name}")
    return best_pipe, record


if __name__ == "__main__":
    train()