import sys
from pathlib import Path

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from algorithms.base import REPORTS_DIR, load_processed_data, train_and_evaluate_pipeline
from hyperparams import MODEL_INIT_PARAMS, MODEL_PARAM_GRIDS

MODEL_NAME = "5_RandomForest"


def train(data: dict | None = None):
    data = data or load_processed_data()
    best_pipe, record = train_and_evaluate_pipeline(
        model_name=MODEL_NAME,
        classifier=RandomForestClassifier(**MODEL_INIT_PARAMS["rf"]),
        param_grid=MODEL_PARAM_GRIDS["rf"],
        data=data,
    )

    rf_clf = best_pipe.named_steps["classifier"]
    feature_cols = data["feature_cols"]
    rf_imp = rf_clf.feature_importances_

    df_imp = pd.DataFrame({
        "Trieu_Chung": feature_cols,
        "Feature_Importance": np.round(rf_imp, 6),
        "Ty_Le (%)": np.round(rf_imp * 100, 2),
    }).sort_values(by="Feature_Importance", ascending=False)
    imp_path = REPORTS_DIR / "feature_importance_random_forest.csv"
    df_imp.to_csv(imp_path, index=False, encoding="utf-8-sig")

    print(
        f"  -> Cấu trúc RF: {rf_clf.n_estimators} cây | OOB Score = {rf_clf.oob_score_ * 100:.2f}% | "
        f"dùng {int(np.sum(rf_imp > 0))}/{len(feature_cols)} triệu chứng"
    )
    print(f"  -> Top 5 triệu chứng (RF): {df_imp.head(5)['Trieu_Chung'].tolist()}")
    return best_pipe, record


if __name__ == "__main__":
    train()