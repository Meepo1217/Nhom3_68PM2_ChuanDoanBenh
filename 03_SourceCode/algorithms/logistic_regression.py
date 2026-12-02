import sys
from pathlib import Path

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from algorithms.base import REPORTS_DIR, load_processed_data, train_and_evaluate_pipeline
from hyperparams import MODEL_INIT_PARAMS, MODEL_PARAM_GRIDS

MODEL_NAME = "2_LogisticRegression"


def train(data: dict | None = None):
    data = data or load_processed_data()
    best_pipe, record = train_and_evaluate_pipeline(
        model_name=MODEL_NAME,
        classifier=LogisticRegression(**MODEL_INIT_PARAMS["lr"]),
        param_grid=MODEL_PARAM_GRIDS["lr"],
        data=data,
    )

    lr_clf = best_pipe.named_steps["classifier"]
    weights_w, bias_b = lr_clf.coef_, lr_clf.intercept_
    feature_cols = data["feature_cols"]
    rows = []
    for idx, dis in enumerate(data["class_names"]):
        top5_idx = np.argsort(weights_w[idx])[::-1][:5]
        top5_str = "; ".join(f"{feature_cols[i]} (+{weights_w[idx, i]:.4f})" for i in top5_idx)
        rows.append({
            "Ma_Benh": idx,
            "Ten_Benh": dis,
            "Diem_Nen_b": round(float(bias_b[idx]), 4),
            "Top_5_Trieu_Chung_Va_Trong_So_w": top5_str,
        })

    out_csv = REPORTS_DIR / "top5_trong_so_logistic_regression.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"  -> Đã xuất bảng trọng số LR tại: {out_csv}")
    return best_pipe, record


if __name__ == "__main__":
    train()