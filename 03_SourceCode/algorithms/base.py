import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from hyperparams import GLOBAL_CONFIG

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def load_processed_data() -> dict:
    """Nạp tập Train (243 mẫu), Test (61 mẫu) và danh sách tên bệnh/triệu chứng."""
    X_train = pd.read_csv(PROCESSED_DIR / "features_train_binary.csv")
    X_test = pd.read_csv(PROCESSED_DIR / "features_test_binary.csv")
    y_train = np.load(PROCESSED_DIR / "labels_train_encoded.npy")
    y_test = np.load(PROCESSED_DIR / "labels_test_encoded.npy")
    class_names = np.load(PROCESSED_DIR / "disease_class_names.npy", allow_pickle=True)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "class_names": class_names,
        "feature_cols": X_train.columns.tolist(),
    }


def build_preprocessor(feature_cols: list[str]) -> ColumnTransformer:
    """Bộ tiền xử lý đóng gói trong Pipeline nhằm chống rò rỉ dữ liệu."""
    return ColumnTransformer(
        transformers=[
            (
                "symptom_binary",
                SimpleImputer(strategy="constant", fill_value=0),
                feature_cols,
            )
        ],
        remainder="drop",
    )


def get_cv_strategy() -> StratifiedKFold:
    return StratifiedKFold(
        n_splits=GLOBAL_CONFIG["cv_n_splits"],
        shuffle=True,
        random_state=GLOBAL_CONFIG["random_state"],
    )


def upsert_eval_record(record: dict) -> Path:
    """Cập nhật (hoặc thêm mới) đúng dòng kết quả của mô hình vào bảng so sánh CSV."""
    summary_csv = REPORTS_DIR / "bang_so_sanh_tat_ca_mo_hinh.csv"
    if summary_csv.exists():
        df = pd.read_csv(summary_csv)
        df = df[df["Mo_Hinh"] != record["Mo_Hinh"]]
        df = pd.concat([df, pd.DataFrame([record])], ignore_index=True)
    else:
        df = pd.DataFrame([record])

    df = df.sort_values(
        by=["Test_Macro_F1", "Test_Top3_Acc (%)", "CV_Macro_F1"], ascending=False
    )
    df.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    return summary_csv


def train_and_evaluate_pipeline(
    model_name: str,
    classifier,
    param_grid: dict,
    data: dict | None = None,
    save_to_csv: bool = True,
) -> tuple[Pipeline, dict]:
    """Huấn luyện qua GridSearchCV, đánh giá trên Test, lưu .joblib và cập nhật báo cáo."""
    data = data or load_processed_data()
    pipe = Pipeline([
        ("preprocessor", build_preprocessor(data["feature_cols"])),
        ("classifier", classifier),
    ])

    grid = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        cv=get_cv_strategy(),
        scoring=GLOBAL_CONFIG["cv_scoring"],
        n_jobs=GLOBAL_CONFIG["n_jobs"],
    )
    grid.fit(data["X_train"], data["y_train"])
    best_pipe = grid.best_estimator_

    y_pred = best_pipe.predict(data["X_test"])
    y_proba = best_pipe.predict_proba(data["X_test"])
    sorted_proba = np.sort(y_proba, axis=1)[:, ::-1]

    record = {
        "Mo_Hinh": model_name,
        "Sieu_Tham_So_Toi_Uu": str(grid.best_params_),
        "CV_Macro_F1": round(float(grid.best_score_), 4),
        "Test_Top1_Acc (%)": round(accuracy_score(data["y_test"], y_pred) * 100, 2),
        "Test_Top3_Acc (%)": round(top_k_accuracy_score(data["y_test"], y_proba, k=3) * 100, 2),
        "Test_Macro_F1": round(f1_score(data["y_test"], y_pred, average="macro"), 4),
        "So_Ca_Hang2_Bang_0%": int(np.sum(sorted_proba[:, 1] == 0.0)),
    }

    model_path = MODELS_DIR / f"{model_name}.joblib"
    joblib.dump(best_pipe, model_path)

    if save_to_csv:
        upsert_eval_record(record)

    print(
        f"[{model_name}] Params: {record['Sieu_Tham_So_Toi_Uu']} | "
        f"CV F1: {record['CV_Macro_F1']:.4f} | "
        f"Top-1: {record['Test_Top1_Acc (%)']}% | "
        f"Top-3: {record['Test_Top3_Acc (%)']}% | "
        f"Hạng #2=0%: {record['So_Ca_Hang2_Bang_0%']}"
    )
    return best_pipe, record