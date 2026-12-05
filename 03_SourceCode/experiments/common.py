"""Thành phần dùng chung cho toàn bộ thực nghiệm Chương 4.

Nguyên tắc chống rò rỉ dữ liệu (K2):
- Mọi tuning, so sánh CV, phân tích hiệu chuẩn đều chỉ dùng tập TRAIN (243 mẫu).
- Tập TEST (61 mẫu) chỉ dùng MỘT lần cho đánh giá cuối và các phép thử độ bền.
- Bộ tiền xử lý nằm trong Pipeline nên được fit lại trong từng fold.
"""

import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

# In tiếng Việt ổn định trên console Windows (cp1258/cp1252)
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.ensemble import RandomForestClassifier, VotingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    top_k_accuracy_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold  # noqa: E402
from sklearn.naive_bayes import BernoulliNB  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

from algorithms.base import build_preprocessor, load_processed_data  # noqa: E402
from hyperparams import GLOBAL_CONFIG, MODEL_INIT_PARAMS, MODEL_PARAM_GRIDS  # noqa: E402

warnings.filterwarnings("ignore")

RANDOM_STATE = GLOBAL_CONFIG["random_state"]
N_JOBS = GLOBAL_CONFIG["n_jobs"]

OUT_DIR = PROJECT_ROOT / "reports" / "chuong4"
FIG_DIR = PROJECT_ROOT / "reports" / "figures" / "chuong4"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Cấu hình thực nghiệm Chương 4 (tách riêng để không ảnh hưởng train_eval.py)
CH4_CONFIG = {
    "inner_cv_splits": GLOBAL_CONFIG["cv_n_splits"],  # CV trong của GridSearchCV (3-fold)
    "outer_cv_splits": 4,       # CV ngoài cho nested CV (lớp ít nhất có 4 mẫu train)
    "outer_cv_repeats": 2,      # lặp 2 lần với cách xáo khác nhau -> 8 fold ngoài
    "mask_ratios": [0.0, 0.2, 0.4, 0.6, 0.8],   # tỷ lệ triệu chứng bị che
    "keep_k_list": [1, 2, 3, 4, 5],              # chỉ giữ lại k triệu chứng
    "noise_k_list": [0, 1, 2, 3],                # thêm k triệu chứng nhiễu ngẫu nhiên
    "robust_repeats": 20,       # số lần lặp ngẫu nhiên cho mỗi mức che
    "scoring": GLOBAL_CONFIG["cv_scoring"],
}

# Tên hiển thị thống nhất trong mọi bảng/hình
MODEL_LABELS = {
    "dummy": "Dummy (đoán lớp phổ biến)",
    "nb": "Bernoulli NB",
    "lr": "Logistic Regression (softmax)",
    "lda": "LDA (shrinkage)",
    "knn": "k-NN",
    "dt": "Decision Tree",
    "rf": "Random Forest",
    "voting": "Soft Voting (NB+LR+RF)",
}
FAMILY = {
    "dummy": "Baseline",
    "nb": "Xác suất",
    "lr": "Tuyến tính",
    "lda": "Tuyến tính/xác suất",
    "knn": "Lân cận",
    "dt": "Cây",
    "rf": "Ensemble cây",
    "voting": "Ensemble hỗn hợp",
}

# LDA không có trong hyperparams.py gốc nên khai báo lưới riêng cho Chương 4
EXTRA_PARAM_GRIDS = {
    "lda": {"classifier__shrinkage": ["auto", 0.1, 0.3, 0.6]},
    "dummy": {"classifier__strategy": ["most_frequent"]},
}


# ------------------------------------------------------------------------------
# Dữ liệu
# ------------------------------------------------------------------------------
def load_data() -> dict:
    data = load_processed_data()
    data["X_train_np"] = data["X_train"].to_numpy()
    data["X_test_np"] = data["X_test"].to_numpy()
    data["n_classes"] = len(data["class_names"])
    return data


# ------------------------------------------------------------------------------
# Mô hình
# ------------------------------------------------------------------------------
def base_classifier(key: str, best_params: dict | None = None):
    """Khởi tạo classifier gốc cho từng họ mô hình."""
    if key == "dummy":
        return DummyClassifier(strategy="most_frequent")
    if key == "nb":
        return BernoulliNB()
    if key == "lr":
        return LogisticRegression(**MODEL_INIT_PARAMS["lr"])
    if key == "lda":
        return LinearDiscriminantAnalysis(solver="lsqr")
    if key == "knn":
        return KNeighborsClassifier(**MODEL_INIT_PARAMS["knn"])
    if key == "dt":
        return DecisionTreeClassifier(**MODEL_INIT_PARAMS["dt"])
    if key == "rf":
        return RandomForestClassifier(**MODEL_INIT_PARAMS["rf"])
    if key == "voting":
        # Thành phần của Voting dùng siêu tham số tốt nhất đã tìm cho NB, LR, RF
        best_params = best_params or {}
        comps = []
        for sub in ("nb", "lr", "rf"):
            clf = base_classifier(sub)
            sub_params = {
                k.replace("classifier__", ""): v
                for k, v in best_params.get(sub, {}).items()
            }
            clf.set_params(**sub_params)
            comps.append((sub, clf))
        return VotingClassifier(estimators=comps, voting="soft")
    raise ValueError(key)


def param_grid(key: str) -> dict:
    return EXTRA_PARAM_GRIDS.get(key) or MODEL_PARAM_GRIDS[key]


def make_pipeline(key: str, feature_cols: list[str], best_params: dict | None = None) -> Pipeline:
    return Pipeline([
        ("preprocessor", build_preprocessor(feature_cols)),
        ("classifier", base_classifier(key, best_params)),
    ])


def make_grid_search(key: str, feature_cols, best_params=None, cv=None) -> GridSearchCV:
    return GridSearchCV(
        estimator=make_pipeline(key, feature_cols, best_params),
        param_grid=param_grid(key),
        cv=cv or StratifiedKFold(
            n_splits=CH4_CONFIG["inner_cv_splits"], shuffle=True, random_state=RANDOM_STATE
        ),
        scoring=CH4_CONFIG["scoring"],
        n_jobs=N_JOBS,
        refit=True,
    )


def tuned_pipeline(key: str, feature_cols, best_params_all: dict) -> Pipeline:
    """Pipeline đã gán siêu tham số tốt nhất (chưa fit)."""
    pipe = make_pipeline(key, feature_cols, best_params_all)
    pipe.set_params(**best_params_all.get(key, {}))
    return pipe


def load_best_params() -> dict:
    path = OUT_DIR / "4_1_best_params.json"
    if not path.exists():
        raise FileNotFoundError(
            "Chưa có 4_1_best_params.json. Hãy chạy exp_41_cv_tuning.py trước."
        )
    raw = json.loads(path.read_text(encoding="utf-8"))
    # weights của Voting được lưu dạng list -> đổi lại tuple
    for params in raw.values():
        for k, v in params.items():
            if isinstance(v, list):
                params[k] = tuple(v)
    return raw


def fit_all_tuned(data: dict, keys: list[str]) -> dict:
    best = load_best_params()
    models = {}
    for key in keys:
        pipe = tuned_pipeline(key, data["feature_cols"], best)
        models[key] = pipe.fit(data["X_train"], data["y_train"])
    return models


# ------------------------------------------------------------------------------
# Độ đo
# ------------------------------------------------------------------------------
def specificity_macro(y_true, y_pred, labels) -> float:
    """Specificity trung bình macro theo one-vs-rest: TN / (TN + FP) (Y11)."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    total = cm.sum()
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    tn = total - tp - fp - fn
    with np.errstate(divide="ignore", invalid="ignore"):
        spec = np.where(tn + fp > 0, tn / (tn + fp), np.nan)
    return float(np.nanmean(spec))


def expected_calibration_error(y_true, proba, n_bins: int = 10) -> float:
    """ECE dựa trên độ tin cậy top-1 (K21)."""
    conf = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == y_true).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def multiclass_brier(y_true, proba, n_classes) -> float:
    onehot = np.eye(n_classes)[y_true]
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


def full_metrics(y_true, proba, n_classes) -> dict:
    """Bộ độ đo đầy đủ cho bài toán 41 lớp (K17, K18, K28, Y11)."""
    labels = np.arange(n_classes)
    y_pred = proba.argmax(axis=1)
    out = {
        "Accuracy (Top-1)": accuracy_score(y_true, y_pred),
        "Top-3 Accuracy": top_k_accuracy_score(y_true, proba, k=3, labels=labels),
        "Top-5 Accuracy": top_k_accuracy_score(y_true, proba, k=5, labels=labels),
        "Macro Precision": precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "Macro Recall (Sensitivity)": recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "Macro Specificity": specificity_macro(y_true, y_pred, labels),
        "Macro F1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "Log Loss": log_loss(y_true, np.clip(proba, 1e-15, 1), labels=labels),
        "Brier (đa lớp)": multiclass_brier(y_true, proba, n_classes),
        "ECE": expected_calibration_error(y_true, proba),
    }
    present = np.unique(y_true)
    try:
        if len(present) == n_classes:
            out["ROC-AUC macro OvR"] = roc_auc_score(
                y_true, proba, multi_class="ovr", average="macro", labels=labels
            )
        else:
            # Khi một số lớp vắng mặt: tính AUC OvR cho các lớp có mặt rồi lấy trung bình
            aucs = [
                roc_auc_score((y_true == c).astype(int), proba[:, c])
                for c in present
                if 0 < (y_true == c).sum() < len(y_true)
            ]
            out["ROC-AUC macro OvR"] = float(np.mean(aucs))
    except ValueError:
        out["ROC-AUC macro OvR"] = np.nan
    return {k: float(v) for k, v in out.items()}


def full_proba(model, X, n_classes) -> np.ndarray:
    """predict_proba đảm bảo đủ 41 cột (phòng khi fold train thiếu lớp)."""
    proba = model.predict_proba(X)
    classes = model.classes_ if hasattr(model, "classes_") else model.named_steps["classifier"].classes_
    if proba.shape[1] == n_classes:
        return proba
    full = np.zeros((proba.shape[0], n_classes))
    full[:, classes] = proba
    return full


# ------------------------------------------------------------------------------
# Kiểm tra độ bền: che triệu chứng / thêm nhiễu (K20)
# ------------------------------------------------------------------------------
def mask_by_ratio(X: np.ndarray, ratio: float, rng: np.random.Generator) -> np.ndarray:
    """Xóa ngẫu nhiên `ratio` phần triệu chứng đang có, luôn giữ ít nhất 1 triệu chứng."""
    Xm = X.copy()
    for i in range(Xm.shape[0]):
        present = np.flatnonzero(Xm[i])
        n_drop = min(int(round(len(present) * ratio)), len(present) - 1)
        if n_drop > 0:
            Xm[i, rng.choice(present, size=n_drop, replace=False)] = 0
    return Xm


def keep_k(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Chỉ giữ lại ngẫu nhiên k triệu chứng (mô phỏng người dùng nhập ít triệu chứng)."""
    Xm = np.zeros_like(X)
    for i in range(X.shape[0]):
        present = np.flatnonzero(X[i])
        keep = rng.choice(present, size=min(k, len(present)), replace=False)
        Xm[i, keep] = 1
    return Xm


def add_noise(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Bật thêm k triệu chứng không thuộc hồ sơ (mô phỏng người dùng khai sai)."""
    Xm = X.copy()
    if k == 0:
        return Xm
    for i in range(Xm.shape[0]):
        absent = np.flatnonzero(Xm[i] == 0)
        Xm[i, rng.choice(absent, size=k, replace=False)] = 1
    return Xm


def to_frame(X: np.ndarray, feature_cols) -> pd.DataFrame:
    return pd.DataFrame(X, columns=feature_cols)


# ------------------------------------------------------------------------------
# Hồ sơ bệnh (dùng cho 4.3, 4.4, K23)
# ------------------------------------------------------------------------------
def disease_profiles(data: dict) -> np.ndarray:
    """Ma trận 41 x 131: triệu chứng nào từng xuất hiện ở bệnh nào (dùng toàn bộ 304 hồ sơ sạch)."""
    X = np.vstack([data["X_train_np"], data["X_test_np"]])
    y = np.concatenate([data["y_train"], data["y_test"]])
    prof = np.zeros((data["n_classes"], X.shape[1]), dtype=int)
    for c in range(data["n_classes"]):
        prof[c] = (X[y == c].sum(axis=0) > 0).astype(int)
    return prof


def profile_jaccard(prof: np.ndarray) -> np.ndarray:
    inter = prof @ prof.T
    size = prof.sum(axis=1)
    union = size[:, None] + size[None, :] - inter
    return inter / np.maximum(union, 1)


# ------------------------------------------------------------------------------
# Tiện ích lưu kết quả
# ------------------------------------------------------------------------------
def save_csv(df: pd.DataFrame, name: str) -> Path:
    path = OUT_DIR / name
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  [lưu] {path.relative_to(PROJECT_ROOT)}")
    return path


def save_fig(fig, name: str) -> Path:
    path = FIG_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  [hình] {path.relative_to(PROJECT_ROOT)}")
    return path


def save_json(obj, name: str) -> Path:
    path = OUT_DIR / name

    def _default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, tuple):
            return list(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_default), encoding="utf-8")
    print(f"  [lưu] {path.relative_to(PROJECT_ROOT)}")
    return path


def clone_fit(pipe, X, y):
    return clone(pipe).fit(X, y)
