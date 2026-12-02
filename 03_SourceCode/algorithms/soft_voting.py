import sys
from pathlib import Path

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
from sklearn.base import clone
from sklearn.ensemble import VotingClassifier
from algorithms import logistic_regression, naive_bayes, random_forest
from algorithms.base import MODELS_DIR, load_processed_data, train_and_evaluate_pipeline
from hyperparams import MODEL_PARAM_GRIDS

MODEL_NAME = "6_SoftVoting_NB_LR_RF"


def _load_or_train_component(model_file: str, trainer_module, data: dict):
    path = MODELS_DIR / model_file
    if path.exists():
        pipe = joblib.load(path)
    else:
        print(f"  -> Chưa có {model_file}, tự động huấn luyện trước...")
        pipe, _ = trainer_module.train(data)
    return clone(pipe.named_steps["classifier"])


def train(data: dict | None = None, trained_models: dict | None = None):
    data = data or load_processed_data()
    trained_models = trained_models or {}

    nb_clf = (
        clone(trained_models["nb"].named_steps["classifier"])
        if "nb" in trained_models
        else _load_or_train_component("1_BernoulliNB.joblib", naive_bayes, data)
    )
    lr_clf = (
        clone(trained_models["lr"].named_steps["classifier"])
        if "lr" in trained_models
        else _load_or_train_component("2_LogisticRegression.joblib", logistic_regression, data)
    )
    rf_clf = (
        clone(trained_models["rf"].named_steps["classifier"])
        if "rf" in trained_models
        else _load_or_train_component("5_RandomForest.joblib", random_forest, data)
    )

    for old_file in MODELS_DIR.glob("*SoftVoting*.joblib"):
        if old_file.name != f"{MODEL_NAME}.joblib":
            old_file.unlink()

    voting_clf = VotingClassifier(
        estimators=[("nb", nb_clf), ("lr", lr_clf), ("rf", rf_clf)],
        voting="soft",
    )

    best_pipe, record = train_and_evaluate_pipeline(
        model_name=MODEL_NAME,
        classifier=voting_clf,
        param_grid=MODEL_PARAM_GRIDS["voting"],
        data=data,
    )

    best_path = MODELS_DIR / "best_model.joblib"
    joblib.dump(best_pipe, best_path)
    print(f"  -> Đã cập nhật mô hình mặc định tại: {best_path}")
    return best_pipe, record


if __name__ == "__main__":
    train()