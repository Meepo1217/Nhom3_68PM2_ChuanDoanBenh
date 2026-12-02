import sys
from pathlib import Path

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.neighbors import KNeighborsClassifier
from algorithms.base import load_processed_data, train_and_evaluate_pipeline
from hyperparams import MODEL_INIT_PARAMS, MODEL_PARAM_GRIDS

MODEL_NAME = "3_KNN"


def train(data: dict | None = None):
    data = data or load_processed_data()
    return train_and_evaluate_pipeline(
        model_name=MODEL_NAME,
        classifier=KNeighborsClassifier(**MODEL_INIT_PARAMS["knn"]),
        param_grid=MODEL_PARAM_GRIDS["knn"],
        data=data,
    )


if __name__ == "__main__":
    train()