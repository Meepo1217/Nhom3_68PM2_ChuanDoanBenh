import sys
from pathlib import Path

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.naive_bayes import BernoulliNB
from algorithms.base import load_processed_data, train_and_evaluate_pipeline
from hyperparams import MODEL_PARAM_GRIDS

MODEL_NAME = "1_BernoulliNB"


def train(data: dict | None = None):
    data = data or load_processed_data()
    return train_and_evaluate_pipeline(
        model_name=MODEL_NAME,
        classifier=BernoulliNB(),
        param_grid=MODEL_PARAM_GRIDS["nb"],
        data=data,
    )


if __name__ == "__main__":
    train()