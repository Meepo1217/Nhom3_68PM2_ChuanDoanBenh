import argparse
import pandas as pd

from algorithms import (
    decision_tree,
    knn,
    logistic_regression,
    naive_bayes,
    random_forest,
    soft_voting,
)
from algorithms.base import REPORTS_DIR, load_processed_data

REGISTRY = {
    "nb": naive_bayes,
    "lr": logistic_regression,
    "knn": knn,
    "dt": decision_tree,
    "rf": random_forest,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Điều phối huấn luyện toàn bộ hoặc từng thuật toán phân loại bệnh."
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=[*REGISTRY.keys(), "voting"],
        help="Chỉ chạy các thuật toán được chọn (ví dụ: --only rf voting). Bỏ trống để chạy tất cả.",
    )
    args = parser.parse_args()

    selected = args.only if args.only else [*REGISTRY.keys(), "voting"]
    data = load_processed_data()
    trained_cache = {}

    print(f"=== BẮT ĐẦU HUẤN LUYỆN ({', '.join(selected)}) ===\n")
    for key in selected:
        if key == "voting":
            soft_voting.train(data=data, trained_models=trained_cache)
        else:
            pipe, _ = REGISTRY[key].train(data=data)
            trained_cache[key] = pipe

    summary_csv = REPORTS_DIR / "bang_so_sanh_tat_ca_mo_hinh.csv"
    if summary_csv.exists():
        print("\n=== BẢNG TỔNG HỢP KẾT QUẢ HIỆN TẠI ===")
        df_summary = pd.read_csv(summary_csv)
        print(df_summary.to_string(index=False))


if __name__ == "__main__":
    main()