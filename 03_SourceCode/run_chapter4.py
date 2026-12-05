"""Chạy toàn bộ thực nghiệm Chương 4 (mục 4.1 -> 4.4) theo đúng thứ tự phụ thuộc.

4.1 phải chạy trước vì nó chốt siêu tham số (reports/chuong4/4_1_best_params.json)
và chọn mô hình; 4.2, 4.3, 4.4 dùng lại kết quả đó.

Ví dụ:
    python run_chapter4.py                 # chạy đủ 4 mục
    python run_chapter4.py --sections 42 44
    python run_chapter4.py --skip-tuning   # dùng lại best_params đã có, bỏ qua GridSearch toàn train
"""

import argparse
import time

from experiments import exp_41_cv_tuning, exp_42_probabilistic, exp_43_feature_importance, exp_44_error_analysis


def main() -> None:
    parser = argparse.ArgumentParser(description="Thực nghiệm Chương 4")
    parser.add_argument("--sections", nargs="+", choices=["41", "42", "43", "44"], default=["41", "42", "43", "44"])
    parser.add_argument("--skip-tuning", action="store_true")
    args = parser.parse_args()

    runners = {
        "41": lambda: exp_41_cv_tuning.main(skip_tuning=args.skip_tuning),
        "42": exp_42_probabilistic.main,
        "43": exp_43_feature_importance.main,
        "44": exp_44_error_analysis.main,
    }
    total = time.perf_counter()
    for sec in args.sections:
        start = time.perf_counter()
        print(f"\n{'=' * 72}\nMỤC 4.{sec[1]}\n{'=' * 72}")
        runners[sec]()
        print(f"[OK] Mục 4.{sec[1]} xong trong {time.perf_counter() - start:.1f}s")
    print(f"\nHoàn tất trong {time.perf_counter() - total:.1f}s. Kết quả: reports/chuong4/, reports/figures/chuong4/")


if __name__ == "__main__":
    main()
