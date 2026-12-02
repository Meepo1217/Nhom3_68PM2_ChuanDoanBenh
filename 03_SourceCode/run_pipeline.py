import argparse
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def run_step(step_name: str, command: list[str]) -> None:
    """Chạy một bước trong Pipeline bằng đúng Python của môi trường ảo hiện tại."""
    print(f"\n{'=' * 72}")
    print(f"[PIPELINE] Bắt đầu: {step_name}")
    print(f"[CMD]      {' '.join(command)}")
    print(f"{'=' * 72}")

    start = time.perf_counter()
    result = subprocess.run(command, cwd=PROJECT_ROOT)
    elapsed = time.perf_counter() - start

    if result.returncode != 0:
        print(f"\n[LỖI] Bước '{step_name}' thất bại (exit code = {result.returncode}). Dừng Pipeline.")
        sys.exit(result.returncode)

    print(f"[OK] Hoàn thành '{step_name}' trong {elapsed:.2f} giây.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Điều phối chạy tự động toàn bộ Pipeline hệ thống chẩn đoán bệnh."
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=["data", "i18n", "severity", "train", "verify"],
        default=["data", "i18n", "severity", "train", "verify"],
        help="Chọn các giai đoạn cần chạy (mặc định chạy đủ 5 giai đoạn theo thứ tự).",
    )
    parser.add_argument(
        "--only-models",
        nargs="+",
        choices=["nb", "lr", "knn", "dt", "rf", "voting"],
        help="Truyền xuống train_eval.py --only nếu chỉ muốn huấn luyện lại một vài mô hình.",
    )
    parser.add_argument(
        "--launch-app",
        action="store_true",
        help="Tự động mở giao diện Streamlit app.py sau khi Pipeline chạy xong.",
    )
    args = parser.parse_args()

    py = sys.executable
    stage_scripts = {
        "data": ("1. Tiền xử lý & tạo ma trận đặc trưng (features.py)", [py, "features.py"]),
        "i18n": ("2. Sinh từ điển song ngữ Việt - Anh (build_i18n.py)", [py, "build_i18n.py"]),
        "severity": ("3. Sinh cấu hình phân tầng 3 mức độ (build_severity_config.py)", [py, "build_severity_config.py"]),
        "train": (
            "4. Huấn luyện & đánh giá mô hình (train_eval.py)",
            [py, "train_eval.py", *(["--only", *args.only_models] if args.only_models else [])],
        ),
        "verify": ("5. Kiểm thử suy luận 3 mức độ (predict.py)", [py, "predict.py"]),
    }

    total_start = time.perf_counter()
    for stage in args.stages:
        step_name, cmd = stage_scripts[stage]
        run_step(step_name, cmd)

    total_elapsed = time.perf_counter() - total_start
    print(f"\n{'#' * 72}")
    print(f"TOÀN BỘ PIPELINE HOÀN TẤT THÀNH CÔNG TRONG {total_elapsed:.2f} GIÂY.")
    print(f"{'#' * 72}")

    if args.launch_app:
        run_step("6. Khởi chạy giao diện Web Demo (app.py)", [py, "-m", "streamlit", "run", "app.py"])


if __name__ == "__main__":
    main()