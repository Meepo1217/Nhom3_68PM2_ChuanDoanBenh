"""
Tệp tập trung toàn bộ siêu tham số cho hệ thống chẩn đoán bệnh (Nhóm 1).
Chỉnh sửa tại đây sẽ tự động áp dụng cho algorithms/*, predict.py và app.py.
"""

# ==============================================================================
# 1. CẤU HÌNH CHUNG CHO HUẤN LUYỆN & KIỂM ĐỊNH CHÉO (CROSS-VALIDATION)
# ==============================================================================
GLOBAL_CONFIG = {
    "random_state": 42,
    "cv_n_splits": 3,
    "cv_scoring": "f1_macro",
    "n_jobs": 1,  # Giữ = 1 để tránh lỗi xung đột đa luồng / DLL trên Windows
}

# ==============================================================================
# 2. SIÊU THAM SỐ CỐ ĐỊNH KHI KHỞI TẠO MÔ HÌNH
# ==============================================================================
MODEL_INIT_PARAMS = {
    "lr": {
        "solver": "lbfgs",
        "max_iter": 1000,
        "random_state": GLOBAL_CONFIG["random_state"],
    },
    "knn": {
        "algorithm": "brute",
        "n_jobs": GLOBAL_CONFIG["n_jobs"],
    },
    "dt": {
        "random_state": GLOBAL_CONFIG["random_state"],
    },
    "rf": {
        "oob_score": True,
        "random_state": GLOBAL_CONFIG["random_state"],
        "n_jobs": GLOBAL_CONFIG["n_jobs"],
    },
}

# ==============================================================================
# 3. LƯỚI TINH CHỈNH SIÊU THAM SỐ (GRIDSEARCHCV) CHO 6 MÔ HÌNH
# ==============================================================================
MODEL_PARAM_GRIDS = {
    # 1. Bernoulli Naive Bayes (giữ sàn alpha >= 0.1 để tránh phạt gắt khi thiếu triệu chứng)
    "nb": {
        "classifier__alpha": [0.1, 0.5, 1.0],
    },
    # 2. Logistic Regression (Softmax)
    "lr": {
        "classifier__C": [0.01, 0.1, 1.0, 5.0, 10.0],
    },
    # 3. k-Nearest Neighbors (cố định cosine cho vector nhị phân thưa)
    "knn": {
        "classifier__n_neighbors": [3, 5, 7],
        "classifier__weights": ["uniform", "distance"],
        "classifier__metric": ["cosine"],
    },
    # 4. Decision Tree
    "dt": {
        "classifier__criterion": ["gini", "entropy"],
        "classifier__max_depth": [15, 25, 35, None],
        "classifier__min_samples_leaf": [1, 2, 3],
        "classifier__ccp_alpha": [0.0, 0.005],
    },
    # 5. Random Forest
    "rf": {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [15, 25, None],
        "classifier__max_features": ["sqrt", "log2"],
        "classifier__min_samples_leaf": [1, 2],
    },
    # 6. Soft Voting Ensemble (thứ tự trọng số: NB, LR, RF)
    "voting": {
        "classifier__weights": [(1, 1, 1), (1, 2, 2), (1, 2, 1)],
    },
}

# ==============================================================================
# 4. SIÊU THAM SỐ TẦNG PHÂN TẦNG 3 MỨC ĐỘ & CHẾ ĐỘ KHÁCH QUAN (predict.py & app.py)
# ==============================================================================
SEVERITY_CALIBRATION_PARAMS = {
    "gamma": 1.0,  # Cường độ hiệu chỉnh (0.0 = tắt hiệu chỉnh hoàn toàn)
    "mild_boost_max_symptoms": 2,   # <= 2 triệu chứng: bật 100% chế độ ưu tiên bệnh nhẹ (nếu triệu chứng nhẹ)
    "objective_min_symptoms": 4,    # >= 4 triệu chứng: tắt đẩy bệnh nhẹ, đánh giá 100% khách quan theo ML
    "mild_weights": {
        "normal": 3.0,   # Ưu tiên Bệnh nhẹ cao nhất khi chỉ có 1-2 triệu chứng nhẹ
        "warning": 1.0,
        "danger": 0.2,
    },
    "severe_weights": {
        "normal": 0.4,
        "warning": 1.2,
        "danger": 3.0,   # Đảo chiều ưu tiên nếu 1-2 triệu chứng đó là dấu hiệu cờ đỏ nặng
    },
    "threshold_tau": 4.5,           # Ngưỡng điểm độ nặng kích hoạt chuyển pha (thang 1-7)
    "slope_beta": 1.4,              # Độ dốc đường cong Sigmoid
    "alpha_symptom": 0.55,          # Tỷ trọng độ nặng triệu chứng vs độ khớp hồ sơ bệnh nặng
    "overlap_zero_penalty": 0.02,   # Phạt bệnh không chứa triệu chứng nào người dùng chọn (khi k < 4)
    "overlap_min_base": 0.15,       # Mức nền khi trùng một phần triệu chứng
    "short_query_temperature": 2.0, # Làm phẳng chênh lệch cực đoan của NB khi mới chọn 1-2 triệu chứng
    "short_query_length_alpha": 1.2,# Bù độ dài hồ sơ để bệnh nhiều triệu chứng (Cảm lạnh) không bị GERD đè khi chỉ nhập 1-2 dấu hiệu nhẹ
}