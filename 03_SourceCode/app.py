from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from hyperparams import SEVERITY_CALIBRATION_PARAMS
from predict import DiseaseDiagnosisPredictor

# 1. Cấu hình trang Web
st.set_page_config(
    page_title="Hệ thống Chẩn đoán Bệnh Sơ bộ - Nhóm 1",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS cho 3 khu vực phân tầng và thẻ bệnh
st.markdown(
    """
    <style>
    .zone-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 10px 16px;
        border-radius: 10px;
        margin-top: 14px;
        margin-bottom: 10px;
    }
    .result-card {
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 12px 16px;
        margin-bottom: 10px;
        background-color: #ffffff;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.05);
    }
    .prob-bar-bg {
        width: 100%;
        background-color: #e2e8f0;
        border-radius: 8px;
        height: 9px;
        margin: 6px 0 8px 0;
        overflow: hidden;
    }
    .prob-bar-fill {
        height: 100%;
        border-radius: 8px;
    }
    .disclaimer-box {
        background-color: #fff7ed;
        border-left: 4px solid #ea580c;
        padding: 10px 14px;
        border-radius: 6px;
        font-size: 0.88rem;
        color: #7c2d12;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

SAMPLE_CASES = {
    "[1 TC nhẹ] Chỉ Ho": ["cough"],
    "[2 TC nhẹ] Ho, Sốt nhẹ": ["cough", "mild_fever"],
    "[6 TC -> Khách quan] Cảm lạnh": [
        "continuous_sneezing", "chills", "cough",
        "runny_nose", "congestion", "throat_irritation",
    ],
    "[7 TC -> Khách quan] Sốt xuất huyết": [
        "high_fever", "skin_rash", "headache", "joint_pain",
        "pain_behind_the_eyes", "nausea", "muscle_pain",
    ],
    "[4 TC -> Khách quan] Nhồi máu cơ tim": [
        "chest_pain", "breathlessness", "sweating", "vomiting",
    ],
    "[6 TC -> Khách quan] Viêm gan nặng": [
        "yellowish_skin", "yellowing_of_eyes", "dark_urine",
        "loss_of_appetite", "abdominal_pain", "fatigue",
    ],
}


@st.cache_resource
def load_predictor() -> DiseaseDiagnosisPredictor:
    return DiseaseDiagnosisPredictor(project_root=PROJECT_ROOT)


@st.cache_resource
def load_model_by_path(model_path_str: str):
    return joblib.load(model_path_str)


@st.cache_data
def load_symptom_prevalence() -> pd.DataFrame:
    """Tính tần suất xuất hiện (0 -> 1) của 131 triệu chứng trên từng bệnh từ tập Train."""
    X_train = pd.read_csv(PROCESSED_DIR / "features_train_binary.csv")
    y_train = np.load(PROCESSED_DIR / "labels_train_encoded.npy")
    class_names = np.load(PROCESSED_DIR / "disease_class_names.npy", allow_pickle=True)

    df_tmp = X_train.copy()
    df_tmp["__disease__"] = [str(class_names[idx]) for idx in y_train]
    return df_tmp.groupby("__disease__").mean()


@st.cache_data
def load_training_reference() -> tuple[pd.DataFrame, np.ndarray]:
    """Nạp 243 hồ sơ huấn luyện để giải thích các ca láng giềng gần nhất của k-NN."""
    X_train_df = pd.read_csv(PROCESSED_DIR / "features_train_binary.csv")
    y_train_arr = np.load(PROCESSED_DIR / "labels_train_encoded.npy")
    return X_train_df, y_train_arr


def get_suggested_symptoms(
    top_diseases_en: list[str],
    already_selected: list[str],
    prevalence_df: pd.DataFrame,
    max_suggestions: int = 5,
) -> list[tuple[str, float]]:
    """Gợi ý triệu chứng chưa chọn nhưng xuất hiện phổ biến ở nhóm bệnh nghi ngờ."""
    valid_diseases = [d for d in top_diseases_en if d in prevalence_df.index]
    if not valid_diseases:
        return []

    sub_df = prevalence_df.loc[valid_diseases]
    scores = sub_df.max(axis=0)
    selected_set = set(already_selected)

    candidates = [
        (sym, float(score))
        for sym, score in scores.items()
        if sym not in selected_set and score >= 0.5
    ]
    candidates.sort(key=lambda item: item[1], reverse=True)
    return candidates[:max_suggestions]


def build_explanation_dataframe(
    model,
    selected_keys: list[str],
    feature_columns: list[str],
    class_names: np.ndarray,
    top1_disease_en: str,
    symptoms_vi: dict,
) -> tuple[str, pd.DataFrame | None]:
    """Trích xuất giải thích mức độ ảnh hưởng của từng triệu chứng đã chọn lên bệnh #1."""
    clf = model.named_steps["classifier"] if hasattr(model, "named_steps") else model
    class_list = [str(c) for c in class_names]
    if top1_disease_en not in class_list:
        return "Không tìm thấy thông tin lớp bệnh để giải thích.", None
    class_idx = class_list.index(top1_disease_en)

    target_clf = clf
    prefix_note = ""
    if hasattr(clf, "named_estimators_"):
        for est in clf.estimators_:
            if hasattr(est, "coef_"):
                target_clf = est
                prefix_note = " (trích xuất từ nhánh Logistic Regression trong tổ hợp Voting)"
                break
        else:
            target_clf = clf.estimators_[0]
            prefix_note = f" (trích xuất từ nhánh {type(target_clf).__name__})"

    rows = []
    if hasattr(target_clf, "coef_"):
        weights = target_clf.coef_[class_idx]
        bias = float(target_clf.intercept_[class_idx])
        for sym in selected_keys:
            if sym in feature_columns:
                w_val = float(weights[feature_columns.index(sym)])
                rows.append({
                    "Triệu chứng": f"{symptoms_vi.get(sym, sym)} ({sym})",
                    "Trọng số w": round(w_val, 4),
                    "Tác động": (
                        "Ủng hộ mạnh"
                        if w_val > 0.3
                        else ("Ủng hộ nhẹ" if w_val > 0 else "Loại trừ")
                    ),
                })
        df_exp = pd.DataFrame(rows).sort_values(by="Trọng số w", ascending=False)
        note = (
            f"Trọng số tuyến tính $w$ của từng triệu chứng với điểm nền "
            f"$b = {bias:.4f}${prefix_note}."
        )
        return note, df_exp

    if hasattr(target_clf, "feature_log_prob_"):
        probs = np.exp(target_clf.feature_log_prob_[class_idx])
        for sym in selected_keys:
            if sym in feature_columns:
                p_val = float(probs[feature_columns.index(sym)]) * 100
                rows.append({
                    "Triệu chứng": f"{symptoms_vi.get(sym, sym)} ({sym})",
                    "Tần suất trong bệnh (%)": round(p_val, 2),
                })
        df_exp = pd.DataFrame(rows).sort_values(
            by="Tần suất trong bệnh (%)", ascending=False
        )
        return (
            f"Xác suất xuất hiện thống kê P(triệu chứng | bệnh) học bởi BernoulliNB{prefix_note}.",
            df_exp,
        )

    if hasattr(target_clf, "kneighbors"):
        X_train_df, y_train_arr = load_training_reference()
        df_input, _, _ = predictor.vectorize_symptoms(selected_keys)
        if hasattr(model, "named_steps") and "preprocessor" in model.named_steps:
            X_vec = model.named_steps["preprocessor"].transform(df_input)
        else:
            X_vec = df_input.to_numpy()

        distances, indices = target_clf.kneighbors(X_vec)
        knn_rows = []
        for rank_nb, (dist, train_idx) in enumerate(
            zip(distances[0], indices[0]), start=1
        ):
            dis_en = str(class_names[y_train_arr[train_idx]])
            dis_vi = predictor.diseases_vi.get(dis_en, dis_en)
            neighbor_row = X_train_df.iloc[train_idx]
            common_syms = [
                symptoms_vi.get(s, s)
                for s in selected_keys
                if neighbor_row.get(s, 0) == 1
            ]
            knn_rows.append({
                "Hạng láng giềng": f"#{rank_nb}",
                "Bệnh án cũ (Tập Train)": f"{dis_vi} ({dis_en})",
                f"Khoảng cách ({target_clf.metric})": round(float(dist), 4),
                "Trùng khớp triệu chứng": (
                    f"{len(common_syms)}/{len(selected_keys)}: " + ", ".join(common_syms)
                ),
            })
        note = (
            f"k-NN tìm **{target_clf.n_neighbors} hồ sơ bệnh án gần nhất** trong 243 ca huấn luyện "
            f"(thước đo `{target_clf.metric}`, trọng số `{target_clf.weights}`)."
        )
        return note, pd.DataFrame(knn_rows)

    if hasattr(target_clf, "tree_"):
        df_input, _, _ = predictor.vectorize_symptoms(selected_keys)
        if hasattr(model, "named_steps") and "preprocessor" in model.named_steps:
            X_vec = model.named_steps["preprocessor"].transform(df_input)
        else:
            X_vec = df_input.to_numpy()

        node_indicator = target_clf.decision_path(X_vec)
        node_ids = node_indicator.indices[
            node_indicator.indptr[0] : node_indicator.indptr[1]
        ]
        tree_struct = target_clf.tree_

        path_rows = []
        for step_idx, node_id in enumerate(node_ids, start=1):
            feat_idx = int(tree_struct.feature[node_id])
            if feat_idx >= 0:
                sym_key = feature_columns[feat_idx]
                sym_vi = symptoms_vi.get(sym_key, sym_key)
                val = float(X_vec[0, feat_idx])
                threshold = float(tree_struct.threshold[node_id])
                branch_dir = (
                    "CÓ (= 1) → Rẽ phải" if val > threshold else "KHÔNG (= 0) → Rẽ trái"
                )
                path_rows.append({
                    "Bước": f"Tầng {step_idx}",
                    "Câu hỏi tại nút": f"Có {sym_vi} ({sym_key}) không?",
                    "Bệnh nhân": branch_dir,
                    "Mẫu Train qua nút": int(tree_struct.n_node_samples[node_id]),
                })
            else:
                n_leaf_samples = int(tree_struct.n_node_samples[node_id])
                impurity = float(tree_struct.impurity[node_id])
                path_rows.append({
                    "Bước": "Nút lá",
                    "Câu hỏi tại nút": f"Chốt phân bổ xác suất (độ tạp chất = {impurity:.4f})",
                    "Bệnh nhân": f"Dừng tại nút #{node_id}",
                    "Mẫu Train qua nút": n_leaf_samples,
                })

        note = (
            f"Đường đi quyết định (**{len(node_ids) - 1} câu hỏi**) từ nút gốc tới nút lá "
            f"trong cây sâu **{target_clf.get_depth()} tầng** ({target_clf.get_n_leaves()} lá, "
            f"tiêu chí `{target_clf.criterion}`){prefix_note}."
        )
        return note, pd.DataFrame(path_rows)

    if hasattr(target_clf, "feature_importances_"):
        importances = target_clf.feature_importances_
        for sym in selected_keys:
            if sym in feature_columns:
                imp = float(importances[feature_columns.index(sym)]) * 100
                rows.append({
                    "Triệu chứng": f"{symptoms_vi.get(sym, sym)} ({sym})",
                    "Độ quan trọng toàn cục (%)": round(imp, 2),
                })
        df_exp = pd.DataFrame(rows).sort_values(
            by="Độ quan trọng toàn cục (%)", ascending=False
        )
        return (
            f"Độ quan trọng đặc trưng (Feature Importance) từ mô hình cây{prefix_note}.",
            df_exp,
        )

    return "Không hỗ trợ bảng giải thích chi tiết cho cấu trúc mô hình này.", None


# Khởi tạo đối tượng suy luận và dữ liệu phụ trợ
predictor = load_predictor()
prevalence_df = load_symptom_prevalence()

symptom_options = predictor.get_symptom_options()
key_to_display = {opt["key"]: opt["display"] for opt in symptom_options}
all_symptom_keys = [opt["key"] for opt in symptom_options]

if "selected_symptoms" not in st.session_state:
    st.session_state["selected_symptoms"] = []


def set_sample_case(symptom_list: list[str]) -> None:
    st.session_state["selected_symptoms"] = [
        s for s in symptom_list if s in all_symptom_keys
    ]


def add_single_symptom(symptom_key: str) -> None:
    if symptom_key not in st.session_state["selected_symptoms"]:
        st.session_state["selected_symptoms"] = (
            st.session_state["selected_symptoms"] + [symptom_key]
        )


def clear_all_symptoms() -> None:
    st.session_state["selected_symptoms"] = []


# ==============================================================================
# THANH BÊN (SIDEBAR)
# ==============================================================================
with st.sidebar:
    st.header("Cấu hình hệ thống")

    available_model_files = sorted(MODELS_DIR.glob("*.joblib"))
    if available_model_files:
        model_names = [p.name for p in available_model_files]
        default_idx = (
            model_names.index("best_model.joblib")
            if "best_model.joblib" in model_names
            else 0
        )
        chosen_file = st.selectbox(
            "Chọn tệp mô hình suy luận:",
            options=model_names,
            index=default_idx,
            help="Chuyển đổi trực tiếp giữa các mô hình đã đóng gói để so sánh kết quả.",
        )
        predictor.model = load_model_by_path(str(MODELS_DIR / chosen_file))
        st.caption(f"Kiến trúc lõi: **{predictor.get_model_summary()}**")
    else:
        st.error(
            "Chưa tìm thấy tệp `.joblib` trong thư mục `models/`. Hãy chạy `python train_eval.py` trước."
        )

    top_per_group = st.slider(
        "Số bệnh hiển thị mỗi khu:", min_value=1, max_value=5, value=3
    )

    st.divider()
    st.subheader("Nạp nhanh ca bệnh mẫu")
    for case_label, case_symptoms in SAMPLE_CASES.items():
        st.button(
            case_label,
            use_container_width=True,
            on_click=set_sample_case,
            args=(case_symptoms,),
        )

    st.divider()
    default_sev = SEVERITY_CALIBRATION_PARAMS
    with st.expander("Siêu tham số phân tầng & Khách quan", expanded=False):
        gamma_val = st.slider(
            "Cường độ hiệu chỉnh (γ — 0 = tắt):",
            min_value=0.0,
            max_value=2.5,
            value=float(default_sev["gamma"]),
            step=0.1,
        )
        mild_max_k = st.slider(
            "Số triệu chứng tối đa đẩy Bệnh nhẹ:",
            min_value=1,
            max_value=3,
            value=int(default_sev["mild_boost_max_symptoms"]),
        )
        objective_min_k = st.slider(
            "Số triệu chứng bắt đầu khách quan hoàn toàn:",
            min_value=3,
            max_value=6,
            value=int(default_sev["objective_min_symptoms"]),
        )
        st.caption("Ưu tiên khi có 1–2 triệu chứng nhẹ:")
        mild_normal = st.slider(
            "Ưu tiên Bệnh nhẹ", 1.0, 5.0, float(default_sev["mild_weights"]["normal"]), 0.2
        )
        mild_warning = st.slider(
            "Ưu tiên Bệnh cảnh báo", 0.5, 2.5, float(default_sev["mild_weights"]["warning"]), 0.1
        )
        mild_danger = st.slider(
            "Ưu tiên Bệnh nguy hiểm", 0.05, 1.0, float(default_sev["mild_weights"]["danger"]), 0.05
        )
        len_alpha_val = st.slider(
            "Bù độ dài hồ sơ bệnh (tránh GERD đè Cảm lạnh):",
            0.0,
            2.0,
            float(default_sev["short_query_length_alpha"]),
            0.1,
        )
        tau_val = st.slider(
            "Ngưỡng độ nặng triệu chứng (τ)",
            2.5,
            6.0,
            float(default_sev["threshold_tau"]),
            0.1,
        )

    calibration_params = {
        "gamma": gamma_val,
        "mild_boost_max_symptoms": mild_max_k,
        "objective_min_symptoms": max(objective_min_k, mild_max_k + 1),
        "mild_weights": {
            "normal": mild_normal,
            "warning": mild_warning,
            "danger": mild_danger,
        },
        "severe_weights": default_sev["severe_weights"],
        "threshold_tau": tau_val,
        "slope_beta": float(default_sev["slope_beta"]),
        "alpha_symptom": float(default_sev["alpha_symptom"]),
        "overlap_zero_penalty": float(default_sev["overlap_zero_penalty"]),
        "overlap_min_base": float(default_sev["overlap_min_base"]),
        "short_query_temperature": float(default_sev["short_query_temperature"]),
        "short_query_length_alpha": len_alpha_val,
    }

    st.divider()
    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>Lưu ý y khoa:</strong> Hệ thống chỉ phục vụ mục đích học thuật và sàng lọc tham khảo sơ bộ từ tập dữ liệu 41 bệnh (131 triệu chứng), <strong>không thay thế</strong> chẩn đoán của bác sĩ chuyên khoa.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# NỘI DUNG CHÍNH
# ==============================================================================
st.title("Hệ thống Hỗ trợ Chẩn đoán Bệnh Sơ bộ")
st.caption(
    "Đồ án Học máy (Nhom1_26CNTT_PhanDoanBenh) • Dữ liệu 131 triệu chứng – 41 nhóm bệnh • Phân chia 3 khu: Bệnh nhẹ / Cảnh báo / Nguy hiểm"
)

col_left, col_right = st.columns([0.95, 1.45], gap="large")

# --- CỘT TRÁI: NHẬP TRIỆU CHỨNG & TRỢ LÝ GỢI Ý ---
with col_left:
    st.subheader("1. Chọn triệu chứng gặp phải")

    selected_keys = st.multiselect(
        label="Tìm kiếm theo tiếng Việt hoặc mã tiếng Anh:",
        options=all_symptom_keys,
        key="selected_symptoms",
        format_func=lambda k: key_to_display.get(k, k),
        placeholder="Ví dụ: Ho, Sốt nhẹ, Đau tức ngực, Phát ban...",
    )

    btn_col1, btn_col2 = st.columns([1, 1])
    with btn_col1:
        st.metric("Số triệu chứng đã chọn", f"{len(selected_keys)} / {len(all_symptom_keys)}")
    with btn_col2:
        st.write("")
        st.button(
            "Xóa toàn bộ lựa chọn",
            use_container_width=True,
            on_click=clear_all_symptoms,
            disabled=len(selected_keys) == 0,
        )

    prediction_result = None
    if selected_keys:
        prediction_result = predictor.predict_top_k(
            selected_keys,
            top_k=3,
            top_per_group=top_per_group,
            calibration_params=calibration_params,
        )

    st.divider()
    st.subheader("2. Trợ lý hỏi thêm triệu chứng")
    if prediction_result and prediction_result["status"] == "success":
        top_diseases_en = [item["disease_en"] for item in prediction_result["predictions"]]
        suggestions = get_suggested_symptoms(
            top_diseases_en=top_diseases_en,
            already_selected=selected_keys,
            prevalence_df=prevalence_df,
            max_suggestions=5,
        )
        if suggestions:
            st.write(
                "Để đánh giá khách quan và chính xác hơn (từ 4 triệu chứng trở lên), bạn có gặp thêm dấu hiệu nào sau đây không?"
            )
            for sym_key, _ in suggestions:
                label_vi = predictor.symptoms_vi.get(sym_key, sym_key)
                st.button(
                    f"+ Có: {label_vi} ({sym_key})",
                    key=f"suggest_{sym_key}",
                    use_container_width=True,
                    on_click=add_single_symptom,
                    args=(sym_key,),
                )
        else:
            st.info("Các triệu chứng đặc trưng nhất của nhóm bệnh nghi ngờ đã được chọn đầy đủ.")
    else:
        st.info(
            "Hãy chọn ít nhất 1 triệu chứng ở khung trên (hoặc nạp một ca bệnh mẫu ở thanh bên trái) để hệ thống bắt đầu sàng lọc."
        )


# --- CỘT PHẢI: 3 KHU XẾP DỌC (BỆNH NHẸ / BỆNH CẢNH BÁO / BỆNH NGUY HIỂM) ---
with col_right:
    st.subheader("3. Kết quả phân tầng theo 3 khu mức độ")

    if not selected_keys:
        st.warning("Chưa có triệu chứng đầu vào. Mời bạn tích chọn triệu chứng ở cột bên trái.")
    elif prediction_result and prediction_result["status"] == "success":
        sev_summary = prediction_result["severity_summary"]
        grouped = prediction_result["grouped_predictions"]
        diag = prediction_result["calibration_diagnostics"]
        dominant_lvl = prediction_result["dominant_level"]

        # Thông báo trạng thái chế độ hiệu chỉnh / khách quan
        mode = diag["mode"]
        if mode == "mild_boost":
            st.info(
                f"**Chế độ sàng lọc sớm ({diag['n_symptoms']} triệu chứng nhẹ):** "
                f"Hệ thống đang ưu tiên nhóm **Bệnh nhẹ** (điểm nặng {diag['symptom_severity_score']}/7). "
                f"Chọn từ **{calibration_params['objective_min_symptoms']} triệu chứng** trở lên để chuyển sang đánh giá khách quan hoàn toàn."
            )
        elif mode == "transition":
            st.info(
                f"**Chế độ chuyển tiếp ({diag['n_symptoms']} triệu chứng):** "
                f"Giảm 50% cường độ ưu tiên bệnh nhẹ để tiệm cận kết quả khách quan từ mô hình ML."
            )
        elif mode == "objective":
            st.success(
                f"**Chế độ đánh giá khách quan ({diag['n_symptoms']} triệu chứng):** "
                f"Đã tắt hoàn toàn hệ số đẩy bệnh nhẹ — hiển thị trực tiếp xác suất khách quan từ mô hình **{prediction_result['model_used']}**."
            )
        elif mode == "severe_alert":
            st.error(
                f"**Phát hiện dấu hiệu cờ đỏ ({diag['n_symptoms']} triệu chứng, điểm nặng {diag['symptom_severity_score']}/7):** "
                f"Không đẩy bệnh nhẹ — ưu tiên cảnh báo sớm nhóm bệnh nghiêm trọng."
            )

        if dominant_lvl == "danger":
            st.error(
                "Nhóm **Bệnh nguy hiểm** đang chiếm tỷ lệ cao nhất. Cần đến cơ sở y tế thăm khám sớm hoặc gọi cấp cứu nếu triệu chứng diễn tiến nặng."
            )

        # Hiển thị tuần tự 3 khu dọc: Bệnh nhẹ -> Bệnh cảnh báo -> Bệnh nguy hiểm
        for lvl_key in ("normal", "warning", "danger"):
            meta = sev_summary[lvl_key]
            lvl_items = grouped.get(lvl_key, [])
            color = meta["color"]
            bg = meta["bg"]

            st.markdown(
                f"""
                <div class="zone-header" style="background:{bg}; border:1px solid {color}45; border-left:6px solid {color};">
                    <span style="font-size:1.1rem; font-weight:800; color:{color};">
                        {meta['label_vi']}
                    </span>
                    <span style="font-size:1.25rem; font-weight:800; color:{color};">
                        {meta['probability_percent']:.1f}%
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            for item in lvl_items:
                prob = item["probability_percent"]
                raw_prob = item["raw_probability_percent"]
                is_highlight = lvl_key == dominant_lvl and item["rank"] == 1
                card_bg = bg if is_highlight else "#ffffff"

                st.markdown(
                    f"""
                    <div class="result-card" style="background-color:{card_bg}; border-left:4px solid {color};">
                        <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:8px;">
                            <div>
                                <span style="font-size:1.0rem; font-weight:700; color:#0f172a;">
                                    #{item['rank']} {item['disease_vi']}
                                </span>
                                <span style="font-weight:400; color:#64748b; font-size:0.86rem;">
                                    ({item['disease_en']})
                                </span>
                            </div>
                            <div style="text-align:right; white-space:nowrap;">
                                <span style="font-size:1.05rem; font-weight:800; color:{color};">
                                    {prob:.2f}%
                                </span>
                                <span style="font-size:0.78rem; color:#64748b; margin-left:6px;">
                                    (Gốc ML: {raw_prob:.2f}%)
                                </span>
                            </div>
                        </div>
                        <div class="prob-bar-bg">
                            <div class="prob-bar-fill" style="width:{min(prob, 100)}%; background-color:{color};"></div>
                        </div>
                        <div style="font-size:0.88rem; color:#334155;">
                            {item['description_vi']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if item["precautions_vi"]:
                    with st.expander(
                        f"Khuyến nghị phòng ngừa: {item['disease_vi']}",
                        expanded=is_highlight,
                    ):
                        for step_idx, step_text in enumerate(item["precautions_vi"], start=1):
                            st.markdown(f"{step_idx}. {step_text}")

        # Khối giải thích mô hình cho bệnh dẫn đầu toàn cục
        st.divider()
        top1_global = prediction_result["predictions"][0]
        with st.expander(
            f"Giải thích quyết định của mô hình đối với bệnh dẫn đầu: {top1_global['disease_vi']}",
            expanded=False,
        ):
            note_text, df_explain = build_explanation_dataframe(
                model=predictor.model,
                selected_keys=selected_keys,
                feature_columns=predictor.feature_columns,
                class_names=predictor.class_names,
                top1_disease_en=top1_global["disease_en"],
                symptoms_vi=predictor.symptoms_vi,
            )
            st.markdown(note_text)
            if df_explain is not None and not df_explain.empty:
                st.dataframe(df_explain, use_container_width=True, hide_index=True)
    else:
        st.error(prediction_result.get("message", "Không thể thực hiện dự đoán."))