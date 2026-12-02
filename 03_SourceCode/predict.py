import copy
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from hyperparams import SEVERITY_CALIBRATION_PARAMS


class DiseaseDiagnosisPredictor:
    """Bộ suy luận chẩn đoán sơ bộ phân tầng 3 khu (Bệnh nhẹ / Cảnh báo / Nguy hiểm) & tự động khách quan."""

    LEVEL_ORDER = ("normal", "warning", "danger")

    def __init__(self, project_root: Path | None = None):
        self.project_root = (
            Path(project_root).resolve()
            if project_root
            else Path(__file__).resolve().parent
        )
        raw_dir = self.project_root / "data" / "raw"
        processed_dir = self.project_root / "data" / "processed"
        i18n_dir = self.project_root / "data" / "i18n"
        model_path = self.project_root / "models" / "best_model.joblib"

        # 1. Nạp Pipeline mô hình, danh sách 41 bệnh và bảng tần suất triệu chứng từ tập Train
        self.model = joblib.load(model_path)
        self.class_names = np.load(
            processed_dir / "disease_class_names.npy", allow_pickle=True
        )
        X_train_df = pd.read_csv(processed_dir / "features_train_binary.csv")
        y_train_arr = np.load(processed_dir / "labels_train_encoded.npy")
        self.feature_columns = X_train_df.columns.tolist()

        tmp_df = X_train_df.copy()
        tmp_df["__disease__"] = [str(self.class_names[i]) for i in y_train_arr]
        prevalence = tmp_df.groupby("__disease__").mean()

        self.disease_any_symptoms = {
            dis: set(prevalence.columns[prevalence.loc[dis] > 0.0])
            for dis in prevalence.index
        }
        self.disease_signature_symptoms = {
            dis: set(prevalence.columns[prevalence.loc[dis] >= 0.5])
            for dis in prevalence.index
        }

        # 2. Nạp từ điển dự phòng tiếng Anh
        typo_fix = {"Dimorphic hemmorhoids(piles)": "Dimorphic hemorrhoids(piles)"}
        df_desc = pd.read_csv(raw_dir / "symptom_Description.csv")
        df_desc["Disease"] = df_desc["Disease"].str.strip().replace(typo_fix)
        self.description_map_en = dict(zip(df_desc["Disease"], df_desc["Description"]))

        df_prec = pd.read_csv(raw_dir / "symptom_precaution.csv")
        df_prec["Disease"] = df_prec["Disease"].str.strip().replace(typo_fix)
        self.precaution_map_en = {}
        for _, row in df_prec.iterrows():
            self.precaution_map_en[row["Disease"]] = [
                str(row[col]).strip()
                for col in ["Precaution_1", "Precaution_2", "Precaution_3", "Precaution_4"]
                if pd.notna(row[col]) and str(row[col]).strip()
            ]

        # 3. Nạp tầng tiếng Việt & cấu hình 3 mức độ từ data/i18n/
        self.symptoms_vi = self._load_json(i18n_dir / "symptoms_vi.json")
        self.diseases_vi = self._load_json(i18n_dir / "diseases_vi.json")
        self.medical_info_vi = self._load_json(i18n_dir / "medical_info_vi.json")
        self.severity_config = self._load_json(i18n_dir / "severity_config.json")

        self.levels_meta = {
            "normal": {"label_vi": "Bệnh nhẹ", "color": "#15803d", "bg": "#f0fdf4"},
            "warning": {"label_vi": "Bệnh cảnh báo", "color": "#b45309", "bg": "#fffbeb"},
            "danger": {"label_vi": "Bệnh nguy hiểm", "color": "#b91c1c", "bg": "#fef2f2"},
        }
        self.default_calibration_params = copy.deepcopy(SEVERITY_CALIBRATION_PARAMS)
        self.disease_severity = self.severity_config.get("disease_severity", {})
        self.symptom_weights = self.severity_config.get("symptom_weights", {})

        self.vi_to_symptom_key = {
            v.strip().lower(): k for k, v in self.symptoms_vi.items()
        }

    @staticmethod
    def _load_json(path: Path) -> dict:
        if path.exists():
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        return {}

    def get_model_summary(self) -> str:
        clf = self.model.named_steps["classifier"]
        if hasattr(clf, "estimators_"):
            sub_models = " + ".join(type(est).__name__ for est in clf.estimators_)
            return f"{type(clf).__name__} ({sub_models})"
        return type(clf).__name__

    def get_symptom_options(self) -> list[dict]:
        return [
            {
                "key": col,
                "label_vi": self.symptoms_vi.get(col, col),
                "weight": float(self.symptom_weights.get(col, 3.0)),
                "display": f"{self.symptoms_vi.get(col, col)} ({col})",
            }
            for col in self.feature_columns
        ]

    def vectorize_symptoms(
        self, selected_symptoms: list[str]
    ) -> tuple[pd.DataFrame, list[str], list[str]]:
        feature_vector = dict.fromkeys(self.feature_columns, 0)
        matched_keys = []
        unknown_symptoms = []

        for item in selected_symptoms:
            cleaned = item.strip().lower()
            if cleaned in feature_vector:
                feature_vector[cleaned] = 1
                matched_keys.append(cleaned)
            elif cleaned in self.vi_to_symptom_key:
                key = self.vi_to_symptom_key[cleaned]
                feature_vector[key] = 1
                matched_keys.append(key)
            else:
                unknown_symptoms.append(item)

        df_input = pd.DataFrame([feature_vector], columns=self.feature_columns)
        return df_input, sorted(set(matched_keys)), unknown_symptoms

    def _build_disease_item(
        self,
        rank: int,
        class_idx: int,
        cal_proba: np.ndarray,
        raw_proba: np.ndarray,
    ) -> dict:
        disease_en = str(self.class_names[class_idx])
        lvl = self.disease_severity.get(disease_en, "warning")
        info_vi = self.medical_info_vi.get(disease_en, {})
        return {
            "rank": rank,
            "disease_en": disease_en,
            "disease_vi": self.diseases_vi.get(disease_en, disease_en),
            "severity_level": lvl,
            "severity_label_vi": self.levels_meta[lvl]["label_vi"],
            "severity_color": self.levels_meta[lvl]["color"],
            "severity_bg": self.levels_meta[lvl]["bg"],
            "probability_percent": round(float(cal_proba[class_idx]) * 100, 2),
            "raw_probability_percent": round(float(raw_proba[class_idx]) * 100, 2),
            "description_vi": info_vi.get(
                "description", self.description_map_en.get(disease_en, "Chưa có mô tả.")
            ),
            "precautions_vi": info_vi.get(
                "precautions", self.precaution_map_en.get(disease_en, [])
            ),
        }

    def compute_severity_calibration(
        self,
        raw_probabilities: np.ndarray,
        matched_keys: list[str],
        calibration_params: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        """
        Hiệu chỉnh xác suất theo số lượng và độ nặng triệu chứng:
        - k <= 2 triệu chứng nhẹ: ưu tiên Bệnh nhẹ + bù độ dài hồ sơ (Cảm lạnh không bị GERD đè).
        - k = 3 triệu chứng: giảm dần hiệu chỉnh (50%).
        - k >= 4 triệu chứng: tắt đẩy bệnh nhẹ, đánh giá 100% khách quan theo mô hình ML.
        """
        cfg = copy.deepcopy(self.default_calibration_params)
        if calibration_params:
            for k, v in calibration_params.items():
                if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                    cfg[k].update(v)
                else:
                    cfg[k] = v

        gamma = float(cfg["gamma"])
        tau = float(cfg["threshold_tau"])
        beta = float(cfg["slope_beta"])
        alpha = float(cfg["alpha_symptom"])
        mild_w = cfg["mild_weights"]
        severe_w = cfg["severe_weights"]
        zero_penalty = float(cfg.get("overlap_zero_penalty", 0.02))
        min_base = float(cfg.get("overlap_min_base", 0.15))
        mild_max_k = int(cfg.get("mild_boost_max_symptoms", 2))
        objective_min_k = int(cfg.get("objective_min_symptoms", 4))
        short_temp = float(cfg.get("short_query_temperature", 2.0))
        short_len_alpha = float(cfg.get("short_query_length_alpha", 1.2))

        n_selected = len(matched_keys)

        # 1. Tính hệ số suy giảm d(k) theo số triệu chứng
        if n_selected <= mild_max_k:
            decay = 1.0
        elif n_selected >= objective_min_k:
            decay = 0.0
        else:
            span = max(1, objective_min_k - mild_max_k)
            decay = float((objective_min_k - n_selected) / span)

        # 2. Tín hiệu độ nặng triệu chứng đầu vào (r_sym)
        weights = [float(self.symptom_weights.get(k, 3.0)) for k in matched_keys]
        max_w = max(weights) if weights else 1.0
        mean_w = float(np.mean(weights)) if weights else 1.0
        s_score = 0.65 * max_w + 0.35 * mean_w
        r_sym = float(1.0 / (1.0 + np.exp(-beta * (s_score - tau))))

        # 3. Tín hiệu độ phủ với hồ sơ triệu chứng nhóm bệnh Nguy hiểm / Cảnh báo (r_match)
        selected_set = set(matched_keys)
        max_danger_cov = 0.0
        max_warning_cov = 0.0
        for dis_en, sig_syms in self.disease_signature_symptoms.items():
            if not sig_syms:
                continue
            cov = len(selected_set & sig_syms) / len(sig_syms)
            lvl = self.disease_severity.get(dis_en, "warning")
            if lvl == "danger":
                max_danger_cov = max(max_danger_cov, cov)
            elif lvl == "warning":
                max_warning_cov = max(max_warning_cov, cov)

        r_match = float(min(1.0, max(max_danger_cov, 0.55 * max_warning_cov)))
        r_total = float(np.clip(alpha * r_sym + (1.0 - alpha) * r_match, 0.0, 1.0))

        # 4. Xác định chế độ hiệu chỉnh thực tế
        eff_gamma = gamma * decay
        if gamma <= 0.0:
            mode = "off"
        elif decay <= 0.0:
            mode = "objective"
        elif decay < 1.0:
            mode = "transition"
        else:
            mode = "mild_boost" if r_total < 0.5 else "severe_alert"

        if eff_gamma <= 0.0:
            calibrated = raw_probabilities.copy()
            multipliers = {lvl: 1.0 for lvl in self.LEVEL_ORDER}
        else:
            multipliers = {
                lvl: (1.0 - r_total) * float(mild_w[lvl]) + r_total * float(severe_w[lvl])
                for lvl in self.LEVEL_ORDER
            }

            # Làm phẳng nhẹ phân phối gốc khi chỉ có 1-2 triệu chứng
            eff_temp = 1.0 + (short_temp - 1.0) * decay
            base_proba = np.power(np.clip(raw_probabilities, 1e-12, 1.0), 1.0 / eff_temp)

            # Bù độ dài hồ sơ bệnh (chỉ bật mạnh khi ít triệu chứng VÀ triệu chứng nhẹ)
            eff_len_alpha = short_len_alpha * decay * max(0.0, 1.0 - r_total)

            overlap_vec = np.ones(len(self.class_names), dtype=np.float64)
            length_vec = np.ones(len(self.class_names), dtype=np.float64)
            if selected_set:
                for idx, dis in enumerate(self.class_names):
                    dis_syms = self.disease_any_symptoms.get(str(dis), set())
                    overlap_ratio = len(selected_set & dis_syms) / len(selected_set)
                    if overlap_ratio == 0.0:
                        overlap_vec[idx] = zero_penalty
                    else:
                        overlap_vec[idx] = min_base + (1.0 - min_base) * overlap_ratio
                        # Không phạt bệnh < 6 triệu chứng; bù nhẹ cho bệnh hồ sơ dài (vd: Cảm lạnh 17 triệu chứng)
                        length_vec[idx] = max(1.0, len(dis_syms) / 6.0) ** eff_len_alpha

            sev_vec = np.array(
                [
                    multipliers[self.disease_severity.get(str(dis), "warning")] ** eff_gamma
                    for dis in self.class_names
                ],
                dtype=np.float64,
            )

            weighted = base_proba * overlap_vec * length_vec * sev_vec
            total_mass = float(np.sum(weighted))
            calibrated = weighted / total_mass if total_mass > 0 else raw_probabilities.copy()

        diagnostics = {
            "mode": mode,
            "n_symptoms": n_selected,
            "decay_factor": round(decay, 2),
            "symptom_severity_score": round(s_score, 2),
            "r_symptom": round(r_sym, 4),
            "r_match": round(r_match, 4),
            "r_total": round(r_total, 4),
            "gamma_effective": round(eff_gamma, 2),
            "multipliers": {k: round(v, 3) for k, v in multipliers.items()},
        }
        return calibrated, diagnostics

    def predict_top_k(
        self,
        selected_symptoms: list[str],
        top_k: int = 3,
        top_per_group: int = 3,
        calibration_params: dict | None = None,
    ) -> dict:
        """Trả về tổng hợp 3 khu (Bệnh nhẹ / Cảnh báo / Nguy hiểm), Top-K toàn cục và Top-N từng khu."""
        df_input, matched_keys, unknown_symptoms = self.vectorize_symptoms(selected_symptoms)

        if not matched_keys:
            return {
                "status": "error",
                "message": "Không nhận diện được triệu chứng hợp lệ nào trong từ điển 131 triệu chứng.",
                "unknown_symptoms": unknown_symptoms,
                "predictions": [],
                "grouped_predictions": {lvl: [] for lvl in self.LEVEL_ORDER},
            }

        raw_proba = self.model.predict_proba(df_input)[0]
        cal_proba, cal_diag = self.compute_severity_calibration(
            raw_probabilities=raw_proba,
            matched_keys=matched_keys,
            calibration_params=calibration_params,
        )

        # Tổng xác suất và danh sách chỉ số bệnh theo từng khu
        level_totals = {lvl: 0.0 for lvl in self.LEVEL_ORDER}
        level_indices = {lvl: [] for lvl in self.LEVEL_ORDER}
        for idx, dis in enumerate(self.class_names):
            lvl = self.disease_severity.get(str(dis), "warning")
            level_totals[lvl] += float(cal_proba[idx])
            level_indices[lvl].append(idx)

        severity_summary = {
            lvl: {
                "label_vi": self.levels_meta[lvl]["label_vi"],
                "probability_percent": round(level_totals[lvl] * 100, 2),
                "color": self.levels_meta[lvl]["color"],
                "bg": self.levels_meta[lvl]["bg"],
            }
            for lvl in self.LEVEL_ORDER
        }

        dominant_level = max(self.LEVEL_ORDER, key=lambda lvl: level_totals[lvl])

        # Xếp hạng Top-K toàn cục (dùng cho trợ lý gợi ý và giải thích bệnh #1)
        top_indices = np.argsort(cal_proba)[::-1][:top_k]
        predictions = [
            self._build_disease_item(rank, int(c_idx), cal_proba, raw_proba)
            for rank, c_idx in enumerate(top_indices, start=1)
        ]

        # Xếp hạng Top-N riêng cho từng khu (Bệnh nhẹ / Cảnh báo / Nguy hiểm)
        grouped_predictions = {}
        for lvl in self.LEVEL_ORDER:
            sorted_lvl_idx = sorted(
                level_indices[lvl], key=lambda i: float(cal_proba[i]), reverse=True
            )[:top_per_group]
            grouped_predictions[lvl] = [
                self._build_disease_item(rank, int(c_idx), cal_proba, raw_proba)
                for rank, c_idx in enumerate(sorted_lvl_idx, start=1)
            ]

        return {
            "status": "success",
            "model_used": self.get_model_summary(),
            "matched_symptom_count": len(matched_keys),
            "unknown_symptoms": unknown_symptoms,
            "dominant_level": dominant_level,
            "severity_summary": severity_summary,
            "calibration_diagnostics": cal_diag,
            "predictions": predictions,
            "grouped_predictions": grouped_predictions,
        }


if __name__ == "__main__":
    predictor = DiseaseDiagnosisPredictor()

    test_cases = {
        "Ca 1 (1 triệu chứng nhẹ) — Chỉ Ho": ["Ho"],
        "Ca 2 (2 triệu chứng nhẹ) — Ho, Sốt nhẹ": ["Ho", "Sốt nhẹ"],
        "Ca 3 (4 triệu chứng -> Khách quan) — Đau tức ngực, Khó thở, Đổ mồ hôi, Nôn mửa": [
            "Đau tức ngực", "Khó thở, hụt hơi", "Đổ mồ hôi nhiều", "Nôn mửa"
        ],
    }

    for title, syms in test_cases.items():
        res = predictor.predict_top_k(syms, top_k=3, top_per_group=3)
        diag = res["calibration_diagnostics"]
        s = res["severity_summary"]
        print("=" * 76)
        print(f"{title} | Chế độ: {diag['mode']} (d(k)={diag['decay_factor']})")
        print(
            f"Tổng 3 khu -> Bệnh nhẹ: {s['normal']['probability_percent']}% | "
            f"Cảnh báo: {s['warning']['probability_percent']}% | "
            f"Nguy hiểm: {s['danger']['probability_percent']}%"
        )
        for lvl in ("normal", "warning", "danger"):
            top_names = ", ".join(
                f"{x['disease_vi']} ({x['probability_percent']}%)"
                for x in res["grouped_predictions"][lvl]
            )
            print(f"  [{s[lvl]['label_vi']}]: {top_names}")