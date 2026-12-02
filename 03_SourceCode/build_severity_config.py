import json
import re
from pathlib import Path
import numpy as np
import pandas as pd


def normalize_key(text: str) -> str:
    return re.sub(r"[\s_]+", "", str(text).strip().lower())


# Phân loại 41 bệnh thành 3 mức: normal (Bình thường), warning (Cảnh báo), danger (Nguy hiểm)
DISEASE_SEVERITY_RAW = {
    # --- MỨC 1: BÌNH THƯỜNG / NHẸ (12 bệnh) ---
    "Common Cold": "normal",
    "Allergy": "normal",
    "Acne": "normal",
    "Fungal infection": "normal",
    "GERD": "normal",
    "Gastroenteritis": "normal",
    "Migraine": "normal",
    "Cervical spondylosis": "normal",
    "(vertigo) Paroymsal  Positional Vertigo": "normal",
    "Varicose veins": "normal",
    "Dimorphic hemorrhoids(piles)": "normal",
    "Impetigo": "normal",
    # --- MỨC 2: CẢNH BÁO / TRUNG BÌNH (19 bệnh) ---
    "Dengue": "warning",
    "Malaria": "warning",
    "Typhoid": "warning",
    "Chicken pox": "warning",
    "Urinary tract infection": "warning",
    "Drug Reaction": "warning",
    "Peptic ulcer diseae": "warning",
    "Diabetes": "warning",
    "Hypertension": "warning",
    "Hyperthyroidism": "warning",
    "Hypothyroidism": "warning",
    "Hypoglycemia": "warning",
    "Bronchial Asthma": "warning",
    "Arthritis": "warning",
    "Osteoarthristis": "warning",
    "Psoriasis": "warning",
    "Jaundice": "warning",
    "Chronic cholestasis": "warning",
    "hepatitis A": "warning",
    # --- MỨC 3: NGUY HIỂM / NẶNG & CẤP CỨU (10 bệnh) ---
    "Heart attack": "danger",
    "Paralysis (brain hemorrhage)": "danger",
    "Pneumonia": "danger",
    "Tuberculosis": "danger",
    "AIDS": "danger",
    "Alcoholic hepatitis": "danger",
    "Hepatitis B": "danger",
    "Hepatitis C": "danger",
    "Hepatitis D": "danger",
    "Hepatitis E": "danger",
}

DISEASE_ALIASES = {
    "dimorphichemmorhoids(piles)": "Dimorphic hemorrhoids(piles)",
    "osteoarthritis": "Osteoarthristis",
    "pepticulcerdisease": "Peptic ulcer diseae",
    "(vertigo)paroxysmalpositionalvertigo": "(vertigo) Paroymsal  Positional Vertigo",
}

# Hiệu chỉnh lâm sàng một số điểm bất hợp lý trong Symptom-severity.csv của Kaggle
SYMPTOM_WEIGHT_OVERRIDES = {
    # Triệu chứng phổ thông nhẹ (hạ từ 4-5 xuống 2.0-2.5 để không kích hoạt nhầm bệnh nặng)
    "mild_fever": 2.5,
    "cough": 2.5,
    "runny_nose": 2.0,
    "congestion": 2.0,
    "continuous_sneezing": 2.0,
    "throat_irritation": 2.0,
    "fatigue": 2.5,
    "headache": 2.5,
    "lethargy": 2.5,
    "acidity": 2.0,
    "indigestion": 2.0,
    "itching": 1.5,
    "skin_rash": 2.5,
    "chills": 2.5,
    "shivering": 2.5,
    # Triệu chứng "cờ đỏ" cảnh báo bệnh nặng / cấp cứu (đưa lên 6.5-7.0)
    "chest_pain": 7.0,
    "coma": 7.0,
    "acute_liver_failure": 7.0,
    "stomach_bleeding": 7.0,
    "blood_in_sputum": 7.0,
    "weakness_of_one_body_side": 7.0,
    "altered_sensorium": 7.0,
    "slurred_speech": 6.5,
    "breathlessness": 6.5,
    "muscle_wasting": 6.5,
    "receiving_blood_transfusion": 6.0,
    "receiving_unsterile_injections": 6.0,
    "high_fever": 5.5,
    "yellowish_skin": 5.5,
    "yellowing_of_eyes": 5.5,
    "dark_urine": 5.5,
    "swelling_of_stomach": 6.0,
    "distention_of_abdomen": 6.0,
    "fluid_overload": 6.0,
}


def main() -> None:
    project_root = Path(__file__).resolve().parent
    raw_dir = project_root / "data" / "raw"
    processed_dir = project_root / "data" / "processed"
    i18n_dir = project_root / "data" / "i18n"
    i18n_dir.mkdir(parents=True, exist_ok=True)

    actual_symptoms = pd.read_csv(
        processed_dir / "features_train_binary.csv", nrows=0
    ).columns.tolist()
    actual_diseases = [
        str(d)
        for d in np.load(processed_dir / "disease_class_names.npy", allow_pickle=True)
    ]

    # 1. Nạp trọng số gốc từ data/raw/Symptom-severity.csv
    raw_weight_map = {}
    sev_csv = raw_dir / "Symptom-severity.csv"
    if sev_csv.exists():
        df_sev = pd.read_csv(sev_csv)
        for _, row in df_sev.iterrows():
            raw_weight_map[normalize_key(row["Symptom"])] = float(row["weight"])

    override_norm = {normalize_key(k): float(v) for k, v in SYMPTOM_WEIGHT_OVERRIDES.items()}
    symptom_weights_out = {}
    for sym in actual_symptoms:
        nk = normalize_key(sym)
        if nk in override_norm:
            symptom_weights_out[sym] = override_norm[nk]
        elif nk in raw_weight_map:
            # Giảm nhẹ trần mặc định từ Kaggle nếu không thuộc nhóm cờ đỏ
            symptom_weights_out[sym] = min(raw_weight_map[nk], 5.5)
        else:
            symptom_weights_out[sym] = 3.0

    # 2. Ánh xạ 41 bệnh sang 3 mức độ
    norm_dis_map = {normalize_key(k): v for k, v in DISEASE_SEVERITY_RAW.items()}
    for alias_k, target_k in DISEASE_ALIASES.items():
        norm_dis_map[normalize_key(alias_k)] = DISEASE_SEVERITY_RAW[target_k]

    disease_severity_out = {}
    missing_dis = []
    for dis in actual_diseases:
        lvl = norm_dis_map.get(normalize_key(dis))
        if lvl:
            disease_severity_out[dis] = lvl
        else:
            disease_severity_out[dis] = "warning"
            missing_dis.append(dis)

    config_payload = {
        "levels_meta": {
            "normal": {"label_vi": "Bình thường", "color": "#15803d", "bg": "#f0fdf4"},
            "warning": {"label_vi": "Cảnh báo", "color": "#b45309", "bg": "#fffbeb"},
            "danger": {"label_vi": "Nguy hiểm", "color": "#b91c1c", "bg": "#fef2f2"},
        },
        "default_hyperparams": {
            "gamma": 1.0,
            "mild_weights": {"normal": 3.0, "warning": 1.0, "danger": 0.2},
            "severe_weights": {"normal": 0.4, "warning": 1.2, "danger": 3.0},
            "threshold_tau": 4.5,
            "slope_beta": 1.4,
            "alpha_symptom": 0.55,
        },
        "disease_severity": disease_severity_out,
        "symptom_weights": symptom_weights_out,
    }

    out_path = i18n_dir / "severity_config.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(config_payload, f, ensure_ascii=False, indent=2)

    counts = pd.Series(list(disease_severity_out.values())).value_counts().to_dict()
    print(f"Đã phân loại {len(disease_severity_out)}/41 bệnh:", counts)
    print(f"Đã gán trọng số cho {len(symptom_weights_out)} triệu chứng.")
    if missing_dis:
        print("Bệnh chưa khớp (gán mặc định warning):", missing_dis)
    print(f"Đã lưu tệp cấu hình tại: {out_path}")


if __name__ == "__main__":
    main()