"""4.1 Thiết lập thực nghiệm, so sánh CV, tuning, độ bền và đánh giá cuối.

Mã K: K14 (CV), K15 (tuning), K16 (validation/learning curve), K17 (chỉ số phân loại),
K18 (Top-k), K20 (kiểm tra độ bền), K23 (vì sao điểm gần 100%), K28 (ROC-AUC OvR macro).

Các bước:
  1. Tuning GridSearchCV trên toàn bộ TRAIN -> siêu tham số tốt nhất (4_1_best_params.json)
  2. Nested CV (ngoài 4-fold x 2 lần, trong 3-fold) -> ước lượng không thiên lệch
  3. Validation curve và learning curve, đo trên dữ liệu sạch và dữ liệu bị che 50%
  4. Đánh giá cuối trên TEST (chỉ một lần), kèm khoảng tin cậy bootstrap 95%
  5. Kiểm tra độ bền trên TEST: che theo tỷ lệ, chỉ giữ k triệu chứng, thêm nhiễu
  6. Phân tích K23: vì sao điểm gần 100%
  7. Chọn mô hình cuối cùng
"""

import sys
import time
from pathlib import Path

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_score

from experiments.common import (
    CH4_CONFIG,
    FAMILY,
    MODEL_LABELS,
    PROJECT_ROOT,
    RANDOM_STATE,
    add_noise,
    disease_profiles,
    full_metrics,
    full_proba,
    keep_k,
    load_data,
    make_grid_search,
    mask_by_ratio,
    profile_jaccard,
    save_csv,
    save_fig,
    save_json,
    to_frame,
    tuned_pipeline,
)

MODEL_KEYS = ["dummy", "nb", "lr", "lda", "knn", "dt", "rf", "voting"]
MAIN_METRICS = ["Accuracy (Top-1)", "Top-3 Accuracy", "Macro F1", "ROC-AUC macro OvR", "Log Loss"]


# ------------------------------------------------------------------------------
# Bước 1: tuning trên toàn bộ TRAIN
# ------------------------------------------------------------------------------
def step1_tuning(data: dict) -> dict:
    print("\n[4.1 - B1] Tuning GridSearchCV trên tập TRAIN")
    best_params, rows, cv_tables = {}, [], []
    for key in MODEL_KEYS:
        start = time.perf_counter()
        gs = make_grid_search(key, data["feature_cols"], best_params)
        gs.fit(data["X_train"], data["y_train"])
        elapsed = time.perf_counter() - start
        best_params[key] = gs.best_params_
        n_combo = len(gs.cv_results_["params"])
        rows.append({
            "Mo_hinh": MODEL_LABELS[key],
            "Ho": FAMILY[key],
            "So_to_hop_thu": n_combo,
            "Sieu_tham_so_tot_nhat": str(gs.best_params_),
            "CV_Macro_F1_tot_nhat": round(gs.best_score_, 4),
            "Std": round(gs.cv_results_["std_test_score"][gs.best_index_], 4),
            "So_to_hop_dat_diem_toi_da": int(
                np.sum(np.isclose(gs.cv_results_["mean_test_score"], gs.best_score_))
            ),
            "Thoi_gian_tuning (s)": round(elapsed, 2),
        })
        table = pd.DataFrame(gs.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]]
        table.insert(0, "Mo_hinh", MODEL_LABELS[key])
        cv_tables.append(table)
        print(f"  {MODEL_LABELS[key]:<32} best={gs.best_params_} CV F1={gs.best_score_:.4f} ({elapsed:.1f}s)")

    save_json(best_params, "4_1_best_params.json")
    save_csv(pd.DataFrame(rows), "4_1_tuning_tong_hop.csv")
    save_csv(pd.concat(cv_tables, ignore_index=True), "4_1_tuning_chi_tiet_cv_results.csv")
    return best_params


# ------------------------------------------------------------------------------
# Bước 2: Nested CV
# ------------------------------------------------------------------------------
def step2_nested_cv(data: dict, best_params_full: dict) -> pd.DataFrame:
    print("\n[4.1 - B2] Nested CV (ngoài 4-fold x 2 lần, trong 3-fold)")
    X, y = data["X_train"], data["y_train"]
    outer = RepeatedStratifiedKFold(
        n_splits=CH4_CONFIG["outer_cv_splits"],
        n_repeats=CH4_CONFIG["outer_cv_repeats"],
        random_state=RANDOM_STATE,
    )
    rng = np.random.default_rng(RANDOM_STATE)
    rows = []
    for fold, (tr, va) in enumerate(outer.split(X, y)):
        X_va_np = X.iloc[va].to_numpy()
        X_va_masked = to_frame(mask_by_ratio(X_va_np, 0.5, rng), data["feature_cols"])
        for key in MODEL_KEYS:
            start = time.perf_counter()
            # Voting: thành phần dùng siêu tham số đã tune trên toàn bộ train (ghi chú trong báo cáo)
            gs = make_grid_search(key, data["feature_cols"], best_params_full)
            gs.fit(X.iloc[tr], y[tr])
            proba = full_proba(gs.best_estimator_, X.iloc[va], data["n_classes"])
            proba_m = full_proba(gs.best_estimator_, X_va_masked, data["n_classes"])
            m = full_metrics(y[va], proba, data["n_classes"])
            m_masked = full_metrics(y[va], proba_m, data["n_classes"])
            rows.append({
                "Fold": fold,
                "Mo_hinh": MODEL_LABELS[key],
                "key": key,
                "Tham_so_chon": str(gs.best_params_),
                **m,
                "Top-1 (che 50%)": m_masked["Accuracy (Top-1)"],
                "Top-3 (che 50%)": m_masked["Top-3 Accuracy"],
                "Macro F1 (che 50%)": m_masked["Macro F1"],
                "Thoi_gian (s)": time.perf_counter() - start,
            })
        print(f"  fold {fold + 1}/{outer.get_n_splits()} xong")

    df = pd.DataFrame(rows)
    save_csv(df, "4_1_nested_cv_tung_fold.csv")

    metric_cols = [c for c in df.columns if c not in ("Fold", "Mo_hinh", "key", "Tham_so_chon")]
    summary = df.groupby("key")[metric_cols].agg(["mean", "std"])
    out = pd.DataFrame({"Mo_hinh": [MODEL_LABELS[k] for k in summary.index], "Ho": [FAMILY[k] for k in summary.index]})
    for col in metric_cols:
        out[col] = [
            f"{summary.loc[k, (col, 'mean')]:.4f} ± {summary.loc[k, (col, 'std')]:.4f}"
            for k in summary.index
        ]
    out["key"] = summary.index
    # Số bộ tham số khác nhau được chọn qua 8 fold (độ ổn định của tuning)
    out["So_bo_tham_so_khac_nhau"] = [df[df.key == k]["Tham_so_chon"].nunique() for k in summary.index]
    out = out.set_index("key").loc[MODEL_KEYS].reset_index()
    save_csv(out, "4_1_nested_cv_tong_hop.csv")

    # Biểu đồ so sánh: sạch vs che 50%
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    order = MODEL_KEYS
    labels = [MODEL_LABELS[k] for k in order]
    for ax, (clean_col, mask_col, title) in zip(
        axes,
        [("Accuracy (Top-1)", "Top-1 (che 50%)", "Top-1 accuracy"), ("Top-3 Accuracy", "Top-3 (che 50%)", "Top-3 accuracy")],
    ):
        g = df.groupby("key")
        x = np.arange(len(order))
        ax.bar(x - 0.2, g[clean_col].mean().loc[order], 0.4, yerr=g[clean_col].std().loc[order],
               label="Dữ liệu fold sạch", color="#4C72B0", capsize=3)
        ax.bar(x + 0.2, g[mask_col].mean().loc[order], 0.4, yerr=g[mask_col].std().loc[order],
               label="Che 50% triệu chứng", color="#DD8452", capsize=3)
        ax.set_xticks(x, labels, rotation=35, ha="right", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"Nested CV - {title} (8 fold ngoài)")
        ax.legend(fontsize=8, loc="lower right")
    save_fig(fig, "4_1_nested_cv_so_sanh.png")
    return df


# ------------------------------------------------------------------------------
# Bước 3: Validation curve & learning curve (K16)
# ------------------------------------------------------------------------------
def _cv_eval(pipe, X, y, data, rng, n_splits=4):
    """Trả về (train_acc, val_acc_sạch, val_acc_che50%) trung bình qua CV."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    tr_s, va_s, va_m = [], [], []
    for tr, va in skf.split(X, y):
        model = clone(pipe).fit(X.iloc[tr], y[tr])
        tr_s.append(model.score(X.iloc[tr], y[tr]))
        va_s.append(model.score(X.iloc[va], y[va]))
        Xm = to_frame(mask_by_ratio(X.iloc[va].to_numpy(), 0.5, rng), data["feature_cols"])
        va_m.append(model.score(Xm, y[va]))
    return np.mean(tr_s), np.mean(va_s), np.mean(va_m)


def step3_curves(data: dict, best_params: dict) -> None:
    print("\n[4.1 - B3] Validation curve và learning curve")
    X, y = data["X_train"], data["y_train"]
    sweeps = {
        "lr": ("classifier__C", [0.001, 0.01, 0.1, 1, 10, 100], True),
        "nb": ("classifier__alpha", [0.001, 0.01, 0.1, 0.5, 1, 2, 5], True),
        "knn": ("classifier__n_neighbors", [1, 3, 5, 7, 9, 15, 25], False),
        "dt": ("classifier__max_depth", [2, 5, 10, 20, 30, 40, None], False),
        "rf": ("classifier__n_estimators", [5, 10, 25, 50, 100, 200], False),
    }
    rows = []
    fig, axes = plt.subplots(1, len(sweeps), figsize=(20, 4))
    for ax, (key, (pname, values, logx)) in zip(axes, sweeps.items()):
        res = []
        for v in values:
            rng = np.random.default_rng(RANDOM_STATE)
            pipe = tuned_pipeline(key, data["feature_cols"], best_params).set_params(**{pname: v})
            tr, va, vm = _cv_eval(pipe, X, y, data, rng)
            res.append((tr, va, vm))
            rows.append({"Mo_hinh": MODEL_LABELS[key], "Tham_so": pname.replace("classifier__", ""),
                         "Gia_tri": str(v), "Train_acc": tr, "Val_acc_sach": va, "Val_acc_che50": vm})
        res = np.array(res)
        xs = np.arange(len(values))
        ax.plot(xs, res[:, 0], "o-", label="Train")
        ax.plot(xs, res[:, 1], "s-", label="Validation (sạch)")
        ax.plot(xs, res[:, 2], "^-", label="Validation (che 50%)")
        ax.set_xticks(xs, [str(v) for v in values], fontsize=8)
        ax.set_xlabel(pname.replace("classifier__", ""))
        ax.set_ylim(0, 1.05)
        ax.set_title(f"Validation curve - {MODEL_LABELS[key]}", fontsize=9)
        ax.legend(fontsize=7)
    save_fig(fig, "4_1_validation_curves.png")
    save_csv(pd.DataFrame(rows), "4_1_validation_curves.csv")

    # Learning curve: tăng dần số mẫu train (lấy mẫu phân tầng, giữ >= 1 mẫu mỗi lớp)
    fractions = [0.25, 0.4, 0.55, 0.7, 0.85, 1.0]
    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for key in ["nb", "lr", "knn", "dt", "rf", "voting"]:
        for frac in fractions:
            accs_clean, accs_mask, n_used = [], [], []
            rng = np.random.default_rng(RANDOM_STATE)
            for tr, va in skf.split(X, y):
                chosen = []
                for c in np.unique(y[tr]):
                    idx = tr[y[tr] == c]
                    n = max(1, int(round(len(idx) * frac)))
                    chosen.extend(rng.choice(idx, size=n, replace=False))
                chosen = np.array(chosen)
                model = tuned_pipeline(key, data["feature_cols"], best_params).fit(X.iloc[chosen], y[chosen])
                accs_clean.append(model.score(X.iloc[va], y[va]))
                Xm = to_frame(mask_by_ratio(X.iloc[va].to_numpy(), 0.5, rng), data["feature_cols"])
                accs_mask.append(model.score(Xm, y[va]))
                n_used.append(len(chosen))
            rows.append({"Mo_hinh": MODEL_LABELS[key], "key": key, "Ty_le_train": frac,
                         "So_mau_train_TB": np.mean(n_used), "Val_acc_sach": np.mean(accs_clean),
                         "Val_acc_che50": np.mean(accs_mask)})
    lc = pd.DataFrame(rows)
    save_csv(lc.drop(columns="key"), "4_1_learning_curves.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for key, g in lc.groupby("key", sort=False):
        axes[0].plot(g["So_mau_train_TB"], g["Val_acc_sach"], "o-", label=MODEL_LABELS[key])
        axes[1].plot(g["So_mau_train_TB"], g["Val_acc_che50"], "o-", label=MODEL_LABELS[key])
    for ax, t in zip(axes, ["Validation sạch", "Validation che 50% triệu chứng"]):
        ax.set_xlabel("Số mẫu train")
        ax.set_ylabel("Accuracy")
        ax.set_title(f"Learning curve - {t}")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=7)
    save_fig(fig, "4_1_learning_curves.png")


# ------------------------------------------------------------------------------
# Bước 4: Đánh giá cuối trên TEST
# ------------------------------------------------------------------------------
def _bootstrap_ci(y, proba, n_boot=1000, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    pred = proba.argmax(axis=1)
    top3 = np.argsort(proba, axis=1)[:, ::-1][:, :3]
    hit1 = pred == y
    hit3 = np.array([y[i] in top3[i] for i in range(len(y))])
    b1, b3 = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        b1.append(hit1[idx].mean())
        b3.append(hit3[idx].mean())
    return np.percentile(b1, [2.5, 97.5]), np.percentile(b3, [2.5, 97.5])


def step4_final_test(data: dict, best_params: dict) -> dict:
    print("\n[4.1 - B4] Đánh giá cuối trên TEST (dùng một lần)")
    models, rows = {}, []
    for key in MODEL_KEYS:
        model = tuned_pipeline(key, data["feature_cols"], best_params).fit(data["X_train"], data["y_train"])
        models[key] = model
        proba = full_proba(model, data["X_test"], data["n_classes"])
        m = full_metrics(data["y_test"], proba, data["n_classes"])
        ci1, ci3 = _bootstrap_ci(data["y_test"], proba)
        sorted_p = np.sort(proba, axis=1)[:, ::-1]
        rows.append({
            "Mo_hinh": MODEL_LABELS[key], "Ho": FAMILY[key], **{k: round(v, 4) for k, v in m.items()},
            "Top-1 CI95%": f"[{ci1[0]:.3f}, {ci1[1]:.3f}]",
            "Top-3 CI95%": f"[{ci3[0]:.3f}, {ci3[1]:.3f}]",
            "So_loi_Top1": int((proba.argmax(1) != data["y_test"]).sum()),
            "Xac_suat_hang1_TB": round(float(sorted_p[:, 0].mean()), 4),
            "So_ca_hang2_bang_0": int((sorted_p[:, 1] == 0).sum()),
        })
    df = pd.DataFrame(rows)
    save_csv(df, "4_1_danh_gia_cuoi_test.csv")
    return models


# ------------------------------------------------------------------------------
# Bước 5: Kiểm tra độ bền (K20)
# ------------------------------------------------------------------------------
def step5_robustness(data: dict, models: dict) -> pd.DataFrame:
    print("\n[4.1 - B5] Kiểm tra độ bền trên TEST: che triệu chứng / giữ k triệu chứng / nhiễu")
    X, y, n = data["X_test_np"], data["y_test"], data["n_classes"]
    scenarios = (
        [("Che theo tỷ lệ", r, lambda X_, rng, r=r: mask_by_ratio(X_, r, rng)) for r in CH4_CONFIG["mask_ratios"]]
        + [("Chỉ giữ k triệu chứng", k, lambda X_, rng, k=k: keep_k(X_, k, rng)) for k in CH4_CONFIG["keep_k_list"]]
        + [("Thêm k triệu chứng nhiễu", k, lambda X_, rng, k=k: add_noise(X_, k, rng)) for k in CH4_CONFIG["noise_k_list"]]
    )
    rows = []
    for kind, level, fn in scenarios:
        for rep in range(CH4_CONFIG["robust_repeats"]):
            rng = np.random.default_rng(RANDOM_STATE + rep)
            Xm = to_frame(fn(X, rng), data["feature_cols"])
            for key, model in models.items():
                proba = full_proba(model, Xm, n)
                pred = proba.argmax(1)
                top3 = np.argsort(proba, axis=1)[:, ::-1][:, :3]
                rows.append({
                    "Kich_ban": kind, "Muc": level, "Lan": rep, "key": key,
                    "Top-1": float((pred == y).mean()),
                    "Top-3": float(np.mean([y[i] in top3[i] for i in range(len(y))])),
                    "Macro F1": float(f1_score(y, pred, labels=np.arange(n), average="macro", zero_division=0)),
                })
    raw = pd.DataFrame(rows)
    agg = raw.groupby(["Kich_ban", "Muc", "key"])[["Top-1", "Top-3", "Macro F1"]].agg(["mean", "std"]).reset_index()
    agg.columns = [" ".join(c).strip() for c in agg.columns]
    agg.insert(2, "Mo_hinh", agg["key"].map(MODEL_LABELS))
    save_csv(agg, "4_1_do_ben_chi_tiet.csv")

    # Bảng rút gọn dạng pivot cho báo cáo (Top-1 / Top-3 trung bình)
    for metric in ["Top-1", "Top-3"]:
        pv = raw.groupby(["Kich_ban", "Muc", "key"])[metric].mean().unstack("key")[MODEL_KEYS]
        pv.columns = [MODEL_LABELS[k] for k in pv.columns]
        save_csv(pv.reset_index().round(4), f"4_1_do_ben_{metric.replace('-', '').lower()}_pivot.csv")

    fig, axes = plt.subplots(2, 3, figsize=(17, 8.5))
    for col, kind in enumerate(["Che theo tỷ lệ", "Chỉ giữ k triệu chứng", "Thêm k triệu chứng nhiễu"]):
        sub = raw[raw.Kich_ban == kind]
        for row, metric in enumerate(["Top-1", "Top-3"]):
            ax = axes[row, col]
            for key in MODEL_KEYS:
                if key == "dummy":
                    continue
                g = sub[sub.key == key].groupby("Muc")[metric]
                ax.errorbar(g.mean().index, g.mean().values, yerr=g.std().values, marker="o",
                            capsize=2, label=MODEL_LABELS[key])
            ax.set_title(f"{kind} - {metric}", fontsize=10)
            ax.set_xlabel({"Che theo tỷ lệ": "Tỷ lệ triệu chứng bị che",
                           "Chỉ giữ k triệu chứng": "k (số triệu chứng giữ lại)",
                           "Thêm k triệu chứng nhiễu": "k (số triệu chứng nhiễu)"}[kind])
            ax.set_ylim(0, 1.05)
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7, loc="lower left")
    save_fig(fig, "4_1_kiem_tra_do_ben.png")
    return raw


# ------------------------------------------------------------------------------
# Bước 6: K23 - Vì sao điểm gần 100%
# ------------------------------------------------------------------------------
def step6_why_near_100(data: dict) -> dict:
    print("\n[4.1 - B6] Phân tích K23: vì sao điểm gần 100%")
    log = json.loads((PROJECT_ROOT / "reports" / "cleaning_log.json").read_text(encoding="utf-8"))
    Xtr, Xte = data["X_train_np"], data["X_test_np"]
    ytr, yte = data["y_train"], data["y_test"]

    # (a) Mô phỏng rò rỉ: nếu KHÔNG bỏ trùng mà chia ngẫu nhiên 4920 dòng
    raw = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "dataset.csv")
    sym_cols = [f"Symptom_{i}" for i in range(1, 18)]
    keys = raw[sym_cols].apply(lambda r: "|".join(sorted(s.strip() for s in r.dropna())), axis=1) + "#" + raw["Disease"].str.strip()
    rng = np.random.default_rng(RANDOM_STATE)
    perm = rng.permutation(len(raw))
    n_test = int(len(raw) * 0.2)
    test_keys, train_keys = keys.iloc[perm[:n_test]], set(keys.iloc[perm[n_test:]])
    leak_ratio = float(test_keys.isin(train_keys).mean())

    # (b) Độ gần giữa mỗi hồ sơ test và hồ sơ train gần nhất (Jaccard)
    inter = Xte @ Xtr.T
    union = Xte.sum(1)[:, None] + Xtr.sum(1)[None, :] - inter
    J = inter / union
    nn = J.argmax(1)
    subset = (inter == Xte.sum(1)[:, None]).any(1)

    # (c) Độ tách biệt của hồ sơ bệnh
    prof = disease_profiles(data)
    PJ = profile_jaccard(prof)
    np.fill_diagonal(PJ, 0)
    n_dis_per_symptom = prof.sum(0)
    unique_symptoms_per_disease = ((prof == 1) & (n_dis_per_symptom[None, :] == 1)).sum(1)

    # (d) Kiểm định hoán vị nhãn: nếu xáo trộn nhãn, mô hình chỉ còn đoán may rủi
    y_shuffled = np.random.default_rng(RANDOM_STATE).permutation(ytr)
    perm_acc = cross_val_score(
        LogisticRegression(max_iter=1000), Xtr, y_shuffled,
        cv=StratifiedKFold(4, shuffle=True, random_state=RANDOM_STATE), scoring="accuracy",
    ).mean()

    result = {
        "so_dong_goc": log["total_raw_rows"],
        "so_dong_trung": log["total_duplicate_rows"],
        "ty_le_trung (%)": round(100 * log["total_duplicate_rows"] / log["total_raw_rows"], 2),
        "so_ho_so_duy_nhat": log["total_unique_records"],
        "mo_phong_khong_bo_trung__ty_le_dong_test_co_ban_sao_trong_train (%)": round(100 * leak_ratio, 2),
        "test_co_ban_sao_y_het_trong_train (sau khi bo trung)": int((J.max(1) == 1).sum()),
        "jaccard_TB_test_voi_lang_gieng_gan_nhat_train": round(float(J.max(1).mean()), 4),
        "jaccard_min_test_voi_lang_gieng_gan_nhat_train": round(float(J.max(1).min()), 4),
        "ty_le_lang_gieng_gan_nhat_cung_nhan (%)": round(100 * float((ytr[nn] == yte).mean()), 2),
        "so_ho_so_test_la_tap_con_cua_1_ho_so_train": f"{int(subset.sum())}/{len(yte)}",
        "jaccard_ho_so_benh__cap_giong_nhau_nhat": round(float(PJ.max()), 4),
        "jaccard_ho_so_benh__trung_binh_cac_cap": round(float(PJ[np.triu_indices_from(PJ, 1)].mean()), 4),
        "so_cap_benh_co_jaccard_lon_hon_0.5": int((PJ[np.triu_indices_from(PJ, 1)] > 0.5).sum()),
        "so_trieu_chung_chi_xuat_hien_o_1_benh": int((n_dis_per_symptom == 1).sum()),
        "so_benh_co_it_nhat_1_trieu_chung_dac_trung_rieng": int((unique_symptoms_per_disease > 0).sum()),
        "so_benh_tong": int(data["n_classes"]),
        "kiem_dinh_hoan_vi_nhan__accuracy_CV_LR": round(float(perm_acc), 4),
        "accuracy_doan_ngau_nhien_ly_thuyet": round(1 / data["n_classes"], 4),
    }
    save_json(result, "4_1_k23_vi_sao_gan_100.json")
    for k, v in result.items():
        print(f"  {k}: {v}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(J.max(1), bins=15, color="#4C72B0", edgecolor="white")
    axes[0].set_title("Jaccard giữa hồ sơ test và hồ sơ train gần nhất")
    axes[0].set_xlabel("Jaccard")
    axes[0].set_ylabel("Số hồ sơ test")
    tri = PJ[np.triu_indices_from(PJ, 1)]
    axes[1].hist(tri, bins=30, color="#DD8452", edgecolor="white")
    axes[1].set_yscale("log")
    axes[1].set_title("Jaccard giữa hồ sơ triệu chứng của 820 cặp bệnh")
    axes[1].set_xlabel("Jaccard")
    save_fig(fig, "4_1_k23_vi_sao_gan_100.png")
    return result


# ------------------------------------------------------------------------------
# Bước 7: Chọn mô hình
# ------------------------------------------------------------------------------
def step7_select(nested: pd.DataFrame, robust: pd.DataFrame) -> pd.DataFrame:
    print("\n[4.1 - B7] Tổng hợp tiêu chí chọn mô hình")
    g = nested.groupby("key")
    rk = robust[(robust.Kich_ban == "Chỉ giữ k triệu chứng") & (robust.Muc.isin([2, 3]))].groupby("key")
    rn = robust[(robust.Kich_ban == "Thêm k triệu chứng nhiễu") & (robust.Muc == 2)].groupby("key")
    df = pd.DataFrame({
        "Mo_hinh": [MODEL_LABELS[k] for k in MODEL_KEYS],
        "NestedCV_MacroF1": g["Macro F1"].mean().loc[MODEL_KEYS].values,
        "NestedCV_LogLoss": g["Log Loss"].mean().loc[MODEL_KEYS].values,
        "NestedCV_Top1_che50": g["Top-1 (che 50%)"].mean().loc[MODEL_KEYS].values,
        "Test_Top1_giu_2-3_trieu_chung": rk["Top-1"].mean().loc[MODEL_KEYS].values,
        "Test_Top3_giu_2-3_trieu_chung": rk["Top-3"].mean().loc[MODEL_KEYS].values,
        "Test_Top3_them_2_nhieu": rn["Top-3"].mean().loc[MODEL_KEYS].values,
    }, index=MODEL_KEYS)
    rank_cols = ["NestedCV_MacroF1", "NestedCV_Top1_che50", "Test_Top3_giu_2-3_trieu_chung", "Test_Top3_them_2_nhieu"]
    df["Hang_TB"] = sum(df[c].rank(ascending=False) for c in rank_cols) / len(rank_cols)
    df.loc[:, "Hang_TB"] += df["NestedCV_LogLoss"].rank() / len(rank_cols) / 10  # phá hòa bằng log loss
    df = df.sort_values("Hang_TB").round(4)
    save_csv(df.reset_index(names="key"), "4_1_chon_mo_hinh.csv")
    print(df.to_string())
    return df


def main(skip_tuning: bool = False) -> None:
    data = load_data()
    if skip_tuning and (Path(__file__).resolve().parent.parent / "reports" / "chuong4" / "4_1_best_params.json").exists():
        from experiments.common import load_best_params
        best_params = load_best_params()
    else:
        best_params = step1_tuning(data)
    nested = step2_nested_cv(data, best_params)
    step3_curves(data, best_params)
    models = step4_final_test(data, best_params)
    robust = step5_robustness(data, models)
    step6_why_near_100(data)
    step7_select(nested, robust)


if __name__ == "__main__":
    main(skip_tuning="--skip-tuning" in sys.argv)
