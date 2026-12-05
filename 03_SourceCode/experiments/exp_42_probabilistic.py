"""4.2 Phân tích nhóm xác suất / tuyến tính: Bernoulli NB, Logistic softmax, LDA, QDA.

Mã K: K6 (Bernoulli NB), K7 (Logistic softmax), K8 (LDA/QDA), K21 (hiệu chuẩn xác suất),
K24 (predict_proba, ngưỡng, xếp hạng).

Các phân tích:
  1. Chất lượng xác suất (out-of-fold trên TRAIN và trên TEST bị che): log loss, Brier, ECE
  2. Biểu đồ độ tin cậy (reliability diagram)
  3. Ảnh hưởng của alpha (NB), C (LR), shrinkage (LDA, QDA) tới độ chính xác và hiệu chuẩn
  4. Diễn giải: top-5 triệu chứng theo NB (log-odds) và theo LR (trọng số w)
  5. Xếp hạng và ngưỡng: phân phối xác suất hạng 1, khoảng cách hạng 1-2, đường coverage-accuracy
"""

import sys
from pathlib import Path

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from algorithms.base import build_preprocessor
from experiments.common import (
    MODEL_LABELS,
    RANDOM_STATE,
    full_metrics,
    full_proba,
    keep_k,
    load_best_params,
    load_data,
    save_csv,
    save_fig,
    to_frame,
    tuned_pipeline,
)

PROB_KEYS = ["nb", "lr", "lda", "rf", "voting"]  # RF, Voting làm mốc so sánh
EXTRA_LABELS = {"qda": "QDA (shrinkage auto)", "nb_cal": "Bernoulli NB + hiệu chuẩn sigmoid"}


def _label(key):
    return MODEL_LABELS.get(key) or EXTRA_LABELS[key]


def _qda(shrinkage):
    """QDA: không co (svd) sẽ lỗi vì mỗi lớp chỉ 4-8 mẫu < 131 chiều -> cần shrinkage."""
    if shrinkage is None:
        return QuadraticDiscriminantAnalysis(solver="svd")
    return QuadraticDiscriminantAnalysis(solver="eigen", shrinkage=shrinkage)


def _build_models(data, best):
    models = {k: tuned_pipeline(k, data["feature_cols"], best) for k in PROB_KEYS}
    models["qda"] = Pipeline([
        ("preprocessor", build_preprocessor(data["feature_cols"])),
        ("classifier", _qda("auto")),
    ])
    models["nb_cal"] = Pipeline([
        ("preprocessor", build_preprocessor(data["feature_cols"])),
        ("classifier", CalibratedClassifierCV(
            clone(models["nb"].named_steps["classifier"]), method="sigmoid", cv=3)),
    ])
    return models


def _oof_proba(model, X, y, n_classes):
    """Xác suất out-of-fold trên TRAIN (StratifiedKFold 4)."""
    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)
    proba = np.zeros((len(y), n_classes))
    for tr, va in skf.split(X, y):
        m = clone(model).fit(X.iloc[tr], y[tr])
        proba[va] = full_proba(m, X.iloc[va], n_classes)
    return proba


def _masked_test_stack(data, k=3, repeats=10):
    """Ghép nhiều bản TEST chỉ giữ k triệu chứng -> mô phỏng người dùng nhập ít."""
    Xs, ys = [], []
    for rep in range(repeats):
        rng = np.random.default_rng(RANDOM_STATE + rep)
        Xs.append(keep_k(data["X_test_np"], k, rng))
        ys.append(data["y_test"])
    return to_frame(np.vstack(Xs), data["feature_cols"]), np.concatenate(ys)


# ------------------------------------------------------------------------------
def step1_calibration(data, models):
    print("\n[4.2 - B1] Chất lượng xác suất & hiệu chuẩn")
    n = data["n_classes"]
    X_mk, y_mk = _masked_test_stack(data, k=3)
    rows, store = [], {}
    for key, model in models.items():
        oof = _oof_proba(model, data["X_train"], data["y_train"], n)
        fitted = clone(model).fit(data["X_train"], data["y_train"])
        p_test = full_proba(fitted, data["X_test"], n)
        p_mk = full_proba(fitted, X_mk, n)
        store[key] = {"oof": oof, "masked": p_mk, "model": fitted}
        for scen, y_, p in [("OOF train (sạch)", data["y_train"], oof),
                            ("Test (sạch)", data["y_test"], p_test),
                            ("Test giữ 3 triệu chứng", y_mk, p_mk)]:
            m = full_metrics(y_, p, n)
            rows.append({"Mo_hinh": _label(key), "Kich_ban": scen,
                         "Accuracy": m["Accuracy (Top-1)"], "Top-3": m["Top-3 Accuracy"],
                         "Log Loss": m["Log Loss"], "Brier": m["Brier (đa lớp)"], "ECE": m["ECE"],
                         "XS_hang1_TB": float(p.max(1).mean()),
                         "XS_hang1_TB_khi_sai": float(p.max(1)[p.argmax(1) != y_].mean()) if (p.argmax(1) != y_).any() else np.nan})
    df = pd.DataFrame(rows).round(4)
    save_csv(df, "4_2_chat_luong_xac_suat.csv")

    # Reliability diagram
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    bins = np.linspace(0, 1, 11)
    for ax, (scen, field, y_) in zip(axes, [("OOF train (sạch)", "oof", data["y_train"]),
                                            ("Test giữ 3 triệu chứng", "masked", y_mk)]):
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Hiệu chuẩn hoàn hảo")
        for key in ["nb", "nb_cal", "lr", "lda", "rf", "voting"]:
            p = store[key][field]
            conf, corr = p.max(1), (p.argmax(1) == y_).astype(float)
            xs, ys = [], []
            for lo, hi in zip(bins[:-1], bins[1:]):
                msk = (conf > lo) & (conf <= hi)
                if msk.sum() >= 5:
                    xs.append(conf[msk].mean())
                    ys.append(corr[msk].mean())
            ax.plot(xs, ys, "o-", label=_label(key), ms=4)
        ax.set_xlabel("Độ tin cậy hạng 1 (predict_proba)")
        ax.set_ylabel("Tỷ lệ dự đoán đúng")
        ax.set_title(f"Reliability diagram - {scen}")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    save_fig(fig, "4_2_reliability_diagram.png")
    return store, (X_mk, y_mk)


# ------------------------------------------------------------------------------
def step2_hyperparam_effect(data, best, masked):
    print("\n[4.2 - B2] Ảnh hưởng của alpha / C / shrinkage")
    X_mk, y_mk = masked
    n = data["n_classes"]
    sweeps = [
        ("nb", "classifier__alpha", [0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0]),
        ("lr", "classifier__C", [0.01, 0.1, 1.0, 10.0, 100.0]),
        ("lda", "classifier__shrinkage", [0.01, 0.1, 0.3, 0.6, 0.9]),
        ("qda", "classifier__shrinkage", [None, 0.01, 0.1, 0.3, 0.6, 0.9]),
    ]
    rows = []
    for key, pname, values in sweeps:
        for v in values:
            label_v = "svd (không co)" if v is None else v
            if key == "qda":
                pipe = Pipeline([("preprocessor", build_preprocessor(data["feature_cols"])),
                                 ("classifier", _qda(v))])
            else:
                pipe = tuned_pipeline(key, data["feature_cols"], best).set_params(**{pname: v})
            try:
                oof = _oof_proba(pipe, data["X_train"], data["y_train"], n)
                fitted = clone(pipe).fit(data["X_train"], data["y_train"])
                p_mk = full_proba(fitted, X_mk, n)
                m_oof = full_metrics(data["y_train"], oof, n)
                m_mk = full_metrics(y_mk, p_mk, n)
                rows.append({"Mo_hinh": _label(key), "Tham_so": pname.replace("classifier__", ""),
                             "Gia_tri": label_v,
                             "OOF_Accuracy": m_oof["Accuracy (Top-1)"], "OOF_LogLoss": m_oof["Log Loss"],
                             "OOF_ECE": m_oof["ECE"], "Giu3_Accuracy": m_mk["Accuracy (Top-1)"],
                             "Giu3_Top3": m_mk["Top-3 Accuracy"], "Giu3_LogLoss": m_mk["Log Loss"],
                             "Giu3_ECE": m_mk["ECE"], "Giu3_XS_hang1_TB": float(p_mk.max(1).mean())})
            except Exception as exc:  # QDA có thể lỗi khi ma trận hiệp phương sai suy biến
                rows.append({"Mo_hinh": _label(key), "Tham_so": pname.replace("classifier__", ""),
                             "Gia_tri": label_v, "Loi": type(exc).__name__ + ": " + str(exc)[:80]})
    df = pd.DataFrame(rows).round(4)
    save_csv(df, "4_2_anh_huong_sieu_tham_so.csv")

    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    for ax, (key, pname, values) in zip(axes, sweeps):
        g = df[df.Mo_hinh == _label(key)]
        g = g.dropna(subset=["OOF_Accuracy"]) if "OOF_Accuracy" in g else g
        xs = np.arange(len(g))
        ax.plot(xs, g["OOF_Accuracy"], "o-", label="Accuracy OOF (sạch)")
        ax.plot(xs, g["Giu3_Accuracy"], "s-", label="Accuracy (giữ 3 tr.chứng)")
        ax.plot(xs, g["Giu3_XS_hang1_TB"], "^--", label="XS hạng 1 TB (giữ 3)")
        ax.plot(xs, g["Giu3_ECE"], "x:", label="ECE (giữ 3)")
        ax.set_xticks(xs, [str(v) for v in g["Gia_tri"]], fontsize=8)
        ax.set_xlabel(pname.replace("classifier__", ""))
        ax.set_ylim(0, 1.05)
        ax.set_title(_label(key), fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    save_fig(fig, "4_2_anh_huong_sieu_tham_so.png")


# ------------------------------------------------------------------------------
def step3_interpretation(data, store):
    print("\n[4.2 - B3] Diễn giải: top-5 triệu chứng theo NB (log-odds) và LR (trọng số)")
    cols = np.array(data["feature_cols"])
    nb = store["nb"]["model"].named_steps["classifier"]
    lr = store["lr"]["model"].named_steps["classifier"]
    p = np.exp(nb.feature_log_prob_)  # P(x_j = 1 | c)
    # log-odds của việc có triệu chứng j: log P(x_j=1|c) - log P(x_j=1|không phải c) (xấp xỉ bằng TB các lớp khác)
    other = (p.sum(0, keepdims=True) - p) / (p.shape[0] - 1)
    nb_score = np.log(p) - np.log(other)
    rows = []
    for c, name in enumerate(data["class_names"]):
        top_nb = np.argsort(nb_score[c])[::-1][:5]
        top_lr = np.argsort(lr.coef_[c])[::-1][:5]
        rows.append({
            "Benh": name,
            "Top5_NB (log-odds)": "; ".join(f"{cols[j]} ({nb_score[c, j]:.2f})" for j in top_nb),
            "Top5_LR (w)": "; ".join(f"{cols[j]} ({lr.coef_[c, j]:.2f})" for j in top_lr),
            "So_trieu_chung_trung_top5": len(set(top_nb) & set(top_lr)),
            "LR_bias_b": round(float(lr.intercept_[c]), 3),
            "NB_log_prior": round(float(nb.class_log_prior_[c]), 3),
        })
    df = pd.DataFrame(rows)
    save_csv(df, "4_2_top5_trieu_chung_nb_vs_lr.csv")
    print(f"  Trung bình số triệu chứng trùng trong top-5 NB và LR: {df['So_trieu_chung_trung_top5'].mean():.2f}/5")

    # Tương quan giữa trọng số LR và log-odds NB trên toàn bộ ma trận 41x131
    corr = np.corrcoef(nb_score.ravel(), lr.coef_.ravel())[0, 1]
    print(f"  Hệ số tương quan Pearson giữa log-odds NB và trọng số LR: {corr:.3f}")
    return corr


# ------------------------------------------------------------------------------
def step4_ranking_threshold(data, store, masked):
    print("\n[4.2 - B4] Xếp hạng & ngưỡng (K24)")
    X_mk, y_mk = masked
    rows, curves = [], []
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for key in ["nb", "nb_cal", "lr", "lda", "rf", "voting"]:
        p = store[key]["masked"]
        sp = np.sort(p, axis=1)[:, ::-1]
        conf = sp[:, 0]
        correct = p.argmax(1) == y_mk
        entropy = -(p * np.log(np.clip(p, 1e-15, 1))).sum(1)
        rows.append({"Mo_hinh": _label(key), "XS_hang1_TB": conf.mean(), "XS_hang1_TB_khi_dung": conf[correct].mean(),
                     "XS_hang1_TB_khi_sai": conf[~correct].mean() if (~correct).any() else np.nan,
                     "Khoang_cach_hang1_hang2_TB": (sp[:, 0] - sp[:, 1]).mean(),
                     "Entropy_TB": entropy.mean(), "Ty_le_hang2_bang_0": float((sp[:, 1] < 1e-12).mean()),
                     "Accuracy": correct.mean()})
        # Đường coverage - accuracy: chỉ trả lời khi XS hạng 1 >= t
        ts = np.linspace(0, 1, 41)
        cov = [(conf >= t).mean() for t in ts]
        acc = [correct[conf >= t].mean() if (conf >= t).any() else np.nan for t in ts]
        for t, c_, a_ in zip(ts, cov, acc):
            curves.append({"Mo_hinh": _label(key), "Nguong": t, "Coverage": c_, "Accuracy_tren_phan_tra_loi": a_})
        axes[0].plot(cov, acc, "-", label=_label(key))
        axes[1].hist(conf, bins=20, histtype="step", lw=1.5, label=_label(key))
    axes[0].set_xlabel("Coverage (tỷ lệ ca hệ thống dám trả lời)")
    axes[0].set_ylabel("Accuracy trên các ca được trả lời")
    axes[0].set_title("Coverage - Accuracy theo ngưỡng XS hạng 1 (giữ 3 triệu chứng)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    axes[1].set_xlabel("XS hạng 1")
    axes[1].set_title("Phân phối XS hạng 1 (giữ 3 triệu chứng)")
    save_fig(fig, "4_2_xep_hang_nguong.png")
    save_csv(pd.DataFrame(rows).round(4), "4_2_xep_hang_xac_suat.csv")
    save_csv(pd.DataFrame(curves).round(4), "4_2_coverage_accuracy.csv")


def main():
    data = load_data()
    best = load_best_params()
    models = _build_models(data, best)
    store, masked = step1_calibration(data, models)
    step2_hyperparam_effect(data, best, masked)
    step3_interpretation(data, store)
    step4_ranking_threshold(data, store, masked)


if __name__ == "__main__":
    main()
