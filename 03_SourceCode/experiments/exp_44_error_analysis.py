"""4.4 Phân tích lỗi (error analysis).

Mã K: K19 (confusion matrix 41 lớp), K23 (vì sao điểm gần 100%); liên quan Y3, Y4.

Vì trên TEST sạch các mô hình mạnh gần như không sai, phân tích lỗi được làm trên 3 nguồn:
  (a) TEST sạch: liệt kê toàn bộ lỗi của mọi mô hình
  (b) Out-of-fold trên TRAIN (StratifiedKFold 4)
  (c) TEST khi người dùng chỉ nhập 2-3 triệu chứng (lặp 20 lần) -> đủ lỗi để thấy quy luật

Các phân tích:
  1. Confusion matrix 41x41 (chuẩn hóa theo hàng) cho mô hình được chọn
  2. Top cặp bệnh bị nhầm + độ tương đồng hồ sơ triệu chứng (Jaccard) + số triệu chứng chung
  3. Tương quan giữa tỷ lệ nhầm và Jaccard hồ sơ (liên hệ heatmap đồng xuất hiện Chương 2)
  4. Recall từng bệnh khi thiếu triệu chứng, so với kích thước hồ sơ và số triệu chứng đặc trưng
  5. Lỗi Top-1 nhưng đúng trong Top-3 (lý do hiển thị Top-3 - chẩn đoán phân biệt)
  6. Ví dụ ca sai cụ thể
"""

import sys
from pathlib import Path

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold

from experiments.common import (
    MODEL_LABELS,
    OUT_DIR,
    PROJECT_ROOT,
    RANDOM_STATE,
    disease_profiles,
    full_proba,
    keep_k,
    load_best_params,
    load_data,
    profile_jaccard,
    save_csv,
    save_fig,
    save_json,
    to_frame,
    tuned_pipeline,
)

ALL_KEYS = ["nb", "lr", "lda", "knn", "dt", "rf", "voting"]


def _selected_model_key() -> str:
    path = OUT_DIR / "4_1_chon_mo_hinh.csv"
    if path.exists():
        key = pd.read_csv(path)["key"].iloc[0]
        if key != "dummy":
            return key
    return "voting"


def step1_clean_errors(data, models):
    print("\n[4.4 - B1] Lỗi trên TEST sạch và out-of-fold TRAIN")
    names = data["class_names"]
    rows = []
    for key, model in models.items():
        pred = model.predict(data["X_test"])
        for i in np.flatnonzero(pred != data["y_test"]):
            rows.append({"Nguon": "Test sạch", "Mo_hinh": MODEL_LABELS[key],
                         "Benh_that": names[data["y_test"][i]], "Du_doan": names[pred[i]]})
        skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)
        oof = np.zeros(len(data["y_train"]), dtype=int)
        for tr, va in skf.split(data["X_train"], data["y_train"]):
            m = clone(model).fit(data["X_train"].iloc[tr], data["y_train"][tr])
            oof[va] = m.predict(data["X_train"].iloc[va])
        for i in np.flatnonzero(oof != data["y_train"]):
            rows.append({"Nguon": "OOF train", "Mo_hinh": MODEL_LABELS[key],
                         "Benh_that": names[data["y_train"][i]], "Du_doan": names[oof[i]]})
    df = pd.DataFrame(rows, columns=["Nguon", "Mo_hinh", "Benh_that", "Du_doan"])
    save_csv(df, "4_4_loi_test_sach_va_oof.csv")
    summary = df.groupby(["Nguon", "Mo_hinh"]).size().unstack(0, fill_value=0)
    summary = summary.reindex([MODEL_LABELS[k] for k in models], fill_value=0)
    save_csv(summary.reset_index(), "4_4_so_loi_test_sach_va_oof.csv")
    print(summary.to_string())


def _masked_predictions(data, model, ks=(2, 3), repeats=20):
    Xs, ys, kk = [], [], []
    for k in ks:
        for rep in range(repeats):
            rng = np.random.default_rng(RANDOM_STATE + 1000 * k + rep)
            Xs.append(keep_k(data["X_test_np"], k, rng))
            ys.append(data["y_test"])
            kk.append(np.full(len(data["y_test"]), k))
    X = np.vstack(Xs)
    proba = full_proba(model, to_frame(X, data["feature_cols"]), data["n_classes"])
    return X, np.concatenate(ys), np.concatenate(kk), proba


def step2_confusion(data, model, key, prof, PJ):
    print(f"\n[4.4 - B2] Confusion matrix 41 lớp khi chỉ nhập 2-3 triệu chứng - {MODEL_LABELS[key]}")
    names = np.array(data["class_names"])
    n = data["n_classes"]
    X, y, kk, proba = _masked_predictions(data, model)
    pred = proba.argmax(1)
    cm = confusion_matrix(y, pred, labels=np.arange(n))
    cm_norm = cm / cm.sum(1, keepdims=True)

    # Sắp xếp lớp theo phân cụm đơn giản dựa trên Jaccard hồ sơ để các nhóm bệnh gần nhau đứng cạnh nhau
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform
    D = 1 - PJ.copy()
    np.fill_diagonal(D, 0)
    order = leaves_list(linkage(squareform(D, checks=False), method="average"))

    fig, ax = plt.subplots(figsize=(15, 13))
    im = ax.imshow(cm_norm[np.ix_(order, order)], cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n), names[order], rotation=90, fontsize=7)
    ax.set_yticks(range(n), names[order], fontsize=7)
    ax.set_xlabel("Bệnh dự đoán")
    ax.set_ylabel("Bệnh thật")
    ax.set_title(f"Confusion matrix 41 lớp (chuẩn hóa theo hàng) - {MODEL_LABELS[key]}\n"
                 f"TEST chỉ giữ 2-3 triệu chứng, lặp 20 lần, accuracy = {(pred == y).mean():.3f}")
    fig.colorbar(im, ax=ax, fraction=0.03)
    save_fig(fig, "4_4_confusion_matrix_41_lop.png")
    save_csv(pd.DataFrame(cm, index=names, columns=names).reset_index(names="Benh_that"),
             "4_4_confusion_matrix_41_lop.csv")

    # Top cặp bị nhầm
    shared = prof @ prof.T
    pairs = []
    for i in range(n):
        for j in range(n):
            if i != j and cm[i, j] > 0:
                pairs.append({"Benh_that": names[i], "Du_doan_nham_thanh": names[j], "So_lan": int(cm[i, j]),
                              "Ty_le_nham (%)": round(100 * cm_norm[i, j], 2),
                              "Jaccard_ho_so": round(float(PJ[i, j]), 3),
                              "So_trieu_chung_chung": int(shared[i, j]),
                              "So_trieu_chung_benh_that": int(prof[i].sum()),
                              "So_trieu_chung_benh_du_doan": int(prof[j].sum())})
    pairs = pd.DataFrame(pairs).sort_values("So_lan", ascending=False)
    save_csv(pairs.head(30), "4_4_top_cap_benh_bi_nham.csv")

    # Tương quan tỷ lệ nhầm (đối xứng) với Jaccard hồ sơ trên 820 cặp
    sym = cm_norm + cm_norm.T
    iu = np.triu_indices(n, 1)
    conf_rate, jac = sym[iu], PJ[iu]
    spearman = pd.Series(conf_rate).corr(pd.Series(jac), method="spearman")
    nonzero_j = jac[conf_rate > 0]
    zero_j = jac[conf_rate == 0]

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.scatter(jac, conf_rate, s=10, alpha=0.6)
    ax.set_xlabel("Jaccard giữa hồ sơ triệu chứng của 2 bệnh")
    ax.set_ylabel("Tỷ lệ nhầm 2 chiều")
    ax.set_title(f"Nhầm lẫn vs độ chồng lấn triệu chứng (Spearman = {spearman:.2f})")
    ax.grid(alpha=0.3)
    save_fig(fig, "4_4_nham_lan_vs_jaccard.png")

    # Đối chiếu với các cặp bệnh giống nhau đã tìm ở Chương 2 (notebook 01)
    ch2_path = PROJECT_ROOT / "reports" / "cac_cap_benh_giong_nhau.csv"
    ch2_overlap = None
    if ch2_path.exists():
        ch2 = pd.read_csv(ch2_path)
        ch2_set = {frozenset((a.strip(), b.strip())) for a, b in zip(ch2.iloc[:, 0], ch2.iloc[:, 1])}
        top_set = {frozenset((a, b)) for a, b in zip(pairs.head(30)["Benh_that"], pairs.head(30)["Du_doan_nham_thanh"])}
        ch2_overlap = {"so_cap_chuong2": len(ch2_set),
                       "so_cap_chuong2_nam_trong_top30_nham": len({p for p in ch2_set if p in top_set})}

    # Lỗi top-1 nhưng đúng top-3
    top3 = np.argsort(proba, 1)[:, ::-1][:, :3]
    in_top3 = np.array([y[i] in top3[i] for i in range(len(y))])
    wrong = pred != y

    stats = {
        "mo_hinh": MODEL_LABELS[key],
        "so_mau_danh_gia": int(len(y)),
        "accuracy_giu2": round(float((pred == y)[kk == 2].mean()), 4),
        "accuracy_giu3": round(float((pred == y)[kk == 3].mean()), 4),
        "top3_giu2": round(float(in_top3[kk == 2].mean()), 4),
        "top3_giu3": round(float(in_top3[kk == 3].mean()), 4),
        "so_loi_top1": int(wrong.sum()),
        "ty_le_loi_top1_van_dung_trong_top3 (%)": round(100 * float(in_top3[wrong].mean()), 2),
        "so_cap_benh_co_nham_lan": int((sym[iu] > 0).sum()),
        "spearman_ty_le_nham_vs_jaccard_ho_so": round(float(spearman), 4),
        "jaccard_TB_cac_cap_co_nham": round(float(nonzero_j.mean()), 4),
        "jaccard_TB_cac_cap_khong_nham": round(float(zero_j.mean()), 4),
        "top10_cap_nham_chiem (%)": round(100 * float(pairs.head(10)["So_lan"].sum()) / max(int(wrong.sum()), 1), 2),
        "doi_chieu_chuong2": ch2_overlap,
    }
    print("  ", stats)
    return X, y, kk, proba, stats


def step3_per_class(data, y, proba, prof):
    print("\n[4.4 - B3] Recall từng bệnh khi chỉ nhập 2-3 triệu chứng")
    names = data["class_names"]
    pred = proba.argmax(1)
    top3 = np.argsort(proba, 1)[:, ::-1][:, :3]
    n_dis = prof.sum(0)
    rows = []
    for c in range(data["n_classes"]):
        m = y == c
        rows.append({"Benh": names[c], "Recall_top1": (pred[m] == c).mean(),
                     "Recall_top3": np.mean([c in top3[i] for i in np.flatnonzero(m)]),
                     "So_lan_bi_du_doan_nham_thanh": int(((pred == c) & ~m).sum()),
                     "Kich_thuoc_ho_so": int(prof[c].sum()),
                     "So_trieu_chung_dac_trung_rieng": int(((prof[c] == 1) & (n_dis == 1)).sum()),
                     "Ty_le_trieu_chung_pho_bien (>=5 benh) (%)": 100 * float(((prof[c] == 1) & (n_dis >= 5)).sum() / prof[c].sum())})
    df = pd.DataFrame(rows).sort_values("Recall_top1").round(4)
    save_csv(df, "4_4_recall_tung_benh.csv")
    corr = {
        "spearman_recall_vs_so_trieu_chung_dac_trung": round(float(df["Recall_top1"].corr(df["So_trieu_chung_dac_trung_rieng"], method="spearman")), 4),
        "spearman_recall_vs_ty_le_trieu_chung_pho_bien": round(float(df["Recall_top1"].corr(df["Ty_le_trieu_chung_pho_bien (>=5 benh) (%)"], method="spearman")), 4),
        "spearman_recall_vs_kich_thuoc_ho_so": round(float(df["Recall_top1"].corr(df["Kich_thuoc_ho_so"], method="spearman")), 4),
    }
    print(df.head(10).to_string(index=False))
    print("  ", corr)

    fig, ax = plt.subplots(figsize=(10, 9))
    d = df.sort_values("Recall_top1")
    yy = np.arange(len(d))
    ax.barh(yy, d["Recall_top3"], color="#C4D7EE", label="Recall Top-3")
    ax.barh(yy, d["Recall_top1"], color="#4C72B0", label="Recall Top-1")
    ax.set_yticks(yy, d["Benh"], fontsize=7)
    ax.set_xlim(0, 1)
    ax.set_title("Recall từng bệnh khi chỉ nhập 2-3 triệu chứng")
    ax.legend(loc="lower right")
    save_fig(fig, "4_4_recall_tung_benh.png")
    return corr


def step4_examples(data, X, y, kk, proba, n_examples=8):
    print("\n[4.4 - B4] Ví dụ ca sai cụ thể")
    names = data["class_names"]
    cols = np.array(data["feature_cols"])
    pred = proba.argmax(1)
    wrong = np.flatnonzero(pred != y)
    seen, rows = set(), []
    for i in wrong:
        sig = (y[i], pred[i])
        if sig in seen:
            continue
        seen.add(sig)
        order = np.argsort(proba[i])[::-1][:3]
        rows.append({"Trieu_chung_nhap": ", ".join(cols[X[i] == 1]), "Benh_that": names[y[i]],
                     "Top3_du_doan": "; ".join(f"{names[c]} ({proba[i, c]:.2f})" for c in order),
                     "Dung_trong_top3": bool(y[i] in order)})
        if len(rows) >= n_examples:
            break
    df = pd.DataFrame(rows)
    save_csv(df, "4_4_vi_du_ca_sai.csv")


def main():
    data = load_data()
    best = load_best_params()
    models = {k: tuned_pipeline(k, data["feature_cols"], best).fit(data["X_train"], data["y_train"]) for k in ALL_KEYS}
    step1_clean_errors(data, models)
    prof = disease_profiles(data)
    PJ = profile_jaccard(prof)
    key = _selected_model_key()
    X, y, kk, proba, s2 = step2_confusion(data, models[key], key, prof, PJ)
    s3 = step3_per_class(data, y, proba, prof)
    step4_examples(data, X, y, kk, proba)

    # So sánh nhanh số lỗi khi giữ 2-3 triệu chứng giữa các mô hình
    rows = []
    for k, m in models.items():
        _, yy, kk2, pp = _masked_predictions(data, m)
        pr = pp.argmax(1)
        t3 = np.argsort(pp, 1)[:, ::-1][:, :3]
        rows.append({"Mo_hinh": MODEL_LABELS[k], "Acc_giu2": (pr == yy)[kk2 == 2].mean(),
                     "Acc_giu3": (pr == yy)[kk2 == 3].mean(),
                     "Top3_giu2": np.mean([yy[i] in t3[i] for i in np.flatnonzero(kk2 == 2)]),
                     "Top3_giu3": np.mean([yy[i] in t3[i] for i in np.flatnonzero(kk2 == 3)])})
    save_csv(pd.DataFrame(rows).round(4), "4_4_so_sanh_mo_hinh_khi_thieu_trieu_chung.csv")
    save_json({"confusion": s2, "recall_tung_benh": s3}, "4_4_tom_tat.json")


if __name__ == "__main__":
    main()
