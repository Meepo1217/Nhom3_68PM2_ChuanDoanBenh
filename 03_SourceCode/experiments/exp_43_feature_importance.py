"""4.3 Feature importance cho nhóm cây / Random Forest.

Mã K: K10 (Decision Tree), K11 (Random Forest), K22 (giải thích mô hình).

Các phân tích:
  1. MDI (Gini importance) của DT và RF, so sánh thứ hạng (Spearman, trùng top-20)
  2. Permutation importance trên TEST sạch và TEST bị che 50% (đo đóng góp thực tế)
  3. Liên hệ với Chương 2: importance vs. độ đặc hiệu (số bệnh chứa triệu chứng),
     tần suất xuất hiện, trọng số severity
  4. Ablation: bỏ top-k triệu chứng quan trọng nhất rồi huấn luyện lại RF
  5. Vì sao DT đơn lẻ kém (~64%): cấu trúc cây và đường đi của các mẫu bị đoán sai
  6. Ảnh hưởng của max_features (độ "giải tương quan" giữa các cây)
"""

import sys
from pathlib import Path

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from experiments.common import (
    PROJECT_ROOT,
    RANDOM_STATE,
    disease_profiles,
    keep_k,
    load_best_params,
    load_data,
    mask_by_ratio,
    save_csv,
    save_fig,
    save_json,
    to_frame,
    tuned_pipeline,
)


def _spearman(a, b):
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def _masked_stack(data, ratio=0.5, repeats=5):
    Xs, ys = [], []
    for rep in range(repeats):
        rng = np.random.default_rng(RANDOM_STATE + rep)
        Xs.append(mask_by_ratio(data["X_test_np"], ratio, rng))
        ys.append(data["y_test"])
    return to_frame(np.vstack(Xs), data["feature_cols"]), np.concatenate(ys)


def step1_mdi(data, rf, dt):
    print("\n[4.3 - B1] MDI của Decision Tree và Random Forest")
    cols = np.array(data["feature_cols"])
    rf_imp = rf.named_steps["classifier"].feature_importances_
    dt_imp = dt.named_steps["classifier"].feature_importances_
    df = pd.DataFrame({"Trieu_chung": cols, "MDI_RF": rf_imp, "MDI_DT": dt_imp})
    df["Hang_RF"] = df["MDI_RF"].rank(ascending=False, method="min").astype(int)
    df["Hang_DT"] = df["MDI_DT"].rank(ascending=False, method="min").astype(int)
    top_rf = set(df.nlargest(20, "MDI_RF")["Trieu_chung"])
    top_dt = set(df.nlargest(20, "MDI_DT")["Trieu_chung"])
    stats = {
        "so_trieu_chung_RF_dung (MDI>0)": int((rf_imp > 0).sum()),
        "so_trieu_chung_DT_dung (MDI>0)": int((dt_imp > 0).sum()),
        "spearman_MDI_RF_vs_DT": round(_spearman(rf_imp, dt_imp), 4),
        "so_trieu_chung_trung_top20": len(top_rf & top_dt),
        "ty_trong_top10_RF (%)": round(100 * float(np.sort(rf_imp)[::-1][:10].sum()), 2),
        "ty_trong_top10_DT (%)": round(100 * float(np.sort(dt_imp)[::-1][:10].sum()), 2),
    }
    print("  ", stats)
    return df, stats


def step2_permutation(data, rf, dt, df):
    print("\n[4.3 - B2] Permutation importance (TEST sạch và TEST che 50%)")
    X_mk, y_mk = _masked_stack(data)
    for name, model in [("RF", rf), ("DT", dt)]:
        for scen, X_, y_ in [("sach", data["X_test"], data["y_test"]), ("che50", X_mk, y_mk)]:
            r = permutation_importance(model, X_, y_, scoring="accuracy", n_repeats=10,
                                       random_state=RANDOM_STATE, n_jobs=1)
            df[f"PI_{name}_{scen}"] = r.importances_mean
    stats = {
        "so_trieu_chung_PI_RF_sach_>0": int((df["PI_RF_sach"] > 0).sum()),
        "PI_RF_sach_max": round(float(df["PI_RF_sach"].max()), 4),
        "so_trieu_chung_PI_RF_che50_>0": int((df["PI_RF_che50"] > 0).sum()),
        "PI_RF_che50_max": round(float(df["PI_RF_che50"].max()), 4),
        "spearman_MDI_RF_vs_PI_RF_che50": round(_spearman(df["MDI_RF"], df["PI_RF_che50"]), 4),
        "PI_DT_sach_max": round(float(df["PI_DT_sach"].max()), 4),
    }
    print("  ", stats)
    return stats


def step3_data_properties(data, df):
    print("\n[4.3 - B3] Liên hệ Chương 2: importance vs độ đặc hiệu, tần suất, severity")
    prof = disease_profiles(data)
    df["So_benh_chua_trieu_chung"] = prof.sum(0)
    df["Tan_suat_train (%)"] = 100 * data["X_train_np"].mean(0)
    sev = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "Symptom-severity.csv")
    sev["Symptom"] = sev["Symptom"].str.strip()
    sev_map = sev.groupby("Symptom")["weight"].max().to_dict()
    df["Severity_weight"] = df["Trieu_chung"].map(sev_map).fillna(1)
    stats = {
        "spearman_MDI_RF_vs_so_benh_chua": round(_spearman(df["MDI_RF"], df["So_benh_chua_trieu_chung"]), 4),
        "spearman_MDI_RF_vs_tan_suat": round(_spearman(df["MDI_RF"], df["Tan_suat_train (%)"]), 4),
        "spearman_MDI_RF_vs_severity": round(_spearman(df["MDI_RF"], df["Severity_weight"]), 4),
        "spearman_PI_RF_che50_vs_so_benh_chua": round(_spearman(df["PI_RF_che50"], df["So_benh_chua_trieu_chung"]), 4),
    }
    print("  ", stats)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    for ax, col, title in zip(axes, ["So_benh_chua_trieu_chung", "Tan_suat_train (%)", "Severity_weight"],
                              ["Số bệnh chứa triệu chứng", "Tần suất trong train (%)", "Trọng số severity (1-7)"]):
        ax.scatter(df[col], df["MDI_RF"], s=14, alpha=0.7)
        for _, r in df.nlargest(6, "MDI_RF").iterrows():
            ax.annotate(r["Trieu_chung"], (r[col], r["MDI_RF"]), fontsize=6)
        ax.set_xlabel(title)
        ax.set_ylabel("MDI Random Forest")
        ax.set_title(f"MDI RF vs {title}\nSpearman = {_spearman(df['MDI_RF'], df[col]):.2f}", fontsize=9)
        ax.grid(alpha=0.3)
    save_fig(fig, "4_3_importance_vs_dac_tinh_du_lieu.png")
    return stats


def step4_ablation(data, best, df):
    print("\n[4.3 - B4] Ablation: bỏ top-k triệu chứng theo MDI RF rồi huấn luyện lại")
    rows = []
    ranked = df.sort_values("MDI_RF", ascending=False)["Trieu_chung"].tolist()
    rng_vals = [0, 5, 10, 20, 40]
    for k in rng_vals:
        drop = ranked[:k]
        keep_cols = [c for c in data["feature_cols"] if c not in drop]
        pipe = tuned_pipeline("rf", keep_cols, best).fit(data["X_train"][keep_cols], data["y_train"])
        acc = pipe.score(data["X_test"][keep_cols], data["y_test"])
        rng = np.random.default_rng(RANDOM_STATE)
        Xk = to_frame(keep_k(data["X_test_np"], 3, rng), data["feature_cols"])[keep_cols]
        acc3 = pipe.score(Xk, data["y_test"])
        # Đối chứng: bỏ k triệu chứng NGẪU NHIÊN
        rand_drop = list(np.random.default_rng(RANDOM_STATE + k).choice(data["feature_cols"], size=k, replace=False))
        keep_r = [c for c in data["feature_cols"] if c not in rand_drop]
        pipe_r = tuned_pipeline("rf", keep_r, best).fit(data["X_train"][keep_r], data["y_train"])
        rows.append({"So_trieu_chung_bo": k, "Test_acc_bo_top_MDI": acc, "Test_acc_giu3_bo_top_MDI": acc3,
                     "Test_acc_bo_ngau_nhien": pipe_r.score(data["X_test"][keep_r], data["y_test"])})
    out = pd.DataFrame(rows).round(4)
    save_csv(out, "4_3_ablation_bo_trieu_chung.csv")
    print(out.to_string(index=False))


def step5_why_dt_weak(data, dt):
    print("\n[4.3 - B5] Vì sao Decision Tree đơn lẻ kém")
    clf = dt.named_steps["classifier"]
    tree = clf.tree_
    cols = np.array(data["feature_cols"])
    names = data["class_names"]
    X = data["X_test_np"]
    pred = dt.predict(data["X_test"])
    wrong = np.flatnonzero(pred != data["y_test"])

    # Với mỗi lá, tập triệu chứng phải CÓ (rẽ phải tại nút "x <= 0.5") trên đường đi tới lá
    leaf_required = {}

    def walk(node, required):
        if tree.children_left[node] == -1:
            leaf_required[node] = required
            return
        f = tree.feature[node]
        walk(tree.children_left[node], required)
        walk(tree.children_right[node], required + [f])

    walk(0, [])
    leaf_class = {leaf: int(np.argmax(tree.value[leaf])) for leaf in leaf_required}
    leaves = clf.apply(X)
    rows = []
    for i in wrong:
        true_c = data["y_test"][i]
        req_sets = [leaf_required[lf] for lf, c in leaf_class.items() if c == true_c]
        missing = sorted({cols[f] for req in req_sets for f in req if X[i, f] == 0})
        rows.append({
            "Benh_that": names[true_c], "Du_doan_DT": names[pred[i]],
            "So_trieu_chung_cua_mau": int(X[i].sum()),
            "Trieu_chung_cay_can_de_nhan_ra_benh_that": "; ".join(sorted({cols[f] for req in req_sets for f in req})),
            "Trieu_chung_do_ma_mau_THIEU": "; ".join(missing),
            "So_trieu_chung_bat_buoc_tren_duong_toi_la_du_doan": len(leaf_required[leaves[i]]),
        })
    err = pd.DataFrame(rows)
    save_csv(err, "4_3_loi_decision_tree.csv")
    n_required = [len(r) for r in leaf_required.values()]
    stats = {
        "do_sau_cay": int(clf.get_depth()), "so_la": int(clf.get_n_leaves()),
        "so_nut_quyet_dinh": int(tree.node_count - clf.get_n_leaves()),
        "so_trieu_chung_bat_buoc_TB_moi_la": round(float(np.mean(n_required)), 2),
        "ty_le_la_chi_can_1_trieu_chung (%)": round(100 * float(np.mean(np.array(n_required) <= 1)), 2),
        "so_loi_test": int(len(wrong)),
        "so_loi_do_thieu_trieu_chung_cay_dung_de_nhan_ra_benh_that": int((err["Trieu_chung_do_ma_mau_THIEU"] != "").sum()) if len(err) else 0,
    }
    print("  ", stats)
    return stats


def step6_max_features(data, best):
    print("\n[4.3 - B6] Ảnh hưởng max_features của Random Forest")
    rows = []
    for mf in ["sqrt", "log2", 0.3, 0.6, None]:
        pipe = tuned_pipeline("rf", data["feature_cols"], best).set_params(classifier__max_features=mf)
        pipe.fit(data["X_train"], data["y_train"])
        rf = pipe.named_steps["classifier"]
        accs = []
        for rep in range(10):
            rng = np.random.default_rng(RANDOM_STATE + rep)
            accs.append(pipe.score(to_frame(keep_k(data["X_test_np"], 3, rng), data["feature_cols"]), data["y_test"]))
        rows.append({"max_features": str(mf), "OOB_score": rf.oob_score_,
                     "Test_acc_sach": pipe.score(data["X_test"], data["y_test"]),
                     "Test_acc_giu3_TB": float(np.mean(accs)),
                     "So_trieu_chung_MDI>0": int((rf.feature_importances_ > 0).sum())})
    out = pd.DataFrame(rows).round(4)
    save_csv(out, "4_3_rf_max_features.csv")
    print(out.to_string(index=False))


def plot_importance(df):
    top = df.nlargest(20, "MDI_RF")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    axes[0].barh(top["Trieu_chung"][::-1], top["MDI_RF"][::-1], color="#4C72B0")
    axes[0].set_title("Top-20 MDI - Random Forest")
    top_dt = df.nlargest(20, "MDI_DT")
    axes[1].barh(top_dt["Trieu_chung"][::-1], top_dt["MDI_DT"][::-1], color="#55A868")
    axes[1].set_title("Top-20 MDI - Decision Tree")
    top_pi = df.nlargest(20, "PI_RF_che50")
    axes[2].barh(top_pi["Trieu_chung"][::-1], top_pi["PI_RF_che50"][::-1], color="#DD8452")
    axes[2].set_title("Top-20 Permutation importance RF (TEST che 50%)")
    for ax in axes:
        ax.tick_params(axis="y", labelsize=7)
    save_fig(fig, "4_3_feature_importance.png")


def main():
    data = load_data()
    best = load_best_params()
    rf = tuned_pipeline("rf", data["feature_cols"], best).fit(data["X_train"], data["y_train"])
    dt = tuned_pipeline("dt", data["feature_cols"], best).fit(data["X_train"], data["y_train"])
    df, s1 = step1_mdi(data, rf, dt)
    s2 = step2_permutation(data, rf, dt, df)
    s3 = step3_data_properties(data, df)
    save_csv(df.sort_values("MDI_RF", ascending=False).round(6), "4_3_feature_importance_tong_hop.csv")
    plot_importance(df)
    step4_ablation(data, best, df)
    s5 = step5_why_dt_weak(data, dt)
    step6_max_features(data, best)
    save_json({"mdi": s1, "permutation": s2, "lien_he_chuong2": s3, "decision_tree": s5}, "4_3_tom_tat.json")


if __name__ == "__main__":
    main()
