import json
from common import *
from scipy.stats import rankdata, wilcoxon

def prep_cols(nums):
    return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols), ("num", StandardScaler(), nums)])

def add_fe(X):
    X = X.copy()
    X["log_packet"] = np.log1p(X["Packet_Size_Bytes"])
    X["log_geo"] = np.log1p(X["Geo_Distance_km"])
    X["logins_ge3"] = (X["Failed_Logins"] >= 3).astype(float)
    X["pkt_per_ms"] = X["Packet_Size_Bytes"] / (X["Connection_Duration_ms"] + 1.0)
    return X
fe_cols = num_cols + ["log_packet", "log_geo", "logins_ge3", "pkt_per_ms"]

rows = []
for sd in range(10):
    a, b, c, ya, yb, yc = make_split(sd)
    pw = (ya == 0).sum() / (ya == 1).sum()
    ms = make_models(sd, pw)
    sc_b, sc_c = {}, {}
    for n in ["Random Forest", "XGBoost", "SVM (RBF)", "MLP"]:
        ms[n].fit(a, ya)
        sc_b[n] = score(ms[n], b)
        sc_c[n] = score(ms[n], c)
    def rec(name, sb, scc):
        thr = best_thr(yb, sb)
        r = metrics(yc, scc, thr)
        r.update(model=name, seed=sd)
        rows.append(r)
    rec("Random Forest", sc_b["Random Forest"], sc_c["Random Forest"])
    # soft-voting ensemble (mean of rank-normalised scores; ranks computed within each evaluation set)
    rk = lambda s: rankdata(s) / len(s)
    ens_b = np.mean([rk(sc_b[n]) for n in sc_b], axis=0)
    ens_c = np.mean([rk(sc_c[n]) for n in sc_c], axis=0)
    rec("Rank-average ensemble (4 models)", ens_b, ens_c)
    # hybrid: add Isolation Forest anomaly score as an extra feature
    iso = make_if(sd).fit(a)
    ah, bh, ch = a.copy(), b.copy(), c.copy()
    ah["IF_score"] = -iso.score_samples(a)
    bh["IF_score"] = -iso.score_samples(b)
    ch["IF_score"] = -iso.score_samples(c)
    rf_h = Pipeline([("prep", prep_cols(num_cols + ["IF_score"])), ("clf", RandomForestClassifier(n_estimators=200, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=-1, random_state=sd))]).fit(ah, ya)
    rec("Random Forest + IF score feature", score(rf_h, bh), score(rf_h, ch))
    # feature engineering
    af, bf, cf = add_fe(a), add_fe(b), add_fe(c)
    rf_f = Pipeline([("prep", prep_cols(fe_cols)), ("clf", RandomForestClassifier(n_estimators=200, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=-1, random_state=sd))]).fit(af, ya)
    rec("Random Forest + engineered features", score(rf_f, bf), score(rf_f, cf))
    lr0 = Pipeline([("prep", prep_cols(num_cols)), ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=sd))]).fit(a, ya)
    rec("Logistic Regression (raw)", score(lr0, b), score(lr0, c))
    lr_f = Pipeline([("prep", prep_cols(fe_cols)), ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=sd))]).fit(af, ya)
    rec("Logistic Regression + engineered features", score(lr_f, bf), score(lr_f, cf))
    print("seed", sd)
S = pd.DataFrame(rows)
S.to_csv(f"{RES}/results_hybrid10.csv", index=False)
piv = S.pivot(index="seed", columns="model", values="PR_AUC")
agg = S.groupby("model")[["PR_AUC", "F1", "Recall", "FP", "FN"]].agg(["mean", "std"])
order = ["Random Forest", "Rank-average ensemble (4 models)", "Random Forest + IF score feature", "Random Forest + engineered features",
         "Logistic Regression (raw)", "Logistic Regression + engineered features"]
tbl = []
for n in order:
    base = "Random Forest" if n.startswith("Random") or n.startswith("Rank") else "Logistic Regression (raw)"
    d = piv[n] - piv[base]
    p = "—" if n == base else f"{wilcoxon(d)[1]:.3f}"
    tbl.append([n, f"{agg.loc[n, ('PR_AUC', 'mean')]:.3f} ± {agg.loc[n, ('PR_AUC', 'std')]:.3f}", f"{agg.loc[n, ('F1', 'mean')]:.3f}",
                f"{d.mean():+.4f}" if n != base else "—", p])
for t in tbl: print(t)
json.dump({"hybrid": tbl}, open("extra_d2.json", "w"), indent=1, ensure_ascii=False)
print("D2 done")