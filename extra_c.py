import json
from common import *
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier, LocalOutlierFactor
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import OneClassSVM

SEED = 42
X_tr, X_va, X_te, y_tr, y_va, y_te = make_split(SEED)
pos_w = (y_tr == 0).sum() / (y_tr == 1).sum()
R = {}

def extra_models(sd):
    return {
        "Extra Trees": Pipeline([("prep", prep()), ("clf", ExtraTreesClassifier(n_estimators=200, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=-1, random_state=sd))]),
        "Hist. Gradient Boosting": Pipeline([("prep", prep()), ("clf", HistGradientBoostingClassifier(class_weight="balanced", max_depth=4, learning_rate=0.05, max_iter=200, random_state=sd))]),
        "k-NN (k = 15)": Pipeline([("prep", prep()), ("clf", KNeighborsClassifier(n_neighbors=15, n_jobs=1))]),
        "Gaussian Naive Bayes": Pipeline([("prep", prep()), ("clf", GaussianNB())]),
    }
def unsup_models(sd):
    return {
        "Isolation Forest": make_if(sd),
        "Local Outlier Factor": Pipeline([("prep", prep()), ("lof", LocalOutlierFactor(n_neighbors=35, novelty=True, n_jobs=1))]),
        "One-Class SVM": Pipeline([("prep", prep()), ("oc", OneClassSVM(kernel="rbf", gamma="scale", nu=0.05))]),
    }
def uscore(m, X):
    return -m.score_samples(X)

# main fits (seed 42)
base = make_models(SEED, pos_w)
base["Logistic Regression"] = Pipeline([("prep", prep()), ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED))])
base["Decision Tree (d=5)"] = Pipeline([("prep", prep()), ("clf", DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=SEED))])
S_va, S_te, T = {}, {}, {}
for n, m in base.items():
    m.fit(X_tr, y_tr)
    S_va[n] = score(m, X_va)
    S_te[n] = score(m, X_te)
    T[n] = best_thr(y_va, S_va[n])
iso = make_if(SEED).fit(X_tr)
S_va["Isolation Forest"] = uscore(iso, X_va)
S_te["Isolation Forest"] = uscore(iso, X_te)
T["Isolation Forest"] = best_thr(y_va, S_va["Isolation Forest"])

# (a) bootstrap 95% CIs on the test set
rng = np.random.RandomState(0)
n = len(y_te)
yv = y_te.values
idxs = [rng.randint(0, n, n) for _ in range(1000)]
bs = []
for name in ["Random Forest", "XGBoost", "SVM (RBF)", "MLP", "Logistic Regression", "Decision Tree (d=5)", "Isolation Forest"]:
    s = S_te[name]
    thr = T[name]
    ap, f1 = [], []
    for ix in idxs:
        if yv[ix].sum() == 0: continue
        ap.append(average_precision_score(yv[ix], s[ix]))
        f1.append(f1_score(yv[ix], (s[ix] >= thr).astype(int), zero_division=0))
    q = lambda a: f"[{np.percentile(a, 2.5):.3f}, {np.percentile(a, 97.5):.3f}]"
    bs.append([name, f"{average_precision_score(yv, s):.3f}", q(ap), f"{f1_score(yv, (s >= thr).astype(int)):.3f}", q(f1)])
R["bootstrap"] = bs
[print(b) for b in bs]

# (b) additional models: seed 42 + 10 splits
rows = []
for sd in range(10):
    a, b, c, ya, yb, yc = make_split(sd)
    for nme, m in extra_models(sd).items():
        m.fit(a, ya)
        thr = best_thr(yb, score(m, b))
        r = metrics(yc, score(m, c), thr)
        r.update(model=nme, seed=sd, kind="sup")
        rows.append(r)
    for nme, m in unsup_models(sd).items():
        m.fit(a)
        thr = best_thr(yb, uscore(m, b))
        r = metrics(yc, uscore(m, c), thr)
        r.update(model=nme, seed=sd, kind="unsup")
        rows.append(r)
    print("seed", sd)
E = pd.DataFrame(rows)
E.to_csv(f"{RES}/results_extra_models10.csv", index=False)
agg = E.groupby("model")[["PR_AUC", "F1", "Recall"]].agg(["mean", "std"])
tbl = []
for nme in ["Extra Trees", "Hist. Gradient Boosting", "k-NN (k = 15)", "Gaussian Naive Bayes", "Isolation Forest", "Local Outlier Factor", "One-Class SVM"]:
    tbl.append([nme, f"{agg.loc[nme, ('PR_AUC', 'mean')]:.3f} ± {agg.loc[nme, ('PR_AUC', 'std')]:.3f}",
                f"{agg.loc[nme, ('F1', 'mean')]:.3f} ± {agg.loc[nme, ('F1', 'std')]:.3f}", f"{agg.loc[nme, ('Recall', 'mean')]:.3f}"])
R["extra10"] = tbl
[print(t) for t in tbl]

# (c) cost-sensitive thresholds (seed 42)
def cost_thr(yt, s, ratio):
    cand = np.unique(np.quantile(s, np.linspace(0.5, 0.9995, 600)))
    best, bt = None, None
    for t in cand:
        pred = s >= t
        fp = ((pred) & (yt.values == 0)).sum()
        fn = ((~pred) & (yt.values == 1)).sum()
        cst = fp + ratio * fn
        if best is None or cst < best: best, bt = cst, t
    return bt
cs = []
for nme in ["Random Forest", "SVM (RBF)", "Logistic Regression", "Isolation Forest"]:
    row = [nme]
    for ratio in [1, 5, 20, 100]:
        t = cost_thr(y_va, S_va[nme], ratio)
        pred = S_te[nme] >= t
        fp = int(((pred) & (yv == 0)).sum())
        fn = int(((~pred) & (yv == 1)).sum())
        row.append(f"{fp}/{fn} ({fp + ratio * fn})")
    cs.append(row)
R["cost"] = cs
[print(c) for c in cs]

# (d) split-ratio sensitivity
def split_ratio(seed, val_frac, test_frac):
    X = df.drop(columns=TARGET)
    y = df[TARGET]
    a, tmp, ya, ytmp = train_test_split(X, y, test_size=val_frac + test_frac, stratify=y, random_state=seed)
    b, c, yb, yc = train_test_split(tmp, ytmp, test_size=test_frac / (val_frac + test_frac), stratify=ytmp, random_state=seed)
    return a, b, c, ya, yb, yc
sr = []
for label, vf, tf in [("60 / 20 / 20", 0.2, 0.2), ("70 / 15 / 15", 0.15, 0.15), ("80 / 10 / 10", 0.1, 0.1)]:
    res = {"Random Forest": [], "Logistic Regression": [], "Isolation Forest": []}
    for sd in range(5):
        a, b, c, ya, yb, yc = split_ratio(sd, vf, tf)
        pw = (ya == 0).sum() / (ya == 1).sum()
        ms = {"Random Forest": make_models(sd, pw)["Random Forest"], "Logistic Regression": Pipeline([("prep", prep()), ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=sd))])}
        for nme, m in ms.items():
            m.fit(a, ya)
            thr = best_thr(yb, score(m, b))
            r = metrics(yc, score(m, c), thr)
            res[nme].append((r["PR_AUC"], r["F1"]))
        m = make_if(sd).fit(a)
        thr = best_thr(yb, uscore(m, b))
        r = metrics(yc, uscore(m, c), thr)
        res["Isolation Forest"].append((r["PR_AUC"], r["F1"]))
    sr.append([label] + [f"{np.mean([v[0] for v in res[k]]):.3f} / {np.mean([v[1] for v in res[k]]):.3f}" for k in res])
R["splitratio"] = sr
[print(x) for x in sr]

# (e) F1 versus threshold
rf_va, rf_te = S_va["Random Forest"], S_te["Random Forest"]
ths = np.linspace(0.05, 0.95, 91)
f_va = [f1_score(y_va, (rf_va >= t).astype(int)) for t in ths]
f_te = [f1_score(y_te, (rf_te >= t).astype(int)) for t in ths]
fig, ax = plt.subplots(figsize=(W, 2.5))
ax.plot(ths, f_va, color="#777777", lw=1.4, ls="--", label="Validation")
ax.plot(ths, f_te, color="black", lw=1.4, label="Test")
ax.axvline(T["Random Forest"], color="black", lw=0.7, ls=(0, (1, 2)))
ax.text(T["Random Forest"] + 0.01, 0.62, "selected\nτ*", fontsize=6.5)
ax.set(xlabel="Decision threshold on Random Forest probability", ylabel="F1", ylim=(0.55, 1.0))
ax.legend(fontsize=6.5, loc="lower center")
plt.tight_layout(pad=0.4)
plt.savefig(f"{OUT}/f1_threshold.png", dpi=300)
plt.close()
inside = [round(t, 2) for t, v in zip(ths, f_te) if v >= max(f_te) - 0.01]
R["f1_plateau"] = [min(inside), max(inside), round(float(max(f_te)), 3), round(float(T["Random Forest"]), 3)]
print(R["f1_plateau"])
json.dump(R, open("extra_c.json", "w"), indent=1, ensure_ascii=False)
print("C done")