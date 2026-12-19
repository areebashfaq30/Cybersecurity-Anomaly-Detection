import json
from common import *
from scipy.stats import wilcoxon, friedmanchisquare
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV

SEED = 42
X_tr, X_va, X_te, y_tr, y_va, y_te = make_split(SEED)
pos_w = (y_tr == 0).sum() / (y_tr == 1).sum()
R = {}

# tuning candidates (same search spaces / seeds as the notebook)
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
spaces = {
    "Random Forest": (Pipeline([("prep", prep()), ("clf", RandomForestClassifier(class_weight="balanced_subsample", n_jobs=-1, random_state=SEED))]),
                      {"clf__n_estimators": [100, 200], "clf__max_depth": [None, 10, 20], "clf__min_samples_leaf": [1, 3, 5]}, 6),
    "XGBoost": (Pipeline([("prep", prep()), ("clf", XGBClassifier(scale_pos_weight=pos_w, eval_metric="aucpr", tree_method="hist", n_jobs=-1, random_state=SEED))]),
                {"clf__n_estimators": [100, 300], "clf__max_depth": [3, 5], "clf__learning_rate": [0.05, 0.1]}, 6),
    "SVM (RBF)": (Pipeline([("prep", prep()), ("clf", SVC(kernel="rbf", class_weight="balanced", random_state=SEED))]),
                  {"clf__C": [0.5, 1, 5], "clf__gamma": ["scale", 0.1]}, 4),
    "MLP": (Pipeline([("prep", prep()), ("clf", MLPClassifier(max_iter=300, early_stopping=True, random_state=SEED))]),
            {"clf__hidden_layer_sizes": [(32,), (64, 32)], "clf__alpha": [1e-4, 1e-2]}, 4),
}
tune = []
for n, (p, g, k) in spaces.items():
    rs = RandomizedSearchCV(p, g, n_iter=k, scoring="average_precision", cv=cv, random_state=SEED, n_jobs=1, refit=False).fit(X_tr, y_tr)
    res = rs.cv_results_
    for i in np.argsort(res["rank_test_score"]):
        par = {a.replace("clf__", ""): (str(b) if not isinstance(b, (int, float, type(None))) else b) for a, b in res["params"][i].items()}
        tune.append([n, ", ".join(f"{a}={b}" for a, b in par.items()), f"{res['mean_test_score'][i]:.4f}", f"{res['std_test_score'][i]:.4f}", int(res["rank_test_score"][i])])
    print(n, "done")
R["tuning"] = tune

# 10 seeds
extra_lr = lambda s: Pipeline([("prep", prep()), ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=s))])
rows = []
for sd in range(10):
    a, b, c, ya, yb, yc = make_split(sd)
    pw = (ya == 0).sum() / (ya == 1).sum()
    ms = make_models(sd, pw)
    ms["Logistic Regression"] = extra_lr(sd)
    for n, m in ms.items():
        m.fit(a, ya)
        thr = best_thr(yb, score(m, b))
        r = metrics(yc, score(m, c), thr)
        r.update(model=n, seed=sd)
        rows.append(r)
    iso = make_if(sd).fit(a)
    thr = best_thr(yb, if_score(iso, b))
    r = metrics(yc, if_score(iso, c), thr)
    r.update(model="Isolation Forest", seed=sd)
    rows.append(r)
    print("seed", sd)
S = pd.DataFrame(rows)
S.to_csv(f"{RES}/results_seeds10.csv", index=False)
piv = S.pivot(index="seed", columns="model", values="PR_AUC")
print(piv.round(4))

order = ["Random Forest", "XGBoost", "SVM (RBF)", "MLP", "Logistic Regression", "Isolation Forest"]
agg = S.groupby("model")[["PR_AUC", "Precision", "Recall", "F1"]].agg(["mean", "std"])
R["seeds10"] = [[n] + [f"{agg.loc[n, (m, 'mean')]:.3f} ± {agg.loc[n, (m, 'std')]:.3f}" for m in ["PR_AUC", "Precision", "Recall", "F1"]] for n in order]
R["seeds10_range"] = {n: [round(float(piv[n].min()), 3), round(float(piv[n].max()), 3)] for n in order}

# paired Wilcoxon on PR-AUC (10 splits)
pairs = [("Random Forest", "XGBoost"), ("Random Forest", "SVM (RBF)"), ("Random Forest", "MLP"), ("Random Forest", "Logistic Regression"),
         ("MLP", "XGBoost"), ("Random Forest", "Isolation Forest"), ("XGBoost", "Isolation Forest"), ("SVM (RBF)", "Isolation Forest"),
         ("MLP", "Isolation Forest"), ("Logistic Regression", "Isolation Forest")]
w = []
for a_, b_ in pairs:
    d = piv[a_] - piv[b_]
    stat, p = wilcoxon(d)
    w.append([f"{a_} vs {b_}", f"{d.mean():+.4f}", f"{(d > 0).sum()}/10", f"{p:.4f}"])
R["wilcoxon"] = w
fr = friedmanchisquare(*[piv[n] for n in ["Random Forest", "XGBoost", "SVM (RBF)", "MLP", "Logistic Regression"]])
R["friedman"] = [float(fr.statistic), float(fr.pvalue)]
print(w)
print(fr)
json.dump(R, open("extra_b1.json", "w"), indent=1, ensure_ascii=False)
print("B1 done")