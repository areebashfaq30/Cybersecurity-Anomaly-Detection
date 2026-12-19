import json, shap
from common import *

SEED = 42
X_tr, X_va, X_te, y_tr, y_va, y_te = make_split(SEED)
pos_w = (y_tr == 0).sum() / (y_tr == 1).sum()
R = {}
base = make_models(SEED, pos_w)
base["Logistic Regression"] = Pipeline([("prep", prep()), ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED))])
S_va, S_te, T = {}, {}, {}
for n, m in base.items():
    m.fit(X_tr, y_tr)
    S_va[n] = score(m, X_va)
    S_te[n] = score(m, X_te)
    T[n] = best_thr(y_va, S_va[n])
iso = make_if(SEED).fit(X_tr)
S_va["Isolation Forest"] = -iso.score_samples(X_va)
S_te["Isolation Forest"] = -iso.score_samples(X_te)
T["Isolation Forest"] = best_thr(y_va, S_va["Isolation Forest"])
yv = y_te.values

# prevalence shift
prevs = [0.01, 0.02, 0.05, 0.10, 0.20]
rng = np.random.RandomState(7)
pos_idx = np.where(yv == 1)[0]
neg_idx = np.where(yv == 0)[0]
names = ["Random Forest", "SVM (RBF)", "Logistic Regression", "Isolation Forest"]
PS = {n: {"prec": [], "ap": [], "f1": []} for n in names}
for pv in prevs:
    # keep all normal records; resample malicious (with replacement) to reach the target prevalence
    n_pos = int(round(pv * len(neg_idx) / (1 - pv)))
    acc = {n: {"prec": [], "ap": [], "f1": []} for n in names}
    for rep in range(30):
        ix = np.concatenate([neg_idx, rng.choice(pos_idx, n_pos, replace=True)])
        for n in names:
            s = S_te[n][ix]
            yy = yv[ix]
            pred = (s >= T[n]).astype(int)
            acc[n]["prec"].append(precision_score(yy, pred, zero_division=0))
            acc[n]["ap"].append(average_precision_score(yy, s))
            acc[n]["f1"].append(f1_score(yy, pred, zero_division=0))
    for n in names:
        for k in acc[n]: PS[n][k].append(float(np.mean(acc[n][k])))
fig, ax = plt.subplots(1, 2, figsize=(W, 2.3))
stl = {"Random Forest": ("-", "black"), "SVM (RBF)": ("-.", "#777777"), "Logistic Regression": ("--", "#444444"), "Isolation Forest": ("-", "#999999")}
for n in names:
    ls, c = stl[n]
    ax[0].plot([p * 100 for p in prevs], PS[n]["ap"], ls=ls, color=c, lw=1.3, marker="o", ms=2.5, label=n)
    ax[1].plot([p * 100 for p in prevs], PS[n]["prec"], ls=ls, color=c, lw=1.3, marker="o", ms=2.5)
ax[0].set(xscale="log", xlabel="Malicious share of test (%)", ylabel="PR-AUC", title="(a) PR-AUC")
ax[0].set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
ax[1].set(xscale="log", xlabel="Malicious share of test (%)", ylabel="Precision", title="(b) Precision at fixed τ*")
ax[1].set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
ax[0].legend(fontsize=5.8, loc="lower right")
plt.tight_layout(pad=0.4)
plt.savefig(f"{OUT}/p1_prevalence.png", dpi=300)
plt.close()
R["prev_table"] = [[n] + [f"{PS[n]['prec'][i]:.3f}" for i in range(len(prevs))] for n in names]
R["prev_ap"] = [[n] + [f"{PS[n]['ap'][i]:.3f}" for i in range(len(prevs))] for n in names]
print(R["prev_table"])
print(R["prev_ap"])

# worked examples
rf_pred = S_te["Random Forest"] >= T["Random Forest"]
tp = np.where((yv == 1) & rf_pred)[0]
fn = np.where((yv == 1) & ~rf_pred)[0]
fp = np.where((yv == 0) & rf_pred)[0]
pick = [("TP", tp[np.argsort(-S_te["Random Forest"][tp])[0]]), ("TP", tp[np.argsort(S_te["Random Forest"][tp])[0]]),
        ("FN", fn[np.argsort(-S_te["Random Forest"][fn])[0]]), ("FN", fn[np.argsort(S_te["Random Forest"][fn])[0]]),
        ("FP", fp[np.argsort(-S_te["Random Forest"][fp])[0]]), ("FP", fp[np.argsort(S_te["Random Forest"][fp])[0]])]
rk = {n: pd.Series(S_te[n]).rank(pct=True).values for n in ["Isolation Forest"]}
ex = []
for lab, i in pick:
    r = X_te.iloc[i]
    ex.append([lab, r.Protocol, f"{int(r.Packet_Size_Bytes)}", f"{int(r.Failed_Logins)}", f"{int(r.Geo_Distance_km)}", f"{S_te['Random Forest'][i]:.2f}", f"{S_te['XGBoost'][i]:.2f}", f"{rk['Isolation Forest'][i]*100:.0f}"])
R["examples"] = ex
[print(e) for e in ex]

# SHAP dependence (XGBoost)
px = base["XGBoost"].named_steps["prep"]
fn_ = [f.split("__", 1)[1] for f in px.get_feature_names_out()]
Xt = px.transform(X_te)
Xt = Xt.toarray() if hasattr(Xt, "toarray") else Xt
sv = shap.TreeExplainer(base["XGBoost"].named_steps["clf"]).shap_values(Xt)
raw = X_te.reset_index(drop=True)
fig, ax = plt.subplots(3, 1, figsize=(W, 4.6))
for a, c in zip(ax, ["Packet_Size_Bytes", "Geo_Distance_km", "Failed_Logins"]):
    j = fn_.index(c)
    a.scatter(raw[c], sv[:, j], s=3, c=np.where(yv == 1, "black", "#aaaaaa"), linewidths=0)
    a.axhline(0, color="black", lw=0.5)
    a.set_xlabel(c, fontsize=7)
    a.set_ylabel("SHAP value", fontsize=7)
    a.tick_params(labelsize=6.5)
ax[0].scatter([], [], s=6, c="black", label="Malicious")
ax[0].scatter([], [], s=6, c="#aaaaaa", label="Normal")
ax[0].legend(fontsize=6, loc="upper left")
plt.tight_layout(pad=0.4)
plt.savefig(f"{OUT}/h2_shap_dependence.png", dpi=300)
plt.close()
# thresholds where shap turns positive (approx)
dep = {}
for c in ["Packet_Size_Bytes", "Geo_Distance_km", "Failed_Logins"]:
    j = fn_.index(c)
    xs = raw[c].values
    ss = sv[:, j]
    pos = xs[ss > 0]
    dep[c] = [float(np.min(pos)) if len(pos) else None, float(np.mean(ss[xs <= np.percentile(xs, 50)])), float(np.mean(ss[xs >= np.percentile(xs, 95)]))]
R["shap_dep"] = dep
print(dep)

# boxplot over 10 splits
S = pd.read_csv(f"{RES}/results_seeds10.csv")
order = ["Random Forest", "XGBoost", "SVM (RBF)", "MLP", "Logistic Regression", "Isolation Forest"]
data = [S[S.model == m].PR_AUC.values for m in order]
fig, ax = plt.subplots(figsize=(W, 2.6))
bp = ax.boxplot(data, patch_artist=True, widths=0.55, medianprops=dict(color="black", lw=1.2))
for p, c in zip(bp["boxes"], ["#dddddd"] * 5 + ["#999999"]): p.set(facecolor=c, edgecolor="black", lw=0.8)
for w_ in bp["whiskers"] + bp["caps"]: w_.set(color="black", lw=0.8)
ax.set_xticks(range(1, 7), ["RF", "XGB", "SVM", "MLP", "LR", "IF"])
ax.set_ylabel("Test PR-AUC")
for i, d_ in enumerate(data):
    ax.scatter(np.full(len(d_), i + 1) + np.linspace(-0.12, 0.12, len(d_)), d_, s=4, c="black", zorder=3)
plt.tight_layout(pad=0.4)
plt.savefig(f"{OUT}/b1_boxplot.png", dpi=300)
plt.close()
json.dump(R, open("extra_d1.json", "w"), indent=1, ensure_ascii=False)
print("D1 done")