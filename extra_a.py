import json, shap
from common import *
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

SEED = 42
X_tr, X_va, X_te, y_tr, y_va, y_te = make_split(SEED)
pos_w = (y_tr == 0).sum() / (y_tr == 1).sum()
R = {}

# EDA
n0, n1 = df[df[TARGET] == 0], df[df[TARGET] == 1]
fig, ax = plt.subplots(2, 2, figsize=(W, 3.3))
for a, c, bins in zip(ax.ravel(), ["Packet_Size_Bytes", "Geo_Distance_km", "Connection_Duration_ms", "Failed_Logins"], [50, 50, 50, 17]):
    a.hist(n0[c], bins=bins, density=True, alpha=0.65, color="#777777", label="Normal")
    a.hist(n1[c], bins=bins, density=True, alpha=0.65, color="black", label="Malicious", histtype="step", lw=1.2)
    a.set_title(c, fontsize=7.5)
    a.set_yscale("log")
    a.tick_params(labelsize=6.5)
ax[0, 0].legend(fontsize=6)
plt.tight_layout(pad=0.4)
plt.savefig(f"{OUT}/e1_hist.png", dpi=300)
plt.close()

fl = df.assign(FL=df.Failed_Logins.clip(upper=8)).groupby("FL")[TARGET].agg(["mean", "count"])
pr = df.groupby("Protocol")[TARGET].agg(["mean", "count"])
fig, ax = plt.subplots(1, 2, figsize=(W, 2.1), gridspec_kw={"width_ratios": [2.2, 1]})
ax[0].bar([("8+" if i == 8 else str(i)) for i in fl.index], fl["mean"], color="#999999", edgecolor="black", lw=0.6)
ax[0].set(xlabel="Failed_Logins (8 = 8 or more)", ylabel="Malicious rate", title="(a) by failed logins")
ax[1].bar(pr.index, pr["mean"], color="#999999", edgecolor="black", lw=0.6)
ax[1].set(xlabel="Protocol", title="(b) by protocol", ylim=(0, 0.1))
ax[1].axhline(df[TARGET].mean(), color="black", lw=0.7, ls="--")
plt.tight_layout(pad=0.4)
plt.savefig(f"{OUT}/e2_rates.png", dpi=300)
plt.close()
R["fl_rates"] = {int(k): [float(v["mean"]), int(v["count"])] for k, v in fl.iterrows()}
R["proto_rates"] = {k: [float(v["mean"]), int(v["count"])] for k, v in pr.iterrows()}

fig, ax = plt.subplots(figsize=(W, 2.8))
s0 = n0.sample(3000, random_state=1)
ax.scatter(s0.Packet_Size_Bytes, s0.Geo_Distance_km, s=3, c="#aaaaaa", label="Normal (3,000 sampled)", linewidths=0)
ax.scatter(n1.Packet_Size_Bytes, n1.Geo_Distance_km, s=4, c="black", label="Malicious (all 1,247)", linewidths=0)
ax.set(xlabel="Packet_Size_Bytes", ylabel="Geo_Distance_km")
ax.legend(fontsize=6.5, loc="upper right", markerscale=2.5)
plt.tight_layout(pad=0.4)
plt.savefig(f"{OUT}/e3_scatter.png", dpi=300)
plt.close()

cm = df[num_cols + [TARGET]].corr(method="spearman")
fig, ax = plt.subplots(figsize=(W, 2.9))
im = ax.imshow(cm.values, cmap="Greys", vmin=-0.2, vmax=1)
lab = ["Packet", "Duration", "Failed", "Geo", "Label"]
ax.set_xticks(range(5), lab, fontsize=7)
ax.set_yticks(range(5), lab, fontsize=7)
ax.grid(False)
for i in range(5):
    for j in range(5):
        ax.text(j, i, f"{cm.values[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if cm.values[i, j] > 0.55 else "black")
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.savefig(f"{OUT}/e4_corr.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
plt.close()
R["corr"] = cm.round(3).to_dict()

# single-feature AUC and class-wise quartiles
sf = []
for c in num_cols:
    q0 = n0[c].quantile([.25, .5, .75]).values
    q1 = n1[c].quantile([.25, .5, .75]).values
    sf.append([c, f"{q0[1]:.0f} [{q0[0]:.0f}, {q0[2]:.0f}]", f"{q1[1]:.0f} [{q1[0]:.0f}, {q1[2]:.0f}]",
               f"{roc_auc_score(df[TARGET], df[c]):.3f}", f"{average_precision_score(df[TARGET], df[c]):.3f}"])
R["single_feature"] = sf

# fitted models
models = make_models(SEED, pos_w)
extra = {
    "Logistic Regression": Pipeline([("prep", prep()), ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED))]),
    "Decision Tree (depth 5)": Pipeline([("prep", prep()), ("clf", DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=SEED))]),
}
iso = make_if(SEED)
S_te, S_va, T, times = {}, {}, {}, {}
for n, m in {**models, **extra}.items():
    t0 = time.perf_counter()
    m.fit(X_tr, y_tr)
    ft = time.perf_counter() - t0
    S_va[n] = score(m, X_va)
    T[n] = best_thr(y_va, S_va[n])
    t0 = time.perf_counter()
    S_te[n] = score(m, X_te)
    times[n] = (ft, time.perf_counter() - t0)
iso.fit(X_tr)
S_va["Isolation Forest"] = if_score(iso, X_va)
T["Isolation Forest"] = best_thr(y_va, S_va["Isolation Forest"])
S_te["Isolation Forest"] = if_score(iso, X_te)

R["extra_baselines"] = []
for n in extra:
    m = metrics(y_te, S_te[n], T[n])
    R["extra_baselines"].append([n, f"{m['PR_AUC']:.3f}", f"{m['ROC_AUC']:.3f}", f"{m['Precision']:.3f}", f"{m['Recall']:.3f}", f"{m['F1']:.3f}", str(m['FP']), str(m['FN'])])
print(R["extra_baselines"])

# operating points: recall at fixed alert budget
names = ["Random Forest", "XGBoost", "SVM (RBF)", "MLP", "Isolation Forest", "Logistic Regression", "Decision Tree (depth 5)"]
budgets = [40, 50, 60, 80]  # alerts per 1000 records
op = []
for n in names:
    row = [n]
    s = S_te[n]
    order = np.argsort(-s)
    for b in budgets:
        k = int(round(b / 1000 * len(s)))
        row.append(f"{y_te.values[order[:k]].sum() / y_te.sum():.3f}")
    op.append(row)
R["operating"] = op
R["budgets"] = budgets

sty = {"Random Forest": ("-", "black"), "XGBoost": ("--", "#444444"), "SVM (RBF)": ("-.", "#777777"), "MLP": (":", "black"), "Isolation Forest": ("-", "#999999")}
fig, ax = plt.subplots(figsize=(W, 2.7))
for n, (ls, c) in sty.items():
    s = S_te[n]
    order = np.argsort(-s)
    cum = np.cumsum(y_te.values[order]) / y_te.sum()
    ks = np.arange(1, len(s) + 1) / len(s) * 1000
    ax.plot(ks, cum, ls=ls, color=c, lw=1.3, label=n)
ax.axvline(49.9, color="black", lw=0.6, ls=(0, (1, 2)))
ax.text(51, 0.35, "prevalence\n(49.9 per 1,000)", fontsize=6)
ax.set(xlim=(0, 120), ylim=(0, 1.02), xlabel="Alerts raised per 1,000 records (top-scored first)", ylabel="Share of attacks caught")
ax.legend(fontsize=6.3, loc="lower right")
plt.tight_layout(pad=0.4)
plt.savefig(f"{OUT}/t1_alert_budget.png", dpi=300)
plt.close()

# score distributions
fig, ax = plt.subplots(3, 1, figsize=(W, 4.2))
for a, n in zip(ax, ["Random Forest", "XGBoost", "Isolation Forest"]):
    s = S_te[n]
    bins = np.linspace(s.min(), s.max(), 40)
    a.hist(s[y_te.values == 0], bins=bins, color="#999999", alpha=0.8, label="Normal")
    a.hist(s[y_te.values == 1], bins=bins, histtype="step", color="black", lw=1.2, label="Malicious")
    a.axvline(T[n], color="black", ls="--", lw=0.8)
    a.set_yscale("log")
    a.set_title(n, fontsize=7.5)
    a.tick_params(labelsize=6.5)
ax[0].legend(fontsize=6)
ax[2].set_xlabel("Model score (dashed line = validation-selected threshold)")
plt.tight_layout(pad=0.4)
plt.savefig(f"{OUT}/s1_scores.png", dpi=300)
plt.close()

# calibration
fig, ax = plt.subplots(figsize=(W, 2.7))
bri = []
for n, (ls, c) in [("Random Forest", sty["Random Forest"]), ("XGBoost", sty["XGBoost"]), ("MLP", sty["MLP"])]:
    pt, pp = calibration_curve(y_te, S_te[n], n_bins=10, strategy="quantile")
    ax.plot(pp, pt, marker="o", ms=2.5, ls=ls, color=c, lw=1.1, label=n)
    bri.append([n, f"{brier_score_loss(y_te, S_te[n]):.4f}"])
ax.plot([0, 1], [0, 1], color="black", lw=0.6, ls=(0, (1, 2)))
ax.set(xlabel="Mean predicted probability", ylabel="Observed malicious fraction")
ax.legend(fontsize=6.5)
plt.tight_layout(pad=0.4)
plt.savefig(f"{OUT}/c1_calibration.png", dpi=300)
plt.close()
R["brier"] = bri
print(bri)

# SHAP beeswarm (XGBoost)
px = models["XGBoost"].named_steps["prep"]
fn = [f.split("__", 1)[1] for f in px.get_feature_names_out()]
Xt = px.transform(X_te)
Xt = Xt.toarray() if hasattr(Xt, "toarray") else Xt
sv = shap.TreeExplainer(models["XGBoost"].named_steps["clf"]).shap_values(Xt)
plt.figure(figsize=(W, 2.9))
shap.summary_plot(sv, Xt, feature_names=fn, show=False, plot_size=None, max_display=8, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("g", ["#c8c8c8", "#000000"]))
fig = plt.gcf()
fig.set_size_inches(W, 2.9)
for a in fig.axes:
    a.tick_params(labelsize=6.5)
    a.xaxis.label.set_size(7)
plt.tight_layout(pad=0.4)
plt.savefig(f"{OUT}/h1_shap_beeswarm.png", dpi=300)
plt.close()

# permutation importance (RF, test, average precision)
pi = permutation_importance(models["Random Forest"], X_te, y_te, scoring="average_precision", n_repeats=10, random_state=SEED, n_jobs=1)
R["perm"] = [[c, f"{m:.3f}", f"{s:.3f}"] for c, m, s in sorted(zip(X_te.columns, pi.importances_mean, pi.importances_std), key=lambda t: -t[1])]
print(R["perm"])

# subgroup analysis (RF)
pred = (S_te["Random Forest"] >= T["Random Forest"]).astype(int)
d = X_te.copy()
d["y"] = y_te.values
d["p"] = pred
sub = []
def grp(name, mask):
    g = d[mask]
    tp = ((g.y == 1) & (g.p == 1)).sum()
    fn_ = ((g.y == 1) & (g.p == 0)).sum()
    fp = ((g.y == 0) & (g.p == 1)).sum()
    rec = tp / (tp + fn_) if tp + fn_ else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    sub.append([name, str(len(g)), str(int(g.y.sum())), "—" if np.isnan(rec) else f"{rec:.3f}", "—" if np.isnan(prec) else f"{prec:.3f}", str(int(fp)), str(int(fn_))])
for pname in ["TCP", "UDP", "ICMP"]:
    grp(f"Protocol = {pname}", d.Protocol == pname)
grp("Failed_Logins = 0", d.Failed_Logins == 0)
grp("Failed_Logins = 1", d.Failed_Logins == 1)
grp("Failed_Logins = 2", d.Failed_Logins == 2)
grp("Failed_Logins ≥ 3", d.Failed_Logins >= 3)
R["subgroup"] = sub
[print(x) for x in sub]

R["times"] = {k: [round(v[0], 3), round(v[1], 4)] for k, v in times.items()}
json.dump(R, open("extra_a.json", "w"), indent=1, ensure_ascii=False)
print("A done")