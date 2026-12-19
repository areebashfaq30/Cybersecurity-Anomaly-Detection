import json
from common import *

SEED = 42
X_tr, X_va, X_te, y_tr, y_va, y_te = make_split(SEED)
pos_w = (y_tr == 0).sum() / (y_tr == 1).sum()
R = {}
sty = {"Random Forest": ("-", "black"), "XGBoost": ("--", "#444444"), "SVM (RBF)": ("-.", "#777777"), "MLP": (":", "black"), "Isolation Forest": ("-", "#999999")}

# learning curve (training fraction), 3 subsamples each, test PR-AUC
fracs = [0.05, 0.10, 0.20, 0.40, 0.70, 1.00]
LC = {n: [] for n in sty}
for f in fracs:
    vals = {n: [] for n in sty}
    for rep in range(3):
        if f < 1:
            idx, _ = train_test_split(np.arange(len(y_tr)), train_size=f, stratify=y_tr, random_state=rep)
        else:
            idx = np.arange(len(y_tr))
        Xs, ys = X_tr.iloc[idx], y_tr.iloc[idx]
        pw = (ys == 0).sum() / (ys == 1).sum()
        ms = make_models(rep, pw)
        for n, m in ms.items():
            m.fit(Xs, ys)
            vals[n].append(average_precision_score(y_te, score(m, X_te)))
        iso = make_if(rep).fit(Xs)
        vals["Isolation Forest"].append(average_precision_score(y_te, if_score(iso, X_te)))
        if f == 1: break
    for n in sty: LC[n].append((np.mean(vals[n]), np.std(vals[n])))
    print("frac", f)
fig, ax = plt.subplots(figsize=(W, 2.7))
ns = [int(round(f * len(y_tr))) for f in fracs]
for n, (ls, c) in sty.items():
    m = np.array([v[0] for v in LC[n]])
    s = np.array([v[1] for v in LC[n]])
    ax.errorbar(ns, m, yerr=s, ls=ls, color=c, lw=1.2, capsize=1.5, elinewidth=0.6, label=n)
ax.set_xscale("log")
ax.set(xlabel="Training records (log scale; malicious ≈ 5%)", ylabel="Test PR-AUC", ylim=(0.5, 1.0))
ax.legend(fontsize=6.3, loc="lower right")
plt.tight_layout(pad=0.4)
plt.savefig(f"{OUT}/l1_learning.png", dpi=300)
plt.close()
R["learning"] = {n: [[round(a, 3), round(b, 3)] for a, b in LC[n]] for n in LC}
R["learning_n"] = ns

# fitted models (seed 42)
models = make_models(SEED, pos_w)
T = {}
for n, m in models.items():
    m.fit(X_tr, y_tr)
    T[n] = best_thr(y_va, score(m, X_va))
iso = make_if(SEED).fit(X_tr)
T["Isolation Forest"] = best_thr(y_va, if_score(iso, X_va))
all_m = {**models, "Isolation Forest": iso}

# noise robustness: multiplicative Gaussian jitter on numeric test features
levels = [0.0, 0.05, 0.10, 0.25, 0.50]
sd = X_tr[num_cols].std()
NR = {n: [] for n in sty}
for lv in levels:
    vals = {n: [] for n in sty}
    for rep in range(5):
        rng = np.random.RandomState(100 + rep)
        Xn = X_te.copy()
        if lv > 0:
            for c in num_cols:
                Xn[c] = np.clip(Xn[c] + rng.normal(0, lv * sd[c], len(Xn)), 0, None)
        for n, m in all_m.items():
            s = if_score(m, Xn) if n == "Isolation Forest" else score(m, Xn)
            vals[n].append(average_precision_score(y_te, s))
        if lv == 0: break
    for n in sty: NR[n].append((np.mean(vals[n]), np.std(vals[n])))
    print("noise", lv)
fig, ax = plt.subplots(figsize=(W, 2.6))
for n, (ls, c) in sty.items():
    m = np.array([v[0] for v in NR[n]])
    s = np.array([v[1] for v in NR[n]])
    ax.errorbar([l * 100 for l in levels], m, yerr=s, ls=ls, color=c, lw=1.2, capsize=1.5, elinewidth=0.6, marker="o", ms=2.5, label=n)
ax.set(xlabel="Gaussian noise added to test features (% of training std)", ylabel="Test PR-AUC")
ax.legend(fontsize=6.3, loc="lower left")
plt.tight_layout(pad=0.4)
plt.savefig(f"{OUT}/n1_noise.png", dpi=300)
plt.close()
R["noise"] = [[n] + [f"{v[0]:.3f}" for v in NR[n]] for n in sty]
R["noise_levels"] = levels

# Isolation Forest sensitivity (validation PR-AUC)
sens = []
for ne in [100, 300, 500]:
    for ms_ in [256, 1024, "auto"]:
        m = make_if(SEED, n_estimators=ne, max_samples=ms_).fit(X_tr)
        sv_ = average_precision_score(y_va, if_score(m, X_va))
        st = average_precision_score(y_te, if_score(m, X_te))
        sens.append([str(ne), str(ms_), f"{sv_:.3f}", f"{st:.3f}"])
R["if_sens"] = sens
print(sens)

# fully unsupervised operating point (no labels at all)
unsup = []
for cont in ["auto", 0.0499, 0.03, 0.08]:
    m = make_if(SEED, contamination=cont).fit(X_tr)
    pred = (m.predict(X_te) == -1).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred, labels=[0, 1]).ravel()
    unsup.append([str(cont), f"{precision_score(y_te, pred, zero_division=0):.3f}", f"{recall_score(y_te, pred):.3f}", f"{f1_score(y_te, pred):.3f}", str(fp), str(fn)])
# validation-calibrated for comparison
s_te = if_score(iso, X_te)
mm = metrics(y_te, s_te, T["Isolation Forest"])
unsup.append(["val-calibrated threshold", f"{mm['Precision']:.3f}", f"{mm['Recall']:.3f}", f"{mm['F1']:.3f}", str(mm['FP']), str(mm['FN'])])
R["if_unsup"] = unsup
[print(u) for u in unsup]
json.dump(R, open("extra_b2.json", "w"), indent=1, ensure_ascii=False)
print("B2 done")