import numpy as np
import pandas as pd
import os
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (average_precision_score, precision_recall_curve, roc_curve,
                             roc_auc_score, confusion_matrix)
from xgboost import XGBClassifier
import shap

plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 8, "text.color": "black",
                     "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
                     "axes.edgecolor": "black", "axes.grid": True, "grid.alpha": 0.25,
                     "figure.dpi": 100})
OUT = "ieee_figs"
os.makedirs(OUT, exist_ok=True)
W = 3.45  # IEEE column width (in)

# Fig. 1 methodology diagram
def box(ax, x, y, w, h, text, fc="#ffffff", fs=7.2, bold=False):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015", fc=fc, ec="black", lw=0.9)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="black",
            fontweight="bold" if bold else "normal", linespacing=1.15)

def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8, lw=0.9, color="black"))

fig, ax = plt.subplots(figsize=(W, 5.6))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")
ax.grid(False)
cx, bw = 0.06, 0.88
steps = [
    (0.915, 0.075, "Kaggle network-log CSV\n25,000 rows, 6 columns (Is_Malicious = 4.988%)", "#f2f2f2"),
    (0.795, 0.085, "1. Data audit\nmissing values, duplicates, class ratio,\ntarget-proxy (leakage) check", "#ffffff"),
    (0.675, 0.085, "2. Stratified split 70 / 15 / 15\ntrain  |  validation  |  test (evaluation)", "#ffffff"),
    (0.555, 0.085, "3. Training-only preprocessing\none-hot (Protocol) + standard scaling", "#ffffff"),
]
for y, h, t, fc in steps:
    box(ax, cx, y, bw, h, t, fc=fc)
for (y1, h1, *_), (y2, h2, *_) in zip(steps[:-1], steps[1:]):
    arrow(ax, 0.5, y1, 0.5, y2 + h2)

# branches
by, bh = 0.385, 0.125
box(ax, 0.03, by, 0.56, bh, "4a. Supervised (labels used)\nRandom Forest, XGBoost,\nSVM (RBF), MLP\n3-fold CV tuning on train, PR-AUC", "#e8e8e8", fs=6.8)
box(ax, 0.63, by, 0.34, bh, "4b. Unsupervised\nIsolation Forest\n(fitted without labels)", "#e8e8e8", fs=6.8)
arrow(ax, 0.30, 0.555, 0.30, by + bh)
arrow(ax, 0.80, 0.555, 0.80, by + bh)
box(ax, cx, 0.285, bw, 0.065, "5. Alert threshold chosen on validation set (max F1)", fs=7.0)
arrow(ax, 0.30, by, 0.38, 0.35)
arrow(ax, 0.80, by, 0.62, 0.35)
box(ax, cx, 0.17, bw, 0.075, "6. Single evaluation on untouched test set\nPR-AUC (primary), precision, recall, F1,\nROC-AUC, FPR, confusion matrix, runtime", fs=6.9)
arrow(ax, 0.5, 0.285, 0.5, 0.245)
box(ax, cx, 0.012, bw, 0.118, "7. Analysis\n10-split stability and paired tests,\nfeature importance / SHAP,\nfeature ablation, class-weight vs. SMOTE,\nerror analysis", fs=6.9, fc="#f2f2f2")
arrow(ax, 0.5, 0.17, 0.5, 0.13)
plt.savefig(f"{OUT}/fig1_methodology.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
plt.close()

# refit models (best params from notebook tuning)
df = pd.read_csv("cybersecurity_network_logs.csv")
TARGET = "Is_Malicious"
cat_cols = ["Protocol"]
num_cols = ["Packet_Size_Bytes", "Connection_Duration_ms", "Failed_Logins", "Geo_Distance_km"]
X = df.drop(columns=TARGET)
y = df[TARGET]
SEED = 42
X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)
prep = lambda: ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols), ("num", StandardScaler(), num_cols)])
pos_w = (y_tr == 0).sum() / (y_tr == 1).sum()
models = {
    "Random Forest": Pipeline([("prep", prep()), ("clf", RandomForestClassifier(n_estimators=200, min_samples_leaf=3, max_depth=None, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED))]),
    "XGBoost": Pipeline([("prep", prep()), ("clf", XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, scale_pos_weight=pos_w, eval_metric="aucpr", tree_method="hist", n_jobs=-1, random_state=SEED))]),
    "SVM (RBF)": Pipeline([("prep", prep()), ("clf", SVC(kernel="rbf", C=0.5, gamma=0.1, class_weight="balanced", random_state=SEED))]),
    "MLP": Pipeline([("prep", prep()), ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-4, max_iter=300, early_stopping=True, random_state=SEED))]),
}
with open("outputs/selected_parameters.json") as file:
    selected_params = json.load(file)
for name, model in models.items():
    key = "MLP (ANN)" if name == "MLP" else name
    model.set_params(**selected_params[key])

def score(m, X_):
    return m.predict_proba(X_)[:, 1] if hasattr(m, "predict_proba") else m.decision_function(X_)
def best_thr(yt, s):
    p, r, t = precision_recall_curve(yt, s)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return t[int(np.argmax(f1))]

scores, thrs = {}, {}
for n, m in models.items():
    m.fit(X_tr, y_tr)
    scores[n] = score(m, X_te)
    thrs[n] = best_thr(y_va, score(m, X_va))
iso = Pipeline([("prep", prep()), ("iso", IsolationForest(n_estimators=300, random_state=SEED, n_jobs=-1))]).fit(X_tr)
scores["Isolation Forest"] = -iso.score_samples(X_te)
thrs["Isolation Forest"] = best_thr(y_va, -iso.score_samples(X_va))
for n, s in scores.items():
    print(n, round(average_precision_score(y_te, s), 4), round(roc_auc_score(y_te, s), 4))

# Fig. 2 PR + ROC
styles = {"Random Forest": ("-", "black"), "XGBoost": ("--", "#444444"), "SVM (RBF)": ("-.", "#777777"),
          "MLP": (":", "black"), "Isolation Forest": ("-", "#999999")}
fig, ax = plt.subplots(2, 1, figsize=(W, 4.9))
for n, s in scores.items():
    ls, c = styles[n]
    p, r, _ = precision_recall_curve(y_te, s)
    ax[0].plot(r, p, ls=ls, color=c, lw=1.3 if n != "Isolation Forest" else 1.6, label=f"{n} (AP={average_precision_score(y_te, s):.3f})")
    f, t, _ = roc_curve(y_te, s)
    ax[1].plot(f, t, ls=ls, color=c, lw=1.3 if n != "Isolation Forest" else 1.6, label=f"{n} (AUC={roc_auc_score(y_te, s):.3f})")
ax[0].axhline(y_te.mean(), color="black", lw=0.6, ls=(0, (1, 2)), label="No skill (0.050)")
ax[0].set(xlabel="Recall", ylabel="Precision", title="(a) Precision-recall curves (test set)")
ax[1].plot([0, 1], [0, 1], color="black", lw=0.6, ls=(0, (1, 2)))
ax[1].set(xlabel="False positive rate", ylabel="True positive rate", title="(b) ROC curves (test set)")
ax[0].legend(fontsize=6.3, loc="lower left")
ax[1].legend(fontsize=6.3, loc="lower right")
plt.tight_layout()
plt.savefig(f"{OUT}/fig2_pr_roc.png", dpi=300)
plt.close()

# Fig. 3 confusion matrices
names = ["Random Forest", "XGBoost", "SVM (RBF)", "MLP", "Isolation Forest"]
fig, axes = plt.subplots(2, 3, figsize=(W, 2.9))
for ax_, n in zip(axes.ravel(), names):
    pred = (scores[n] >= thrs[n]).astype(int)
    cm = confusion_matrix(y_te, pred, labels=[0, 1])
    ax_.imshow(np.log10(cm + 1), cmap="Greys", vmin=0, vmax=4.4)
    for i in range(2):
        for j in range(2):
            v = cm[i, j]
            ax_.text(j, i, f"{v}", ha="center", va="center", fontsize=8,
                     color="white" if np.log10(v + 1) > 2.6 else "black")
    ax_.set_xticks([0, 1], ["N", "M"], fontsize=7)
    ax_.set_yticks([0, 1], ["N", "M"], fontsize=7)
    ax_.set_title(n, fontsize=7)
    ax_.grid(False)
    ax_.set_xlabel("Predicted", fontsize=6.5, labelpad=1)
    ax_.set_ylabel("Actual", fontsize=6.5, labelpad=1)
axes.ravel()[-1].axis("off")
plt.tight_layout(pad=0.4)
plt.savefig(f"{OUT}/fig3_confusion.png", dpi=300)
plt.close()

# Fig. 4 feature importance
prep_f = models["XGBoost"].named_steps["prep"]
fn = [f.split("__", 1)[1] for f in prep_f.get_feature_names_out()]
Xt = prep_f.transform(X_te)
Xt = Xt.toarray() if hasattr(Xt, "toarray") else Xt
sv = shap.TreeExplainer(models["XGBoost"].named_steps["clf"]).shap_values(Xt)
imp = pd.DataFrame({"Random Forest (impurity)": models["Random Forest"].named_steps["clf"].feature_importances_,
                    "XGBoost (gain)": models["XGBoost"].named_steps["clf"].feature_importances_,
                    "XGBoost (mean |SHAP|)": np.abs(sv).mean(0)}, index=fn)
imp = imp / imp.sum()
# merge one-hot Protocol columns
imp.loc["Protocol"] = imp.loc[[f for f in fn if f.startswith("Protocol_")]].sum()
imp = imp.drop([f for f in fn if f.startswith("Protocol_")]).sort_values("XGBoost (mean |SHAP|)")
imp.to_csv(f"{OUT}/importance_table.csv")
print(imp.round(4))
fig, ax = plt.subplots(figsize=(W, 2.5))
idx = np.arange(len(imp))
h = 0.26
for k, (col, hatch, fc) in enumerate(zip(imp.columns, ["", "////", "...."], ["#222222", "#ffffff", "#bbbbbb"])):
    ax.barh(idx + (k - 1) * h, imp[col].values, h, label=col, color=fc, edgecolor="black", hatch=hatch, lw=0.6)
ax.set_yticks(idx, imp.index, fontsize=7)
ax.set_xlabel("Normalised importance (sums to 1 per method)")
ax.legend(fontsize=6.3, loc="lower right")
plt.tight_layout()
plt.savefig(f"{OUT}/fig4_importance.png", dpi=300)
plt.close()
print("done")