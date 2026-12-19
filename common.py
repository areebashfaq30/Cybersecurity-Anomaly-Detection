import numpy as np
import pandas as pd
import os
import time
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             confusion_matrix, precision_score, recall_score, f1_score)
from xgboost import XGBClassifier

plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 8, "text.color": "black",
                     "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
                     "axes.edgecolor": "black", "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 100})
W = 3.45
OUT = "ieee_figs"
os.makedirs(OUT, exist_ok=True)
RES = "outputs"
os.makedirs(RES, exist_ok=True)

TARGET = "Is_Malicious"
cat_cols = ["Protocol"]
num_cols = ["Packet_Size_Bytes", "Connection_Duration_ms", "Failed_Logins", "Geo_Distance_km"]
df = pd.read_csv("cybersecurity_network_logs.csv")

def make_split(seed):
    X = df.drop(columns=TARGET)
    y = df[TARGET]
    a, tmp, ya, ytmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=seed)
    b, c, yb, yc = train_test_split(tmp, ytmp, test_size=0.50, stratify=ytmp, random_state=seed)
    return a, b, c, ya, yb, yc

def prep():
    return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
                              ("num", StandardScaler(), num_cols)])

def make_models(seed, pos_w):
    models = {
        "Random Forest": Pipeline([("prep", prep()), ("clf", RandomForestClassifier(n_estimators=200, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=-1, random_state=seed))]),
        "XGBoost": Pipeline([("prep", prep()), ("clf", XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, scale_pos_weight=pos_w, eval_metric="aucpr", tree_method="hist", n_jobs=-1, random_state=seed))]),
        "SVM (RBF)": Pipeline([("prep", prep()), ("clf", SVC(kernel="rbf", C=0.5, gamma=0.1, class_weight="balanced", random_state=seed))]),
        "MLP": Pipeline([("prep", prep()), ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-4, max_iter=300, early_stopping=True, random_state=seed))]),
    }

    with open("outputs/selected_parameters.json") as file:
        selected_params = json.load(file)
    for name, model in models.items():
        key = "MLP (ANN)" if name == "MLP" else name
        model.set_params(**selected_params[key])
    return models

def make_if(seed, n_estimators=300, max_samples="auto", contamination="auto"):
    return Pipeline([("prep", prep()), ("iso", IsolationForest(n_estimators=n_estimators, max_samples=max_samples, contamination=contamination, random_state=seed, n_jobs=-1))])

def score(m, X):
    if hasattr(m, "predict_proba"):
        return m.predict_proba(X)[:, 1]
    if hasattr(m, "decision_function"):
        return m.decision_function(X)
    return -m.score_samples(X)

def if_score(m, X):
    return -m.score_samples(X)

def best_thr(yt, s):
    p, r, t = precision_recall_curve(yt, s)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return t[int(np.argmax(f1))]

def metrics(yt, s, thr):
    pred = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
    return {"PR_AUC": average_precision_score(yt, s), "ROC_AUC": roc_auc_score(yt, s),
            "Precision": precision_score(yt, pred, zero_division=0), "Recall": recall_score(yt, pred, zero_division=0),
            "F1": f1_score(yt, pred, zero_division=0), "FP": fp, "FN": fn, "TP": tp, "TN": tn}