# NS312: Cybersecurity Anomaly Detection

Comparative evaluation of supervised learning and unsupervised anomaly detection for imbalanced cybersecurity network logs.

## Dataset

The supplied CSV contains 25,000 network records, with protocol, packet size, connection duration, failed logins and geographic distance as features. `Is_Malicious` is the binary target; approximately 5% of records are malicious. Dataset provenance and redistribution permission have not been verified. Keep the repository private until permission is confirmed.

## Methodology

- Stratified 70/15/15 training, validation and test split (main seed 42).
- Training-only preprocessing and cross-validation; validation-based alert thresholds.
- Random Forest, XGBoost, SVM, MLP, Isolation Forest and simple baselines.
- Average precision (labelled PR_AUC), ROC-AUC, precision, recall and F1.
- SHAP, feature ablation, SMOTE, repeated splits and additional robustness experiments.

## Setup and execution

From the repository root, create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

Install dependencies and start Jupyter:

```bash
python -m pip install -r requirements.txt
python -m jupyter notebook
```

Open `NS312_refactored.ipynb`, restart the kernel and run all cells in order. Keep the CSV beside the notebook. The notebook writes the helper scripts included here and runs them in the required order. Do not run the helper scripts before their prerequisite outputs exist.

## Files

| File | Purpose |
| --- | --- |
| `NS312_refactored.ipynb` | Main experimental workflow |
| `cybersecurity_network_logs.csv` | Dataset |
| `make_figs.py` | Paper figures |
| `common.py` | Shared utilities |
| `extra_a.py`, `extra_b1.py`, `extra_b2.py` | Additional evaluation and robustness experiments |
| `extra_c.py`, `extra_d1.py`, `extra_d2.py` | Extra detectors, prevalence and ensembles |
| `requirements.txt` | Dependencies |
| `outputs/` | Generated tables and version information |
| `ieee_figs/` | Generated paper figures |

## Results and limitations

Run the notebook to produce fresh results. Generated outputs are ignored by Git by default. The archive has been checked for Python syntax and dataset presence, but the complete experiments have not been rerun. Dependency versions are not a tested lockfile; the notebook records installed package versions at runtime.

Repeated random splits overlap and are not independent external validation. Isolation Forest uses validation labels for threshold selection despite fitting without labels. Strong feature-label relationships may limit generalization to real-world network data.
