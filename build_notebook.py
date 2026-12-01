"""I keep the editable notebook cells in this file.

I run python build_notebook.py to regenerate credit_scoring_dfo.ipynb.
"""
import json
from pathlib import Path

cells = []


def md(src):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)})


def code(src):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": src.strip("\n").splitlines(keepends=True)})


md(r'''
# Credit scoring with XGBoost and Dispersive Flies Optimisation

**COMP1818 Artificial Intelligence Applications coursework**

I wanted to see whether Dispersive Flies Optimisation (DFO), the swarm method from Week 6, could tune XGBoost better than grid search and random search on the German Credit dataset.

I start with two trivial baselines, logistic regression, random forest and default XGBoost. I then give each tuning method the same evaluation budget. I choose thresholds from the dataset's 5:1 cost matrix, evaluate on held-out applicants and use SHAP and subgroup error rates to look more closely at the DFO model.

I ran all the cells with `QUICK = False` for the figures in my report. The notebook saves plots as PDFs in `figures/` and tables as CSV and LaTeX in `results/`.

**Main references**
- Hofmann, H. (1994). [Statlog (German Credit Data)](https://doi.org/10.24432/C5NC77). UCI Machine Learning Repository. I use the [OpenML copy](https://www.openml.org/d/31).
- Lessmann, S., Baesens, B., Seow, H.-V., and Thomas, L. C. (2015). [Benchmarking state-of-the-art classification algorithms for credit scoring](https://doi.org/10.1016/j.ejor.2015.05.030).
- al-Rifaie, M. M. (2014). [Dispersive Flies Optimisation](https://doi.org/10.15439/2014F142).
- Chen, T., and Guestrin, C. (2016). [XGBoost](https://doi.org/10.1145/2939672.2939785).
- Lundberg, S. M., and Lee, S.-I. (2017). [A Unified Approach to Interpreting Model Predictions](https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html).
''')

md(r'''
## 0. Setup

I put the main experiment settings in this cell. I use `QUICK = True` for a short run with fewer candidate evaluations and seeds. I record my library versions here to make the full run easier to reproduce.
''')

code(r'''
# %pip install -q numpy pandas scikit-learn xgboost matplotlib

import os, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
import xgboost as xgb
from xgboost import XGBClassifier
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, accuracy_score, balanced_accuracy_score,
                             f1_score, recall_score, precision_score, roc_curve)

warnings.filterwarnings("ignore", category=UserWarning)

# Settings I used for the experiment
QUICK = False          # I set this to True for a shorter test run
SEED = 42              # I use this seed for the data split, folds and models
N_EVALS = 40 if QUICK else 160       # Candidate budget per tuner and seed
N_SEEDS = 1 if QUICK else 3          # Repeats for random search and DFO
RUN_DELTA_STUDY = not QUICK          # I run the disturbance study with the full budget
TUNE_FOLDS = 3                       # Folds I use to score each candidate
N_BOOT = 300 if QUICK else 1000      # Resamples I use for the test intervals

os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight", "font.size": 10})
print(f"numpy {np.__version__} | pandas {pd.__version__} | scikit-learn {sklearn.__version__} | xgboost {xgb.__version__}")
''')

md(r'''
## 1. The data

I load version 1 of OpenML `credit-g`. Each row describes one applicant and is labelled good or bad credit risk. I code bad risk as 1 because I want to measure how well the model catches it. If OpenML cannot be reached, I load the identical ARFF copy kept in `data/` instead.
''')

code(r'''
def load_credit_g():
    try:
        data = fetch_openml("credit-g", version=1, as_frame=True)
        return data.data.copy(), data.target
    except Exception as err:                     # I fall back to my copy of the same file
        from scipy.io import arff
        path = "data/dataset_31_credit-g.arff"
        if not os.path.exists(path):             # In Colab, I download the copy from my repository
            import urllib.request
            os.makedirs("data", exist_ok=True)
            urllib.request.urlretrieve("https://raw.githubusercontent.com/s-arifin/"
                                       "comp1818_Credit-Scoring-with-XGBoost/main/" + path, path)
        print(f"OpenML unavailable ({type(err).__name__}), so I load {path}")
        raw, meta = arff.loadarff(path)
        frame = pd.DataFrame(raw)
        for col in meta.names():
            kind, categories = meta[col]
            if kind == "nominal":
                frame[col] = pd.Categorical(frame[col].map(bytes.decode), categories=categories)
        return frame.drop(columns="class"), frame["class"]

X, target = load_credit_g()
y = (target == "bad").astype(int).rename("bad")   # I encode bad risk as 1 and good risk as 0

cat_cols = X.select_dtypes(include=["category", "object"]).columns.tolist()
num_cols = [c for c in X.columns if c not in cat_cols]

print(f"{X.shape[0]} applicants, {X.shape[1]} features "
      f"({len(num_cols)} numeric, {len(cat_cols)} categorical)")
print(y.value_counts().rename(index={0: "good (0)", 1: "bad (1)"}).to_string())
X.head()
''')

code(r'''
fig, axes = plt.subplots(1, 2, figsize=(8.5, 3))
counts = y.value_counts().sort_index()
axes[0].bar(["good (0)", "bad (1)"], counts.values, color=["#4C72B0", "#DD8452"])
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 10, f"{v} ({v / len(y):.0%})", ha="center")
axes[0].set_ylabel("Applicants"); axes[0].set_title("(a) Class balance"); axes[0].set_ylim(0, 800)
for label, colour in [(0, "#4C72B0"), (1, "#DD8452")]:
    axes[1].hist(X.loc[y == label, "credit_amount"], bins=30, alpha=0.6, color=colour,
                 label="good" if label == 0 else "bad")
axes[1].set_xlabel("Credit amount (Deutsche Mark)"); axes[1].set_ylabel("Applicants")
axes[1].set_title("(b) Loan size by outcome"); axes[1].legend()
plt.tight_layout(); plt.savefig("figures/fig1_data_overview.pdf"); plt.show()
''')

md(r'''
### The cost matrix

I use the costs supplied with the dataset.

| Actual risk | Predict good | Predict bad |
| --- | ---: | ---: |
| Good | 0 | 1 |
| Bad | 5 | 0 |

Approving a bad risk costs five times as much as rejecting a good risk. If `p` is a calibrated bad-risk probability, approving costs `5p` in expectation and rejecting costs `1 - p`. The costs meet at `p = 1/6`, so I use that value as a reference point.
''')

code(r'''
COST_FN = 5   # Cost when I approve an applicant labelled bad
COST_FP = 1   # Cost when I reject an applicant labelled good
BAYES_THRESHOLD = COST_FP / (COST_FP + COST_FN)   # Cutoff for calibrated probabilities

def cost_per_applicant(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    fn = np.sum((y_true == 1) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    return (COST_FN * fn + COST_FP * fp) / len(y_true)

print(f"Theoretical cost-minimising threshold: {BAYES_THRESHOLD:.3f}")
''')

md(r'''
## 2. Train and test split

I use a stratified 80/20 split with a fixed seed. I train, tune and choose thresholds on the training data, then evaluate on the held-out test set. I fit the scaler and encoder inside each training fold.
''')

code(r'''
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)
cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_tune = StratifiedKFold(n_splits=TUNE_FOLDS, shuffle=True, random_state=SEED)
print(f"train: {len(X_train)} (bad rate {y_train.mean():.2f}) | test: {len(X_test)} (bad rate {y_test.mean():.2f})")

def make_preprocessor():
    # I fit the scaler and encoder on the training fold inside each pipeline.
    return ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)])

def make_pipeline(model):
    return Pipeline([("prep", make_preprocessor()), ("model", model)])
''')

md(r'''
## 3. Baselines and standard models

I start with random scores and a classifier that always predicts good. The always-good classifier reaches 70% accuracy and catches no bad risks. Logistic regression gives me a simple learned baseline. I also include a 500-tree random forest and XGBoost with its default hyperparameters.
''')

code(r'''
class CoinFlip(ClassifierMixin, BaseEstimator):
    """Uniform random scores for the coin-flip baseline."""
    def __init__(self, random_state=None):
        self.random_state = random_state
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.rng_ = np.random.default_rng(self.random_state)
        return self
    def predict_proba(self, X):
        p = self.rng_.random(len(X))
        return np.column_stack([1 - p, p])
    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

def xgb_model(**params):
    return XGBClassifier(eval_metric="logloss", tree_method="hist", n_jobs=2,
                         random_state=SEED, **params)

base_models = {
    "Coin flip": CoinFlip(random_state=SEED),
    "Always good (majority)": DummyClassifier(strategy="most_frequent"),
    "Logistic regression": LogisticRegression(max_iter=5000),
    "Random forest": RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=-1),
    "XGBoost (default)": xgb_model(),
}

cv_rows = []
for name, model in base_models.items():
    t0 = time.time()
    scores = cross_val_score(make_pipeline(model), X_train, y_train, cv=cv5, scoring="roc_auc")
    cv_rows.append({"Model": name, "CV ROC-AUC mean": scores.mean(), "CV ROC-AUC std": scores.std(),
                    "Seconds": time.time() - t0})
cv_table = pd.DataFrame(cv_rows)
cv_table.round(3)
''')

md(r'''
## 4. Hyperparameter tuning

I encode each candidate in the eight-dimensional unit cube and evaluate its mean ROC-AUC on the same three training folds. Grid search varies four coordinates and holds the other four at their defaults. I let random search and DFO vary all eight coordinates. Each method proposes up to `N_EVALS` candidates in a run.

For DFO I arrange the flies in a ring. I update each coordinate using the better ring neighbour, plus a uniformly scaled difference between the swarm leader and the current fly. I retain the best fly, redraw coordinates with probability Δ and redraw any coordinate that leaves the search space.
''')

code(r'''
# Each entry gives the name, bounds, scale and whether I round to an integer.
SPACE = [
    ("n_estimators",     50,    600,  "lin", True),
    ("max_depth",         2,      8,  "lin", True),
    ("learning_rate",   0.005,  0.3,  "log", False),
    ("subsample",        0.5,   1.0,  "lin", False),
    ("colsample_bytree", 0.3,   1.0,  "lin", False),
    ("min_child_weight", 0.5,  20.0,  "log", False),
    ("reg_lambda",       0.01, 20.0,  "log", False),
    ("gamma",            0.0,   5.0,  "lin", False),
]
DIM = len(SPACE)

def decode(u):
    """Map encoded coordinates to the XGBoost settings I evaluate."""
    params = {}
    for ui, (name, lo, hi, scale, is_int) in zip(np.clip(u, 0, 1), SPACE):
        v = np.exp(np.log(lo) + ui * (np.log(hi) - np.log(lo))) if scale == "log" else lo + ui * (hi - lo)
        params[name] = int(round(v)) if is_int else float(v)
    return params

def encode(params):
    """Put manually chosen grid settings into the encoded space."""
    u = []
    for name, lo, hi, scale, _ in SPACE:
        v = params[name]
        u.append((np.log(v) - np.log(lo)) / (np.log(hi) - np.log(lo)) if scale == "log" else (v - lo) / (hi - lo))
    return np.clip(np.array(u), 0, 1)

_cache = {}
def cv_auc(u):
    """Score an XGBoost candidate on the fixed training folds."""
    params = decode(u)
    key = tuple(round(v, 6) if isinstance(v, float) else v for v in params.values())
    if key not in _cache:
        pipe = make_pipeline(xgb_model(**params))
        _cache[key] = cross_val_score(pipe, X_train, y_train, cv=cv_tune, scoring="roc_auc").mean()
    return _cache[key]

t0 = time.time(); _ = cv_auc(np.full(DIM, 0.5)); print(f"one evaluation takes about {time.time() - t0:.2f} s")
''')

code(r'''
def grid_search(budget):
    """Vary four settings and keep the remaining values at their defaults.

    For my quick run, I take evenly spaced points from the full grid.
    """
    depths = [2, 3, 4, 6, 8]
    rates = [0.01, 0.05, 0.1, 0.3]
    trees = [100, 250, 400, 600]
    subsamples = [0.7, 1.0]
    fixed = dict(colsample_bytree=1.0, min_child_weight=1.0, reg_lambda=1.0, gamma=0.0)
    full = [dict(n_estimators=n, max_depth=d, learning_rate=r, subsample=s, **fixed)
            for d in depths for r in rates for n in trees for s in subsamples]
    keep = np.unique(np.linspace(0, len(full) - 1, min(budget, len(full))).round().astype(int))
    grid = [full[i] for i in keep]
    history = [cv_auc(encode(p)) for p in grid]
    best = int(np.argmax(history))
    return encode(grid[best]), history

def random_search(budget, seed):
    rng = np.random.default_rng(seed)
    points = rng.random((budget, DIM))
    history = [cv_auc(u) for u in points]
    return points[int(np.argmax(history))], history

def dfo(budget, seed, n_flies=10, delta=0.05):
    """Apply al-Rifaie’s DFO updates to maximise training-fold ROC-AUC."""
    rng = np.random.default_rng(seed)
    flies = rng.random((n_flies, DIM))
    fitness = np.array([cv_auc(f) for f in flies])
    history = list(fitness)
    while len(history) < budget:
        best = int(np.argmax(fitness))
        new = flies.copy()
        for i in range(n_flies):
            if i == best:
                continue                                    # I leave the best fly in place.
            left, right = (i - 1) % n_flies, (i + 1) % n_flies
            nb = left if fitness[left] > fitness[right] else right   # I use the better of the two ring neighbours.
            for d in range(DIM):
                if rng.random() < delta:                    # I redraw this coordinate when disturbance triggers.
                    new[i, d] = rng.random()
                else:
                    new[i, d] = flies[nb, d] + rng.random() * (flies[best, d] - flies[i, d])
                    if not 0 <= new[i, d] <= 1:             # I redraw any coordinate outside the unit interval.
                        new[i, d] = rng.random()
        for i in range(n_flies):
            if i == best or len(history) >= budget:
                continue
            flies[i] = new[i]
            fitness[i] = cv_auc(flies[i])
            history.append(fitness[i])
    best = int(np.argmax(fitness))
    return flies[best], history
''')

code(r'''
runs = []   # I save one entry per tuning run.
t_all = time.time()

t0 = time.time()
u, hist = grid_search(N_EVALS)
runs.append({"Method": "Grid search", "Seed": "-", "u": u, "history": hist, "seconds": time.time() - t0})
print(f"Grid search done: best CV AUC {max(hist):.4f}")

for s in range(N_SEEDS):
    t0 = time.time()
    u, hist = random_search(N_EVALS, seed=s)
    runs.append({"Method": "Random search", "Seed": s, "u": u, "history": hist, "seconds": time.time() - t0})
    t0 = time.time()
    u, hist = dfo(N_EVALS, seed=s)
    runs.append({"Method": "DFO", "Seed": s, "u": u, "history": hist, "seconds": time.time() - t0})
    print(f"seed {s}: random {max(runs[-2]['history']):.4f} | DFO {max(runs[-1]['history']):.4f}")

print(f"Tuning finished in {time.time() - t_all:.0f} s")
tuning_table = (pd.DataFrame([{"Method": r["Method"], "Seed": r["Seed"], "Best CV ROC-AUC": max(r["history"]),
                               "Seconds": r["seconds"]} for r in runs]))
tuning_summary = (tuning_table.groupby("Method", sort=False)["Best CV ROC-AUC"]
                  .agg(["mean", "std", "max"]).rename(columns={"mean": "Mean best CV AUC",
                  "std": "Std across seeds", "max": "Best of all runs"}))
tuning_summary.round(4)
''')

code(r'''
fig, ax = plt.subplots(figsize=(6, 3.4))
colours = {"Grid search": "#55A868", "Random search": "#4C72B0", "DFO": "#C44E52"}
for method in ["Grid search", "Random search", "DFO"]:
    curves = np.array([np.maximum.accumulate(r["history"]) for r in runs if r["Method"] == method])
    x = np.arange(1, curves.shape[1] + 1)
    ax.plot(x, curves.mean(axis=0), color=colours[method], label=method)
    if len(curves) > 1:
        ax.fill_between(x, curves.min(axis=0), curves.max(axis=0), color=colours[method], alpha=0.15)
ax.set_xlabel("Hyperparameter settings evaluated")
ax.set_ylabel(f"Best {TUNE_FOLDS}-fold CV ROC-AUC so far")
ax.set_title("Tuning progress (line = mean over seeds, band = min–max)")
ax.legend(); ax.grid(alpha=0.3)
plt.savefig("figures/fig2_tuning_convergence.pdf"); plt.show()
''')

md(r'''
### DFO's disturbance threshold Δ

I compare four values of Δ on the same two seeds and reuse the matching runs for Δ = 0.05. At Δ = 0, explicit disturbance is disabled. Random update steps and resets for out-of-bounds coordinates still occur.
''')

code(r'''
DELTAS = [0.0, 0.01, 0.05, 0.2]
delta_seeds = list(range(min(N_SEEDS, 2)))
delta_rows, delta_curves = [], {}
if RUN_DELTA_STUDY:
    t0 = time.time()
    for delta in DELTAS:
        curves = []
        for s in delta_seeds:
            if delta == 0.05:
                hist = next(r["history"] for r in runs if r["Method"] == "DFO" and r["Seed"] == s)
            else:
                _, hist = dfo(N_EVALS, seed=s, delta=delta)
            curves.append(np.maximum.accumulate(hist))
            delta_rows.append({"Delta": delta, "Seed": s, "Best CV ROC-AUC": max(hist)})
        delta_curves[delta] = np.array(curves)
    print(f"Delta study finished in {time.time() - t0:.0f} s")
    delta_table = (pd.DataFrame(delta_rows).groupby("Delta")["Best CV ROC-AUC"]
                   .agg(["mean", "std"]).rename(columns={"mean": "Mean best CV AUC", "std": "Std across seeds"}))
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for delta, curves in delta_curves.items():
        ax.plot(np.arange(1, curves.shape[1] + 1), curves.mean(axis=0), label=f"Δ = {delta}")
    ax.set_xlabel("Hyperparameter settings evaluated"); ax.set_ylabel("Best CV ROC-AUC so far (mean over seeds)")
    ax.set_title("Effect of DFO's disturbance threshold Δ"); ax.legend(); ax.grid(alpha=0.3)
    plt.savefig("figures/fig6_dfo_delta.pdf"); plt.show()
    display(delta_table.round(4))
else:
    delta_table = None
    print("Skipped (QUICK mode).")
''')

md(r'''
## 5. Choosing the decision threshold

I keep the best setting from each tuner. For every learned model, I use five-fold out-of-fold training scores to find the threshold with the lowest average cost, then carry that threshold over to the held-out test set.
''')

code(r'''
def best_run(method):
    return max((r for r in runs if r["Method"] == method), key=lambda r: max(r["history"]))

tuned = {f"XGBoost + {m}": decode(best_run(m)["u"]) for m in ["Grid search", "Random search", "DFO"]}
pd.DataFrame(tuned).T.round(3)
''')

code(r'''
thresholds = np.linspace(0.02, 0.9, 89)

def oof_probs(model):
    return cross_val_predict(make_pipeline(model), X_train, y_train, cv=cv5, method="predict_proba")[:, 1]

def best_threshold(p):
    costs = [cost_per_applicant(y_train, (p >= t).astype(int)) for t in thresholds]
    return float(thresholds[int(np.argmin(costs))]), costs

final_models = {
    "Coin flip": base_models["Coin flip"],
    "Always good (majority)": base_models["Always good (majority)"],
    "Logistic regression": base_models["Logistic regression"],
    "Random forest": base_models["Random forest"],
    "XGBoost (default)": base_models["XGBoost (default)"],
    **{name: xgb_model(**params) for name, params in tuned.items()},
}

chosen_threshold, cost_curves = {}, {}
for name, model in final_models.items():
    if name in ("Coin flip", "Always good (majority)"):
        chosen_threshold[name] = 0.5
        continue
    t, costs = best_threshold(oof_probs(model))
    chosen_threshold[name], cost_curves[name] = t, costs
pd.Series(chosen_threshold, name="Cost-optimal threshold (from training CV)").round(2)
''')

code(r'''
fig, ax = plt.subplots(figsize=(6, 3.4))
for name in ["Logistic regression", "XGBoost (default)", "XGBoost + DFO"]:
    ax.plot(thresholds, cost_curves[name], label=name)
ax.axvline(0.5, color="grey", ls="--", lw=1); ax.text(0.505, ax.get_ylim()[1] * 0.95, "0.5", color="grey")
ax.axvline(BAYES_THRESHOLD, color="black", ls=":", lw=1)
ax.text(BAYES_THRESHOLD + 0.005, ax.get_ylim()[1] * 0.95, "1/6")
ax.set_xlabel("Threshold on P(bad)"); ax.set_ylabel("Average cost per applicant")
ax.set_title("Cost vs threshold (out-of-fold, training set)"); ax.legend(); ax.grid(alpha=0.3)
plt.savefig("figures/fig3_cost_vs_threshold.pdf"); plt.show()
''')

md(r'''
## 6. Evaluation on the held-out test set

I refit each model on all 800 training applicants and score the held-out 200. I use ROC-AUC for ranking and check classification metrics and average cost at the thresholds used for decisions. I resample the test rows to calculate 95% bootstrap intervals.
''')

code(r'''
rng_boot = np.random.default_rng(SEED)
boot_idx = [rng_boot.integers(0, len(y_test), len(y_test)) for _ in range(N_BOOT)]
y_te = y_test.to_numpy()

def ci(metric, p_or_pred):
    vals = []
    for idx in boot_idx:
        if metric is roc_auc_score and len(np.unique(y_te[idx])) < 2:
            continue
        vals.append(metric(y_te[idx], p_or_pred[idx]))
    return np.percentile(vals, [2.5, 97.5])

rows, test_probs, fitted = [], {}, {}
for name, model in final_models.items():
    pipe = make_pipeline(model).fit(X_train, y_train)
    p = pipe.predict_proba(X_test)[:, 1]
    fitted[name], test_probs[name] = pipe, p
    t = chosen_threshold[name]
    pred_05, pred_t = (p >= 0.5).astype(int), (p >= t).astype(int)
    auc_lo, auc_hi = ci(roc_auc_score, p)
    cost_lo, cost_hi = ci(cost_per_applicant, pred_t)
    rows.append({
        "Model": name,
        "ROC-AUC": roc_auc_score(y_te, p), "AUC 95% CI": f"[{auc_lo:.3f}, {auc_hi:.3f}]",
        "Accuracy@0.5": accuracy_score(y_te, pred_05),
        "Cost@0.5": cost_per_applicant(y_te, pred_05),
        "Threshold": t,
        "Bal. acc.@t": balanced_accuracy_score(y_te, pred_t),
        "Recall(bad)@t": recall_score(y_te, pred_t, zero_division=0),
        "Precision(bad)@t": precision_score(y_te, pred_t, zero_division=0),
        "F1(bad)@t": f1_score(y_te, pred_t, zero_division=0),
        "Cost@t": cost_per_applicant(y_te, pred_t), "Cost 95% CI": f"[{cost_lo:.3f}, {cost_hi:.3f}]",
    })
results = pd.DataFrame(rows).set_index("Model")
results.round(3)
''')

code(r'''
fig, ax = plt.subplots(figsize=(4.6, 4.2))
for name in ["Coin flip", "Logistic regression", "Random forest", "XGBoost (default)", "XGBoost + DFO"]:
    fpr, tpr, _ = roc_curve(y_te, test_probs[name])
    ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y_te, test_probs[name]):.3f})",
            ls="--" if name == "Coin flip" else "-")
ax.plot([0, 1], [0, 1], color="grey", lw=0.8)
ax.set_xlabel("False positive rate (good applicants rejected)")
ax.set_ylabel("True positive rate (bad applicants caught)")
ax.set_title("ROC curves on the test set"); ax.legend(fontsize=8, loc="lower right")
plt.savefig("figures/fig4_roc_test.pdf"); plt.show()
''')

md(r'''
## 7. Explaining the DFO model with SHAP

I use XGBoost's built-in TreeSHAP calculation to measure the contribution of each encoded feature. A positive contribution raises the predicted log-odds of bad credit risk. I rank the features by their mean absolute contribution on the test set.
''')

code(r'''
explain_name = "XGBoost + DFO"
pipe = fitted[explain_name]
X_te_enc = pipe.named_steps["prep"].transform(X_test)
feature_names = pipe.named_steps["prep"].get_feature_names_out()
contribs = pipe.named_steps["model"].get_booster().predict(xgb.DMatrix(X_te_enc), pred_contribs=True)
shap_vals = contribs[:, :-1]                     # I omit the bias term in the final column.

importance = (pd.Series(np.abs(shap_vals).mean(axis=0), index=feature_names)
              .rename(lambda s: s.replace("num__", "").replace("cat__", ""))
              .sort_values(ascending=False))
top = importance.head(12)[::-1]

fig, ax = plt.subplots(figsize=(6, 3.8))
ax.barh(top.index, top.values, color="#C44E52")
ax.set_xlabel("Mean |SHAP value| (log-odds)"); ax.set_title(f"Most influential features ({explain_name}, test set)")
plt.savefig("figures/fig5_shap_importance.pdf"); plt.show()
importance.head(12).round(4)
''')

md(r'''
## 8. Subgroup error rates

I compare how often the DFO model rejects applicants, and how often it rejects applicants labelled good, by age and by the sex labels derived from `personal_status`. That field combines sex and marital status, so I interpret the coded groups cautiously. Some of the groups are small.
''')

code(r'''
p = test_probs[explain_name]
pred = (p >= chosen_threshold[explain_name]).astype(int)
groups = pd.DataFrame({
    "Age group": np.where(X_test["age"] < 25, "under 25", "25 and over"),
    "Sex": np.where(X_test["personal_status"].astype(str).str.startswith("female"), "female", "male"),
    "bad": y_te, "rejected": pred})

def group_table(col):
    g = groups.groupby(col)
    return pd.DataFrame({
        "Applicants": g.size(),
        "Actual bad rate": g["bad"].mean(),
        "Rejection rate": g["rejected"].mean(),
        "Good applicants wrongly rejected": g.apply(lambda d: d.loc[d["bad"] == 0, "rejected"].mean()),
    })

fairness = pd.concat({"Age": group_table("Age group"), "Sex": group_table("Sex")})
fairness.round(3)
''')

code(r'''
order = [("Age", "under 25", "Under 25"), ("Age", "25 and over", "Age 25 and over"),
         ("Sex", "female", "Coded female"), ("Sex", "male", "Coded male")]
labels = [f"{name} (n={int(fairness.loc[(k, g), 'Applicants'])})" for k, g, name in order]
all_rate = [fairness.loc[(k, g), "Rejection rate"] for k, g, _ in order]
good_rate = [fairness.loc[(k, g), "Good applicants wrongly rejected"] for k, g, _ in order]

fig, ax = plt.subplots(figsize=(5.0, 2.5))
pos, h = np.arange(len(order))[::-1], 0.32
bars_all = ax.barh(pos + h / 2, all_rate, h, color="#3B6496", label="All applicants")
bars_good = ax.barh(pos - h / 2, good_rate, h, color="#D9955B", label="Applicants labelled good")
for bars in (bars_all, bars_good):
    ax.bar_label(bars, labels=[f"{v:.0%}" for v in bars.datavalues], padding=2, fontsize=9)
ax.axhline(1.5, color="lightgrey", lw=0.8)                 # I separate the age groups from the sex groups
ax.set_yticks(pos, labels, fontsize=10); ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set_xlabel("Rejection rate", fontsize=10); ax.tick_params(axis="x", labelsize=10)
ax.grid(axis="x", alpha=0.3); ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=9, frameon=False)
plt.savefig("figures/fig7_subgroup_rejections.pdf"); plt.show()
''')

md(r'''
### Saving my trained model

I save the DFO-tuned pipeline, including its preprocessing and selected threshold, to `models/xgboost-dfo.joblib`. I then reload it and check that it reproduces the test predictions exactly.
''')

code(r'''
import joblib
os.makedirs("models", exist_ok=True)
artifact = {"pipeline": fitted[explain_name], "threshold": chosen_threshold[explain_name]}
joblib.dump(artifact, "models/xgboost-dfo.joblib", compress=3)
reloaded = joblib.load("models/xgboost-dfo.joblib")
np.testing.assert_array_equal(reloaded["pipeline"].predict_proba(X_test)[:, 1], test_probs[explain_name])
print(f"Saved models/xgboost-dfo.joblib (threshold {reloaded['threshold']:.2f}) and checked the reloaded predictions")
''')

md(r'''
## 9. Exporting the result tables

I save my result tables as CSV for inspection and LaTeX for the report.
''')

code(r'''
def to_latex_table(df, caption, label, float_fmt="{:.3f}"):
    cols = [df.index.name or ""] + list(df.columns)
    esc = lambda s: str(s).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
    fmt = lambda v: float_fmt.format(v) if isinstance(v, (float, np.floating)) else esc(v)
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\begin{tabular}{l" + "r" * (len(cols) - 1) + "}", r"\hline",
             " & ".join(esc(c) for c in cols) + r" \\", r"\hline"]
    for idx, row in df.iterrows():
        idx = " / ".join(map(str, idx)) if isinstance(idx, tuple) else idx
        lines.append(" & ".join([esc(idx)] + [fmt(v) for v in row.values]) + r" \\")
    lines += [r"\hline", r"\end{tabular}", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}"]
    return "\n".join(lines)

main_cols = ["ROC-AUC", "AUC 95% CI", "Cost@0.5", "Threshold", "Recall(bad)@t", "F1(bad)@t", "Cost@t"]
outputs = {
    "cv_baselines": (cv_table.set_index("Model")[["CV ROC-AUC mean", "CV ROC-AUC std"]],
                     "Five-fold cross-validated ROC-AUC on the training set.", "tab:cv"),
    "tuning": (tuning_summary, f"Best {TUNE_FOLDS}-fold CV ROC-AUC found by each tuning method with a budget of {N_EVALS} evaluations, over {N_SEEDS} seed(s).", "tab:tuning"),
    "test_results": (results[main_cols], "Test-set results. Cost is the average cost per applicant using the 5:1 cost matrix; $t$ is the threshold chosen by cross-validation on the training set.", "tab:test"),
    "fairness": (fairness, "Rejection rates by group for XGBoost tuned with DFO on the test set.", "tab:fairness"),
}
if delta_table is not None:
    outputs["dfo_delta"] = (delta_table, f"Best CV ROC-AUC found by DFO for different disturbance thresholds $\\Delta$ (budget {N_EVALS}, {len(delta_seeds)} seed(s)).", "tab:delta")
for fname, (df, caption, label) in outputs.items():
    df.to_csv(f"results/{fname}.csv")
    with open(f"results/{fname}.tex", "w", encoding="utf-8") as f:
        f.write(to_latex_table(df, caption, label))
print("Saved:", sorted(os.listdir("results")), sorted(os.listdir("figures")))
''')

md(r'''
## 10. Summary of results

I bring together the main tuning, ranking and cost results here.
''')

code(r'''
r = results
best_auc_model = r["ROC-AUC"].drop(["Coin flip", "Always good (majority)"]).idxmax()
best_cost_model = r["Cost@t"].drop(["Coin flip", "Always good (majority)"]).idxmin()
print(f"Always-good baseline: accuracy {r.loc['Always good (majority)', 'Accuracy@0.5']:.3f}, "
      f"cost {r.loc['Always good (majority)', 'Cost@0.5']:.3f} per applicant")
print(f"Coin flip: ROC-AUC {r.loc['Coin flip', 'ROC-AUC']:.3f}")
print(f"Best test ROC-AUC: {best_auc_model} ({r.loc[best_auc_model, 'ROC-AUC']:.3f})")
print(f"Lowest test cost: {best_cost_model} ({r.loc[best_cost_model, 'Cost@t']:.3f} per applicant)")
print()
print("Tuning (mean best CV AUC over seeds):")
print(tuning_summary["Mean best CV AUC"].round(4).to_string())
for name in ["Logistic regression", "XGBoost + DFO"]:
    print(f"{name}: cost at 0.5 = {r.loc[name, 'Cost@0.5']:.3f}, "
          f"at tuned threshold {r.loc[name, 'Threshold']:.2f} = {r.loc[name, 'Cost@t']:.3f}")
''')

md(r'''
## 11. What I took from the results

DFO achieved the highest mean best validation AUC by a small margin. The gain was smaller than its variation across seeds, and the test comparison comes from one split. The disturbance study also has just two seeds per setting.

Random search gave the lowest test cost, while DFO gave the highest test AUC. Moving away from the default threshold reduced cost across the learned models. I would repeat the comparison on multiple outer splits with more seeds and measure both ranking and cost on the same test folds.
''')

nb = {
    "cells": cells,
    "metadata": {
        "colab": {"provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell-{i:02d}"
out = Path(__file__).with_name("credit_scoring_dfo.ipynb")
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"wrote {out} ({len(cells)} cells)")
