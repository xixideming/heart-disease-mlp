"""
Single-file version of the BME6145 heart-disease MLP project.

This script merges config.py, data_preparation.py, model_training.py,
evaluation.py, run_pipeline.py and predict_demo.py into one self-contained
file. It runs the whole pipeline end to end:

    raw UCI Cleveland data -> clean / encode / split / scale ->
    baseline MLP -> 5-fold CV tuned MLP -> width/depth experiments ->
    learning curve -> figures, Excel table, JSON summary and saved model ->
    live demo screening two example patients.

Run from the code folder:
    python heart_disease_mlp_single_file.py

Algorithm : Feedforward Multi-Layer Perceptron (MLP) neural network
Dataset   : UCI Heart Disease (Cleveland processed)
"""

# ----------------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------------
import csv
import json
import statistics
from pathlib import Path

import joblib
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.neural_network import MLPClassifier
from openpyxl import Workbook

# ----------------------------------------------------------------------------
# Configuration (merged from config.py)
# ----------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
FIG_DIR = RESULTS_DIR / "figures"
DATA_FILE = DATA_DIR / "processed.cleveland.data"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.2

RAW_COLUMNS = [
    "age",        # age in years
    "sex",        # 1 = male, 0 = female
    "cp",         # chest pain type (1-4), categorical
    "trestbps",   # resting blood pressure (mm Hg)
    "chol",       # serum cholesterol (mg/dl)
    "fbs",        # fasting blood sugar > 120 mg/dl (1 = true, 0 = false)
    "restecg",    # resting ECG results (0-2), categorical
    "thalach",    # maximum heart rate achieved
    "exang",      # exercise induced angina (1 = yes, 0 = no)
    "oldpeak",    # ST depression induced by exercise relative to rest
    "slope",      # slope of peak exercise ST segment (1-3), categorical
    "ca",         # number of major vessels colored by flourosopy (0-3)
    "thal",       # 3 = normal, 6 = fixed defect, 7 = reversible defect
    "target",     # 0 = no disease, 1-4 = disease (binarised in preprocessing)
]

NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]
BINARY_FEATURES = ["sex", "fbs", "exang"]
CATEGORICAL_FEATURES = ["cp", "restecg", "slope", "thal"]
ORDINAL_FEATURES = ["ca"]

CLASS_NAMES = ["No heart disease", "Heart disease"]

plt.rcParams.update({
    "font.size": 12,
    "figure.dpi": 120,
    "axes.grid": True,
    "grid.alpha": 0.3,
})


# ============================================================================
# 1. Data preparation (merged from data_preparation.py)
# ============================================================================
# Index of each raw column in the comma-separated file
_COL_IDX = {name: i for i, name in enumerate(RAW_COLUMNS)}


def _load_raw_matrix() -> np.ndarray:
    """Read the raw file into a float matrix; '?' becomes NaN."""
    rows = []
    with open(DATA_FILE, newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            numeric_row = []
            for value in row:
                value = value.strip()
                numeric_row.append(np.nan if value == "?" else float(value))
            rows.append(numeric_row)
    return np.asarray(rows, dtype=float)


def _impute_median(column: np.ndarray) -> np.ndarray:
    fill = np.nanmedian(column)
    return np.where(np.isnan(column), fill, column)


def _impute_mode(column: np.ndarray) -> np.ndarray:
    values = column[~np.isnan(column)]
    fill = statistics.mode(values.tolist())
    return np.where(np.isnan(column), fill, column)


def _one_hot(column: np.ndarray, values, prefix: str):
    """Return a one-hot matrix and column names for the given discrete values."""
    cols, names = [], []
    for val in values:
        cols.append((column == val).astype(float))
        names.append(f"{prefix}_{int(val)}")
    return np.asarray(cols).T, names


def preprocess() -> dict:
    """Clean, encode, scale and split the data.

    Returns
    -------
    dict with X_train, X_test, y_train, y_test, feature_names, scaler, overview.
    """
    raw = _load_raw_matrix()

    target_idx = _COL_IDX["target"]
    y = (raw[:, target_idx] > 0).astype(int)
    X = np.delete(raw, target_idx, axis=1)

    # Column indices inside the deleted feature matrix: map raw name -> index
    feat_idx = {
        name: i for i, name in enumerate(
            c for c in RAW_COLUMNS if c != "target"
        )
    }

    missing_total = int(np.isnan(raw).sum())
    overview = {
        "n_samples": int(len(raw)),
        "n_raw_features": int(raw.shape[1] - 1),
        "missing_values": missing_total,
        "class_counts": {str(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
    }

    # --- Impute missing values ---------------------------------------------
    for col in NUMERIC_FEATURES + ORDINAL_FEATURES:
        X[:, feat_idx[col]] = _impute_median(X[:, feat_idx[col]])
    for col in CATEGORICAL_FEATURES:
        X[:, feat_idx[col]] = _impute_mode(X[:, feat_idx[col]])

    # --- Assemble engineered feature matrix ----------------------------------
    feature_blocks, feature_names = [], []

    for col in NUMERIC_FEATURES + BINARY_FEATURES + ORDINAL_FEATURES:
        feature_blocks.append(X[:, feat_idx[col]].reshape(-1, 1))
        feature_names.append(col)

    category_values = {
        "cp": [1, 2, 3, 4],
        "restecg": [0, 1, 2],
        "slope": [1, 2, 3],
        "thal": [3, 6, 7],
    }
    for col in CATEGORICAL_FEATURES:
        oh, names = _one_hot(X[:, feat_idx[col]], category_values[col], col)
        feature_blocks.append(oh)
        feature_names.extend(names)

    X_eng = np.hstack(feature_blocks)

    # --- Stratified split before scaling ------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X_eng, y, test_size=TEST_SIZE, stratify=y,
        random_state=RANDOM_STATE,
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    overview["n_model_features"] = int(len(feature_names))
    overview["train_samples"] = int(len(y_train))
    overview["test_samples"] = int(len(y_test))

    with open(RESULTS_DIR / "dataset_overview.json", "w") as f:
        json.dump(overview, f, indent=2)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_full": y,
        "feature_names": feature_names,
        "scaler": scaler,
        "overview": overview,
    }


# ============================================================================
# 2. Model training and hyperparameter experiments (model_training.py)
# ============================================================================
BASELINE_PARAMS = dict(
    hidden_layer_sizes=(16,),
    activation="relu",
    solver="adam",
    learning_rate_init=0.001,
    alpha=1e-4,
    max_iter=2000,
    random_state=RANDOM_STATE,
)

GRID = {
    "hidden_layer_sizes": [(16,), (32,), (16, 8), (32, 16), (32, 16, 8)],
    "activation": ["relu", "tanh"],
    "alpha": [1e-4, 1e-3],
    "learning_rate_init": [0.001, 0.005],
}

NEURONS_TO_TRY = [8, 16, 32, 64]
DEPTH_TO_TRY = [(32,), (32, 16), (32, 16, 8)]
EPOCHS_FOR_CURVE = 120


def make_mlp(**overrides) -> MLPClassifier:
    params = dict(BASELINE_PARAMS)
    params.update(overrides)
    return MLPClassifier(**params)


def train_baseline(data: dict) -> MLPClassifier:
    """Fit the simple baseline MLP (one hidden layer, 16 neurons)."""
    model = make_mlp()
    model.fit(data["X_train"], data["y_train"])
    return model


def grid_search_best(data: dict):
    """5-fold stratified CV over the hyperparameter grid; refit the best model.

    Returns
    -------
    best_model : MLPClassifier refit on the full training split
    best_params : dict
    cv_results : list of dicts with CV accuracy / AUC for every combination
    """
    X, y = data["X_train"], data["y_train"]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    cv_results = []
    best_auc, best_params = -1.0, None

    for hidden in GRID["hidden_layer_sizes"]:
        for activation in GRID["activation"]:
            for alpha in GRID["alpha"]:
                for lr in GRID["learning_rate_init"]:
                    fold_acc, fold_auc = [], []
                    for tr_idx, val_idx in skf.split(X, y):
                        model = make_mlp(
                            hidden_layer_sizes=hidden,
                            activation=activation,
                            alpha=alpha,
                            learning_rate_init=lr,
                        )
                        model.fit(X[tr_idx], y[tr_idx])
                        prob = model.predict_proba(X[val_idx])[:, 1]
                        pred = model.predict(X[val_idx])
                        fold_acc.append(accuracy_score(y[val_idx], pred))
                        fold_auc.append(roc_auc_score(y[val_idx], prob))

                    mean_acc = float(np.mean(fold_acc))
                    mean_auc = float(np.mean(fold_auc))
                    cv_results.append({
                        "hidden_layer_sizes": str(hidden),
                        "activation": activation,
                        "alpha": alpha,
                        "learning_rate_init": lr,
                        "cv_accuracy": mean_acc,
                        "cv_auc": mean_auc,
                    })
                    if mean_auc > best_auc:
                        best_auc, best_params = mean_auc, dict(
                            hidden_layer_sizes=hidden,
                            activation=activation,
                            alpha=alpha,
                            learning_rate_init=lr,
                        )

    best_model = make_mlp(**best_params)
    best_model.fit(X, y)
    return best_model, best_params, cv_results


def experiment_neurons(data: dict, neurons_list=None) -> list[dict]:
    """Vary the number of neurons in a single hidden layer."""
    neurons_list = neurons_list or NEURONS_TO_TRY
    results = []
    for n in neurons_list:
        model = make_mlp(hidden_layer_sizes=(n,))
        model.fit(data["X_train"], data["y_train"])
        pred = model.predict(data["X_test"])
        prob = model.predict_proba(data["X_test"])[:, 1]
        results.append({
            "neurons": n,
            "test_accuracy": accuracy_score(data["y_test"], pred),
            "test_auc": roc_auc_score(data["y_test"], prob),
        })
    return results


def experiment_depth(data: dict, depths=None) -> list[dict]:
    """Vary the number of hidden layers (depth)."""
    depths = depths or DEPTH_TO_TRY
    results = []
    for hidden in depths:
        model = make_mlp(hidden_layer_sizes=hidden)
        model.fit(data["X_train"], data["y_train"])
        pred = model.predict(data["X_test"])
        prob = model.predict_proba(data["X_test"])[:, 1]
        results.append({
            "depth": len(hidden),
            "architecture": str(hidden),
            "test_accuracy": accuracy_score(data["y_test"], pred),
            "test_auc": roc_auc_score(data["y_test"], prob),
        })
    return results


def epoch_learning_curve(data: dict, params: dict, epochs: int = EPOCHS_FOR_CURVE) -> dict:
    """Track train/test accuracy and training loss epoch by epoch (warm start)."""
    model = MLPClassifier(warm_start=True, max_iter=1, random_state=RANDOM_STATE)
    for key, value in params.items():
        setattr(model, key, value)

    history = {"epoch": [], "train_acc": [], "test_acc": [], "train_loss": []}
    for epoch in range(1, epochs + 1):
        model.partial_fit(data["X_train"], data["y_train"], classes=[0, 1])
        train_pred = model.predict(data["X_train"])
        test_pred = model.predict(data["X_test"])
        history["epoch"].append(epoch)
        history["train_acc"].append(accuracy_score(data["y_train"], train_pred))
        history["test_acc"].append(accuracy_score(data["y_test"], test_pred))
        history["train_loss"].append(float(model.loss_))
    return history


# ============================================================================
# 3. Evaluation metrics, figures and export (evaluation.py)
# ============================================================================
def compute_metrics(y_true, y_pred, y_prob) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def plot_class_distribution(y: np.ndarray, path: str):
    labels, counts = np.unique(y, return_counts=True)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars = ax.bar(
        [CLASS_NAMES[i] for i in labels], counts,
        color=["#4C78A8", "#E45756"], edgecolor="black",
    )
    ax.bar_label(bars, padding=3)
    ax.set_ylabel("Number of patients")
    ax.set_title("Class Distribution (UCI Cleveland Heart Disease)")
    ax.set_ylim(0, max(counts) * 1.15)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_roc(y_test, prob_baseline, prob_tuned, path: str):
    fig, ax = plt.subplots(figsize=(6, 5.5))
    for prob, label, color in [
        (prob_baseline, "Baseline MLP", "#7F7F7F"),
        (prob_tuned, "Tuned MLP", "#4C78A8"),
    ]:
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc = roc_auc_score(y_test, prob)
        ax.plot(fpr, tpr, color=color, linewidth=2,
                label=f"{label} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random guess")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves on the Test Set")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, title: str, path: str):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(CLASS_NAMES, rotation=20, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=14, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_neuron_experiment(results: list[dict], path: str):
    neurons = [r["neurons"] for r in results]
    acc = [r["test_accuracy"] * 100 for r in results]
    auc = [r["test_auc"] for r in results]
    fig, ax1 = plt.subplots(figsize=(7, 4.8))
    ax1.plot(neurons, acc, "o-", color="#4C78A8", linewidth=2, label="Test accuracy")
    ax1.set_xlabel("Neurons in hidden layer")
    ax1.set_ylabel("Test accuracy (%)", color="#4C78A8")
    ax1.set_xticks(neurons)
    ax2 = ax1.twinx()
    ax2.plot(neurons, auc, "s--", color="#E45756", linewidth=2, label="Test AUC")
    ax2.set_ylabel("Test AUC", color="#E45756")
    ax2.grid(False)
    ax1.set_title("Effect of Hidden-Layer Width")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_depth_experiment(results: list[dict], path: str):
    depth = [f"{r['depth']} layer(s)" for r in results]
    acc = [r["test_accuracy"] * 100 for r in results]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    bars = ax.bar(depth, acc, color="#54A24B", edgecolor="black")
    ax.bar_label(bars, fmt="%.1f", padding=3)
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Effect of Network Depth")
    ax.set_ylim(0, 100)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_learning_curve(history: dict, path: str):
    fig, ax1 = plt.subplots(figsize=(7.5, 4.8))
    ax1.plot(history["epoch"], [a * 100 for a in history["train_acc"]],
             color="#4C78A8", linewidth=2, label="Train accuracy")
    ax1.plot(history["epoch"], [a * 100 for a in history["test_acc"]],
             color="#E45756", linewidth=2, label="Test accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy (%)")
    ax2 = ax1.twinx()
    ax2.plot(history["epoch"], history["train_loss"],
             color="#7F7F7F", linewidth=1.5, linestyle="--", label="Train loss")
    ax2.set_ylabel("Cross-entropy loss", color="#7F7F7F")
    ax2.grid(False)
    ax1.set_title("Training Dynamics of the Tuned MLP")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _write_sheet(wb: Workbook, title: str, headers: list[str], rows: list[list]):
    ws = wb.create_sheet(title=title)
    ws.append(headers)
    for row in rows:
        ws.append(row)
    for col_cells in ws.columns:
        width = max(len(str(c.value)) if c.value is not None else 0 for c in col_cells)
        ws.column_dimensions[col_cells[0].column_letter].width = min(width + 3, 40)


def export_results_excel(comparison, cv_results, neuron_results, depth_results, path: str):
    wb = Workbook()
    wb.remove(wb.active)

    comp_rows = []
    for name, m in comparison:
        comp_rows.append([
            name,
            round(m["accuracy"], 4),
            round(m["precision"], 4),
            round(m["recall"], 4),
            round(m["f1"], 4),
            round(m["roc_auc"], 4),
        ])
    _write_sheet(wb, "Model Comparison",
                 ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"], comp_rows)

    cv_rows = [[r["hidden_layer_sizes"], r["activation"], r["alpha"],
                r["learning_rate_init"], round(r["cv_accuracy"], 4), round(r["cv_auc"], 4)]
               for r in cv_results]
    _write_sheet(wb, "CV Grid Search",
                 ["Hidden layers", "Activation", "Alpha", "Learning rate", "CV accuracy", "CV AUC"],
                 cv_rows)

    neuron_rows = [[r["neurons"], round(r["test_accuracy"], 4), round(r["test_auc"], 4)]
                   for r in neuron_results]
    _write_sheet(wb, "Width Experiment", ["Neurons", "Test accuracy", "Test AUC"], neuron_rows)

    depth_rows = [[r["depth"], r["architecture"], round(r["test_accuracy"], 4), round(r["test_auc"], 4)]
                  for r in depth_results]
    _write_sheet(wb, "Depth Experiment", ["Depth", "Architecture", "Test accuracy", "Test AUC"], depth_rows)

    wb.save(path)


def save_metrics_json(comparison, best_params, overview, path: str):
    payload = {
        "overview": overview,
        "best_params": best_params,
        "models": {name: m for name, m in comparison},
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


# ============================================================================
# 4. Demo patients (predict_demo.py)
# ============================================================================
# Raw records in the original UCI Cleveland column order (see RAW_COLUMNS)
DEMO_PATIENTS = [
    {
        "name": "Patient A (low-risk profile)",
        "age": 41, "sex": 0, "cp": 2, "trestbps": 130, "chol": 204,
        "fbs": 0, "restecg": 2, "thalach": 172, "exang": 0, "oldpeak": 1.4,
        "slope": 1, "ca": 0, "thal": 3,
    },
    {
        "name": "Patient B (high-risk profile)",
        "age": 67, "sex": 1, "cp": 4, "trestbps": 120, "chol": 229,
        "fbs": 0, "restecg": 2, "thalach": 129, "exang": 1, "oldpeak": 2.6,
        "slope": 2, "ca": 2, "thal": 7,
    },
]


def encode(record: dict) -> list[float]:
    """Map a raw patient record to the engineered feature vector."""
    vector = [
        record["age"], record["trestbps"], record["chol"],
        record["thalach"], record["oldpeak"], record["sex"],
        record["fbs"], record["exang"], record["ca"],
    ]
    vector += [1.0 if record["cp"] == v else 0 for v in (1, 2, 3, 4)]
    vector += [1.0 if record["restecg"] == v else 0 for v in (0, 1, 2)]
    vector += [1.0 if record["slope"] == v else 0 for v in (1, 2, 3)]
    vector += [1.0 if record["thal"] == v else 0 for v in (3, 6, 7)]
    return vector


def screen_patients(model, scaler) -> None:
    """Screen the built-in example patients with the fitted model and scaler."""
    for patient in DEMO_PATIENTS:
        x = scaler.transform(np.asarray([encode(patient)], dtype=float))
        probability = float(model.predict_proba(x)[0, 1])
        prediction = int(model.predict(x)[0])
        label = CLASS_NAMES[prediction]
        print(f"{patient['name']}")
        print(f"  Predicted class : {label}")
        print(f"  Disease risk    : {probability * 100:.1f}%")
        print("-" * 50)


# ============================================================================
# 5. End-to-end pipeline (run_pipeline.py)
# ============================================================================
def run_pipeline() -> dict:
    """Run all six stages; return the fitted model, scaler and prepared data."""
    # 1. Data preparation
    data = preprocess()
    print(f"[1/6] Data prepared: {data['overview']}")

    # 2. Baseline model
    baseline = train_baseline(data)
    baseline_prob = baseline.predict_proba(data["X_test"])[:, 1]
    baseline_pred = baseline.predict(data["X_test"])
    baseline_metrics = compute_metrics(data["y_test"], baseline_pred, baseline_prob)
    print(f"[2/6] Baseline test accuracy: {baseline_metrics['accuracy']:.4f}")

    # 3. Tuned model via 5-fold CV grid search
    best_model, best_params, cv_results = grid_search_best(data)
    tuned_prob = best_model.predict_proba(data["X_test"])[:, 1]
    tuned_pred = best_model.predict(data["X_test"])
    tuned_metrics = compute_metrics(data["y_test"], tuned_pred, tuned_prob)
    print(f"[3/6] Tuned params: {best_params}")
    print(f"      Tuned test accuracy: {tuned_metrics['accuracy']:.4f}, "
          f"AUC: {tuned_metrics['roc_auc']:.4f}")

    # 4. Width / depth experiments
    neuron_results = experiment_neurons(data)
    depth_results = experiment_depth(data)
    print("[4/6] Width and depth experiments finished.")

    # 5. Epoch learning curve for the tuned model
    history = epoch_learning_curve(data, best_params)
    print("[5/6] Learning curve recorded.")

    # 6. Figures, tables and saved model
    plot_class_distribution(data["y_full"], str(FIG_DIR / "fig_class_distribution.png"))
    plot_roc(data["y_test"], baseline_prob, tuned_prob, str(FIG_DIR / "fig_roc.png"))
    plot_confusion_matrix(data["y_test"], tuned_pred,
                          "Confusion Matrix - Tuned MLP (Test Set)",
                          str(FIG_DIR / "fig_confusion_matrix.png"))
    plot_neuron_experiment(neuron_results, str(FIG_DIR / "fig_width_experiment.png"))
    plot_depth_experiment(depth_results, str(FIG_DIR / "fig_depth_experiment.png"))
    plot_learning_curve(history, str(FIG_DIR / "fig_learning_curve.png"))

    comparison = [("Baseline MLP", baseline_metrics), ("Tuned MLP", tuned_metrics)]
    export_results_excel(
        comparison, cv_results, neuron_results, depth_results,
        str(RESULTS_DIR / "heart_disease_mlp_results.xlsx"),
    )
    save_metrics_json(comparison, best_params, data["overview"],
                      str(RESULTS_DIR / "metrics_summary.json"))
    joblib.dump(best_model, RESULTS_DIR / "best_mlp.joblib")
    joblib.dump(data["scaler"], RESULTS_DIR / "scaler.joblib")
    print("[6/6] Figures, Excel table and model saved to results/.")

    return {"model": best_model, "scaler": data["scaler"], "data": data}


if __name__ == "__main__":
    bundle = run_pipeline()
    print("\n--- Demo: screen example patients ---")
    screen_patients(bundle["model"], bundle["scaler"])
