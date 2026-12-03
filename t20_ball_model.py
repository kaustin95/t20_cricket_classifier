"""
T20 ball outcome multiclass classifier.

Predicts a probability distribution over {0, 1, 2, 3, 4, 6, Wicket, Wide}
for each delivery in a T20 match.

Features: innings, over, ball_in_over, phase, batting_style, bowling_style
Split:    chronological 80/20 on match_id
Model:    LightGBM multiclass

Initial explorations completed in notebooks - used claude to tidy up functions

Usage:
    python scripts/t20_ball_model.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

try:
    import lightgbm as lgb
except ImportError:
    sys.exit("lightgbm is required: pip install lightgbm")

from sklearn.metrics import classification_report, log_loss, ConfusionMatrixDisplay, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from scipy.stats import poisson

# Paths
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "cricinfo" / "ball_by_ball_data.csv"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)

# Constants
CLASSES = ["0", "1", "2", "3", "4", "6", "Wicket", "Wide"]
USECOLS = [
    "match_id", "start_date", "format",
    "innings", "over", "ball_in_over",
    "batting style_striker", "bowling style_bowler",
    "runs_off_bat", "wides", "noballs", "wicket",
]
TRAIN_FRAC = 0.80


# Phase helper 
# over argument is 0-based (Cricsheet convention), converted to 1-based here
def get_phase(over_0based: int) -> str:
    over = over_0based + 1
    if over <= 6:
        return "powerplay"
    if over <= 15:
        return "middle"
    return "death"


# Load data
def load_data() -> pd.DataFrame:
    print(f"Loading {DATA_PATH}")
    df = pd.read_csv(DATA_PATH, usecols=USECOLS, low_memory=False)
    print(f"  {len(df):,} rows loaded")

    # Filter to T20 formats
    df = df[df["format"] == "T20"].copy()
    print(f"  {len(df):,} rows after T20 filter")

    # Drop no-balls
    noball_mask = df["noballs"].notna() & (df["noballs"] != 0)
    df = df[~noball_mask].copy()
    print(f"  {len(df):,} rows after dropping no-balls")

    return df


# build target
def build_target(df: pd.DataFrame) -> pd.DataFrame:
    def label(row):
        if pd.notna(row["wides"]) and row["wides"] != 0:
            return "Wide"
        if row["wicket"] == 1:
            return "Wicket"
        r = int(row["runs_off_bat"]) if pd.notna(row["runs_off_bat"]) else 0
        if r in (0, 1, 2, 3, 4, 6):
            return str(r)
        return None  # rare: 5, 7, 8 — drop

    df["label"] = df.apply(label, axis=1)
    before = len(df)
    df = df[df["label"].notna()].copy()
    dropped = before - len(df)
    if dropped:
        print(f"  Dropped {dropped} rows with rare run values (5, 7, 8)")
    return df


# Build features
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df["phase"] = df["over"].apply(get_phase)
    df["batting_style"] = df["batting style_striker"].fillna("Unknown")
    df["bowling_style"] = df["bowling style_bowler"].fillna("Unknown")
    return df


FEATURE_COLS = ["innings", "over", "ball_in_over", "phase", "batting_style", "bowling_style"]
CAT_COLS = ["phase", "batting_style", "bowling_style"]


# Chronological split
def split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    match_dates = (
        df[["match_id", "start_date"]]
        .drop_duplicates("match_id")
        .sort_values("start_date")
    )
    n_train = int(len(match_dates) * TRAIN_FRAC)
    train_ids = set(match_dates.iloc[:n_train]["match_id"])
    test_ids = set(match_dates.iloc[n_train:]["match_id"])

    train = df[df["match_id"].isin(train_ids)].copy()
    test = df[df["match_id"].isin(test_ids)].copy()

    train_dates = match_dates[match_dates["match_id"].isin(train_ids)]["start_date"]
    test_dates = match_dates[match_dates["match_id"].isin(test_ids)]["start_date"]

    print(f"\nTrain: {len(train):,} balls | {len(train_ids):,} matches | "
          f"{train_dates.min()} to {train_dates.max()}")
    print(f"Test:  {len(test):,} balls | {len(test_ids):,} matches | "
          f"{test_dates.min()} to {test_dates.max()}")

    return train, test


# Train model
def encode_cats(df: pd.DataFrame, encoders: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Label-encode categorical columns. Fit encoders on first call, reuse on second."""
    df = df.copy()
    fit = encoders is None
    if fit:
        encoders = {}
    for col in CAT_COLS:
        if fit:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            le = encoders[col]
            known = set(le.classes_)
            df[col] = df[col].astype(str).apply(lambda x: x if x in known else le.classes_[0])
            df[col] = le.transform(df[col])
    return df, encoders


def train_model(train: pd.DataFrame) -> tuple[lgb.LGBMClassifier, LabelEncoder, dict]:
    le_target = LabelEncoder()
    le_target.fit(CLASSES)

    train_enc, cat_encoders = encode_cats(train)

    X_train = train_enc[FEATURE_COLS].values
    y_train = le_target.transform(train["label"])

    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(CLASSES),
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=50,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    print("\nTraining LightGBM ...")
    model.fit(X_train, y_train, categorical_feature=list(range(3, 6)))
    print("  Done.")

    return model, le_target, cat_encoders


# evals
def log_loss_baselines(y_true_str: pd.Series) -> None:
    classes = CLASSES
    n = len(y_true_str)
    le = LabelEncoder().fit(classes)
    y_int = le.transform(y_true_str)

    # Empirical distribution
    empirical = np.array([
        (y_true_str == c).mean() for c in classes
    ])
    empirical = np.clip(empirical, 1e-9, 1)
    empirical /= empirical.sum()
    y_pred_empirical = np.tile(empirical, (n, 1))
    ll_empirical = log_loss(y_int, y_pred_empirical, labels=list(range(len(classes))))

    # Poisson baseline on numeric classes only
    numeric_classes = [c for c in classes if c not in ("Wicket", "Wide")]
    numeric_mask = y_true_str.isin(numeric_classes)
    numeric_runs = y_true_str[numeric_mask].astype(int)
    lam = numeric_runs.mean()
    outcomes = [int(c) for c in numeric_classes]
    pois_probs = np.array([poisson.pmf(k, lam) for k in outcomes])
    pois_probs /= pois_probs.sum()
    pois_full = np.zeros(len(classes))
    for i, c in enumerate(classes):
        if c in numeric_classes:
            pois_full[i] = pois_probs[numeric_classes.index(c)]
    # Assign small prob to Wicket and Wide from empirical
    for i, c in enumerate(classes):
        if c in ("Wicket", "Wide"):
            pois_full[i] = empirical[i]
    pois_full = np.clip(pois_full, 1e-9, 1)
    pois_full /= pois_full.sum()
    y_pred_pois = np.tile(pois_full, (n, 1))
    ll_pois = log_loss(y_int, y_pred_pois, labels=list(range(len(classes))))

    print(f"\n  Baseline log loss (empirical distribution): {ll_empirical:.4f}")
    print(f"  Baseline log loss (Poisson + empirical):    {ll_pois:.4f}")


def evaluate(
    model: lgb.LGBMClassifier,
    le_target: LabelEncoder,
    cat_encoders: dict,
    test: pd.DataFrame,
) -> None:
    test_enc, _ = encode_cats(test, cat_encoders)
    X_test = test_enc[FEATURE_COLS].values
    y_true = le_target.transform(test["label"])

    y_pred_proba = model.predict_proba(X_test)
    y_pred = np.argmax(y_pred_proba, axis=1)

    ll = log_loss(y_true, y_pred_proba)
    print(f"\n  Model log loss: {ll:.4f}")
    log_loss_baselines(test["label"])

    print("\n" + classification_report(
        y_true, y_pred,
        target_names=le_target.classes_,
        zero_division=0,
    ))

    _plot_confusion_matrix(y_true, y_pred, le_target.classes_)
    _plot_feature_importance(model)
    _plot_calibration(y_true, y_pred_proba, le_target.classes_)
    _plot_class_distribution(y_true, y_pred_proba, le_target.classes_, test["label"])


# Plots
def _plot_confusion_matrix(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred, normalize="true")
    fig, ax = plt.subplots(figsize=(9, 7))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, colorbar=True, cmap="Blues", values_format=".2f")
    ax.set_title("Confusion matrix (row-normalised)")
    fig.tight_layout()
    path = OUT_DIR / "confusion_matrix.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


def _plot_feature_importance(model: lgb.LGBMClassifier):
    importance = model.booster_.feature_importance(importance_type="gain")
    feat_names = FEATURE_COLS
    order = np.argsort(importance)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([feat_names[i] for i in order], importance[order], color="steelblue")
    ax.set_title("Feature importance (gain)")
    ax.set_xlabel("Gain")
    fig.tight_layout()
    path = OUT_DIR / "feature_importance.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


def _plot_calibration(y_true, y_pred_proba, class_names, n_bins=10):
    n_classes = len(class_names)
    ncols = 4
    nrows = (n_classes + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, nrows * 3.5))
    axes = axes.flatten()

    for i, cls in enumerate(class_names):
        ax = axes[i]
        prob = y_pred_proba[:, i]
        actual = (y_true == i).astype(int)
        bins = np.linspace(0, 1, n_bins + 1)
        bin_idx = np.digitize(prob, bins) - 1
        bin_idx = np.clip(bin_idx, 0, n_bins - 1)
        bin_centres, bin_actual, bin_counts = [], [], []
        for b in range(n_bins):
            mask = bin_idx == b
            if mask.sum() == 0:
                continue
            bin_centres.append(prob[mask].mean())
            bin_actual.append(actual[mask].mean())
            bin_counts.append(mask.sum())
        bin_centres = np.array(bin_centres)
        bin_actual = np.array(bin_actual)
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Perfect")
        ax.scatter(bin_centres, bin_actual, s=30, color="steelblue", label="Model")
        ax.set_title(f"Class: {cls}", fontsize=10)
        ax.set_xlabel("Predicted prob")
        ax.set_ylabel("Actual freq")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=7)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Calibration — reliability diagrams per class", fontsize=13)
    fig.tight_layout()
    path = OUT_DIR / "calibration.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


def _plot_class_distribution(y_true, y_pred_proba, class_names, y_true_str):
    actual_dist = np.array([(y_true == i).mean() for i in range(len(class_names))])
    predicted_dist = y_pred_proba.mean(axis=0)

    x = np.arange(len(class_names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, actual_dist, width, label="Actual", color="steelblue")
    ax.bar(x + width / 2, predicted_dist, width, label="Predicted (mean prob)", color="tomato", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(class_names)
    ax.set_ylabel("Proportion")
    ax.set_title("Actual vs predicted class distribution (test set)")
    ax.legend()
    fig.tight_layout()
    path = OUT_DIR / "class_distribution.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


# Main
def main():
    df = load_data()
    df = build_target(df)
    df = build_features(df)

    print("\nClass distribution (full T20 dataset):")
    print(df["label"].value_counts().to_string())

    train, test = split_data(df)
    model, le_target, cat_encoders = train_model(train)

    print("\nEvaluating on test set ...")
    evaluate(model, le_target, cat_encoders, test)

    print(f"\nAll plots saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
