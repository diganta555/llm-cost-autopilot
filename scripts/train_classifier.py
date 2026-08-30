"""
Phase 2, Step 3: Train the complexity classifier.

Run from project root:

    uv run python scripts/train_classifier.py

Input:
    data/labeled_prompts.csv

Output:
    models/complexity_classifier.joblib

The classifier learns to predict:

    Tier 1 -> Simple
    Tier 2 -> Moderate
    Tier 3 -> Complex

Feature extraction MUST always come from complexity.py.
Do not duplicate feature extraction logic here.
"""

import sys
from pathlib import Path
from collections import Counter

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ============================================================
# PROJECT IMPORTS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src"),
)

from llm_autopilot.complexity import (
    FEATURE_NAMES,
    extract_features,
)


# ============================================================
# PATHS
# ============================================================

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

DATASET_PATH = DATA_DIR / "labeled_prompts_final.csv"
MODEL_PATH = MODELS_DIR / "complexity_classifier.joblib"

FEATURE_VERSION = "v2"


# ============================================================
# DATASET LOADING
# ============================================================

def load_dataset() -> tuple[list[list[float]], list[int]]:
    """
    Load the labeled dataset and convert every prompt into
    the exact same feature vector used by the router.
    """

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}\n"
            "Run generate_dataset.py first."
        )

    df = pd.read_csv(DATASET_PATH)

    # --------------------------------------------------------
    # Validate required columns
    # --------------------------------------------------------

    required_columns = {"prompt", "tier"}

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Dataset is missing columns: {missing_columns}"
        )

    # --------------------------------------------------------
    # Remove invalid rows
    # --------------------------------------------------------

    df = df.dropna(
        subset=["prompt", "tier"]
    )

    df["prompt"] = df["prompt"].astype(str)

    df["tier"] = df["tier"].astype(int)

    # --------------------------------------------------------
    # Validate tier labels
    # --------------------------------------------------------

    valid_tiers = {1, 2, 3}

    invalid_tiers = set(df["tier"]) - valid_tiers

    if invalid_tiers:
        raise ValueError(
            f"Invalid tier labels found: {invalid_tiers}"
        )

    # --------------------------------------------------------
    # Extract features
    # --------------------------------------------------------

    X = [
        extract_features(prompt).to_vector()
        for prompt in df["prompt"]
    ]

    y = df["tier"].tolist()

    # --------------------------------------------------------
    # Validate feature dimensions
    # --------------------------------------------------------

    expected_features = len(FEATURE_NAMES)

    for index, vector in enumerate(X):

        if len(vector) != expected_features:

            raise ValueError(
                f"Feature dimension mismatch at row {index}. "
                f"Expected {expected_features}, "
                f"got {len(vector)}."
            )

    return X, y


# ============================================================
# DATASET STATISTICS
# ============================================================

def print_dataset_statistics(
    X: list[list[float]],
    y: list[int],
) -> None:

    print()
    print("=" * 70)
    print("DATASET")
    print("=" * 70)

    print(f"Total examples : {len(X)}")
    print(f"Features       : {len(FEATURE_NAMES)}")

    print()
    print("Feature names:")

    for index, name in enumerate(FEATURE_NAMES):

        print(
            f"  {index:02d} -> {name}"
        )

    print()
    print("Class distribution:")

    counts = Counter(y)

    for tier in [1, 2, 3]:

        print(
            f"  Tier {tier}: "
            f"{counts.get(tier, 0)}"
        )

    print("=" * 70)


# ============================================================
# MODEL DEFINITIONS
# ============================================================

def build_models() -> dict:
    """
    Build the candidate classifiers.

    Logistic Regression:
        Requires feature scaling because features such as
        token_count/code_lines can be much larger than
        boolean 0/1 features.

    Random Forest:
        Does not require feature scaling and can model
        non-linear relationships between features.
    """

    models = {

        "logistic_regression": Pipeline(
            [
                (
                    "scaler",
                    StandardScaler(),
                ),
                (
                    "model",
                    LogisticRegression(
                        max_iter=2000,
                        random_state=42,
                    ),
                ),
            ]
        ),

        "random_forest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
        ),
    }

    return models


# ============================================================
# CROSS VALIDATION
# ============================================================

def evaluate_cross_validation(
    model,
    X,
    y,
) -> float:

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring="f1_macro",
    )

    print(
        f"Cross-validation F1: "
        f"{scores.mean():.3f} "
        f"+/- {scores.std():.3f}"
    )

    return scores.mean()


# ============================================================
# MAIN TRAINING
# ============================================================

def main():

    print()
    print("=" * 70)
    print("LLM AUTOPILOT - COMPLEXITY CLASSIFIER")
    print("=" * 70)

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    X, y = load_dataset()

    print_dataset_statistics(
        X,
        y,
    )

    # --------------------------------------------------------
    # Train/test split
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print()
    print(
        f"Training examples : {len(X_train)}"
    )

    print(
        f"Testing examples  : {len(X_test)}"
    )

    # --------------------------------------------------------
    # Candidate models
    # --------------------------------------------------------

    candidates = build_models()

    best_name = None
    best_model = None
    best_f1 = -1.0
    best_accuracy = 0.0

    # --------------------------------------------------------
    # Train and evaluate each model
    # --------------------------------------------------------

    for name, model in candidates.items():

        print()
        print("=" * 70)
        print(f"MODEL: {name}")
        print("=" * 70)

        # ----------------------------------------------------
        # Cross-validation
        # ----------------------------------------------------

        cv_f1 = evaluate_cross_validation(
            model,
            X_train,
            y_train,
        )

        # ----------------------------------------------------
        # Train
        # ----------------------------------------------------

        model.fit(
            X_train,
            y_train,
        )

        # ----------------------------------------------------
        # Predict
        # ----------------------------------------------------

        predictions = model.predict(
            X_test
        )

        # ----------------------------------------------------
        # Metrics
        # ----------------------------------------------------

        accuracy = accuracy_score(
            y_test,
            predictions,
        )

        macro_f1 = f1_score(
            y_test,
            predictions,
            average="macro",
        )

        print()
        print(
            f"Test Accuracy : {accuracy:.3f}"
        )

        print(
            f"Test Macro F1 : {macro_f1:.3f}"
        )

        # ----------------------------------------------------
        # Confusion matrix
        # ----------------------------------------------------

        print()
        print(
            "Confusion Matrix "
            "(rows=true, cols=predicted)"
        )

        matrix = confusion_matrix(
            y_test,
            predictions,
            labels=[1, 2, 3],
        )

        print(
            matrix
        )

        # ----------------------------------------------------
        # Classification report
        # ----------------------------------------------------

        print()
        print(
            classification_report(
                y_test,
                predictions,
                labels=[1, 2, 3],
                target_names=[
                    "Tier 1 - Simple",
                    "Tier 2 - Moderate",
                    "Tier 3 - Complex",
                ],
                zero_division=0,
            )
        )

        # ----------------------------------------------------
        # Select best model
        #
        # Macro F1 is used instead of accuracy because
        # we want good performance across ALL three tiers.
        # ----------------------------------------------------

        if macro_f1 > best_f1:

            best_f1 = macro_f1
            best_accuracy = accuracy

            best_name = name
            best_model = model

    # ========================================================
    # FINAL RESULT
    # ========================================================

    print()
    print("=" * 70)
    print("BEST MODEL")
    print("=" * 70)

    print(
        f"Model       : {best_name}"
    )

    print(
        f"Accuracy    : {best_accuracy:.3f}"
    )

    print(
        f"Macro F1    : {best_f1:.3f}"
    )

    # --------------------------------------------------------
    # Quality warning
    # --------------------------------------------------------

    if best_f1 < 0.80:

        print()
        print(
            "WARNING:"
        )

        print(
            "Macro F1 is below the V1 target of 0.80."
        )

        print(
            "Consider improving the dataset or "
            "feature extraction before relying on "
            "the classifier for routing."
        )

    # ========================================================
    # SAVE MODEL
    # ========================================================

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_bundle = {
        "model": best_model,
        "model_name": best_name,
        "feature_names": FEATURE_NAMES,
        "feature_version": FEATURE_VERSION,
        "num_features": len(FEATURE_NAMES),
        "accuracy": best_accuracy,
        "macro_f1": best_f1,
        "classes": [1, 2, 3],
    }

    joblib.dump(
        model_bundle,
        MODEL_PATH,
    )

    print()
    print("=" * 70)
    print("MODEL SAVED")
    print("=" * 70)

    print(
        f"Path: {MODEL_PATH}"
    )

    print(
        f"Feature version: {FEATURE_VERSION}"
    )

    print(
        f"Features: {len(FEATURE_NAMES)}"
    )

    print("=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()