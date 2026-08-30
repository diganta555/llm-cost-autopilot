"""
Phase 8: Train the model-routing predictor (v2 -- capability-vector fix).

This replaces the v7 approach, which one-hot encoded candidate_model
BY NAME. That failed for one concrete reason, confirmed directly:
none of your registry's model names ("gpt-4o", "claude-haiku", etc.)
appear anywhere in the Kairos training data ("gpt-4-1106-preview",
"claude-v2", etc.), so every real candidate would have been encoded
as an all-zero "unknown" vector -- the router would have learned
real preferences among 64 models it will never route to again, and
nothing useful about the 6 it actually serves.

Fix: encode each candidate by its CAPABILITY VECTOR (price, context
window, benchmark-style score) instead of its name. A model's
capabilities generalize; its name does not.

Input:
    data/kairos/kairos_routing.csv  -- must include capability columns
    (see prepare_kairos.py v2), not just candidate_model as a string.

Output:
    models/routing_predictor.joblib
"""

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "kairos" / "kairos_routing.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "routing_predictor.joblib"

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from llm_autopilot.complexity import extract_features, FEATURE_NAMES

VERSION = "v3_cost_adjusted"

# The core fix for the cost-erosion problem found in load testing: train
# on UTILITY (quality minus a cost penalty), not raw quality alone. This
# is the deeper version of what the earlier threshold-calibration was
# working around after the fact -- the predictor had zero cost signal
# in its training objective, so it learned "which model generally
# answers better" with no regard for what that costs. Baking cost into
# the training label itself, instead of gating the prediction
# afterward, is the correct fix.
#
# LAMBDA_COST controls how much a cost difference matters relative to a
# quality difference (0 = pure quality, same as the old behavior;
# higher = more cost-averse). There's no theoretically "correct" value
# -- this is a business tradeoff, start conservative and tune based on
# real results.
LAMBDA_COST = 0.15


def compute_utility(df: pd.DataFrame, lambda_cost: float = LAMBDA_COST) -> pd.DataFrame:
    """Adds a 'utility' column: target_score minus a normalized cost
    penalty. Pairwise labels are built from THIS, not target_score
    directly -- so a much cheaper model with slightly lower quality can
    legitimately beat a pricier model with slightly higher quality,
    instead of the model always favoring whichever scored marginally
    higher regardless of what it costs."""
    df = df.copy()
    combined_price = df["input_price_per_1m"] + df["output_price_per_1m"]
    # log1p because price spans a huge range (near-$0 local models to
    # $10+/1M premium models) -- raw min-max would let a few expensive
    # outliers dominate the normalization.
    log_cost = np.log1p(combined_price)
    cost_range = log_cost.max() - log_cost.min()
    normalized_cost = (log_cost - log_cost.min()) / cost_range if cost_range > 0 else 0.0
    df["utility"] = df["target_score"] - lambda_cost * normalized_cost
    return df

# The capability columns prepare_kairos.py v2 is expected to produce.
# Keep this list and prepare_kairos.py's OUTPUT_COLUMNS in sync --
# same discipline as FEATURE_NAMES in complexity.py.
CAPABILITY_COLUMNS = [
    "input_price_per_1m",
    "output_price_per_1m",
    "context_window",
    "capability_score",
]


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Run prepare_kairos.py first (requires internet access to "
            "Hugging Face -- run this on your own machine, not in a "
            "restricted sandbox)."
        )

    df = pd.read_csv(DATA_PATH)

    missing = [c for c in CAPABILITY_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset is missing capability columns: {missing}\n"
            "This usually means prepare_kairos.py wrote the OLD schema "
            "(candidate_model as a name) instead of the v2 schema "
            "(capability numbers). Re-run the updated prepare_kairos.py."
        )

    df["prompt"] = df["prompt"].astype(str).str.strip()
    df["target_score"] = pd.to_numeric(df["target_score"], errors="coerce")
    for col in CAPABILITY_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["prompt", "target_score", *CAPABILITY_COLUMNS])
    df = df[df["prompt"] != ""]
    df = df.reset_index(drop=True)

    return df


def create_prompt_split(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    """Split by prompt, not by row -- the same prompt appears under many
    candidate models, so a random row split would leak it across train
    and test. Same lesson as the complexity classifier's template
    leakage, applied here too."""
    prompts = df["prompt"].drop_duplicates().to_numpy()
    rng = np.random.default_rng(seed)
    rng.shuffle(prompts)

    split = int(len(prompts) * (1 - test_size))
    train_prompts = set(prompts[:split])
    test_prompts = set(prompts[split:])

    train_df = df[df["prompt"].isin(train_prompts)].reset_index(drop=True)
    test_df = df[df["prompt"].isin(test_prompts)].reset_index(drop=True)
    return train_df, test_df


def _print_progress(label: str, done: int, total: int, start_time: float, every: int = 5000) -> None:
    """Prints '% remaining' with a real ETA computed from actual elapsed
    time -- not a guess. Only prints every `every` items so it doesn't
    itself slow down a hot loop."""
    if done % every != 0 and done != total:
        return
    elapsed = time.time() - start_time
    pct = done / total * 100 if total else 100
    rate = done / elapsed if elapsed > 0 else 0
    remaining = (total - done) / rate if rate > 0 else 0
    print(
        f"{label}: {done:,}/{total:,} ({pct:.1f}%) "
        f"| elapsed {elapsed/60:.1f}m | ETA {remaining/60:.1f}m remaining",
        flush=True,
    )


def build_pairwise_dataset(df: pd.DataFrame, max_pairs_per_prompt: int = 20) -> pd.DataFrame:
    """For each prompt, every pair of candidates with different UTILITY
    (not raw quality) becomes one training example of 'A should beat
    B'. This is the change that makes cost part of what the model
    learns: a cheap model with slightly lower quality can win here if
    its utility (quality minus cost penalty) is higher -- something
    that was structurally impossible when pairs were built from raw
    target_score alone."""
    rows = []
    groups = df.groupby("prompt", sort=False)
    total_prompts = df["prompt"].nunique()
    start_time = time.time()

    for i, (prompt, group) in enumerate(groups, 1):
        group = group.sort_values("utility", ascending=False)
        records = group.to_dict("records")
        if len(records) < 2:
            _print_progress("Building pairs", i, total_prompts, start_time)
            continue

        pairs = 0
        for a_idx in range(len(records)):
            for b_idx in range(a_idx + 1, len(records)):
                if records[a_idx]["utility"] == records[b_idx]["utility"]:
                    continue
                rows.append({
                    "prompt": prompt,
                    **{f"a_{c}": records[a_idx][c] for c in CAPABILITY_COLUMNS},
                    **{f"b_{c}": records[b_idx][c] for c in CAPABILITY_COLUMNS},
                    "label": 1,
                })
                pairs += 1
                if pairs >= max_pairs_per_prompt:
                    break
            if pairs >= max_pairs_per_prompt:
                break

        _print_progress("Building pairs", i, total_prompts, start_time)

    pairs_df = pd.DataFrame(rows)

    # Balance with reversed pairs (A/B swapped, label flipped) -- same
    # augmentation as the v7 script, just on capability columns now.
    reversed_df = pairs_df.copy()
    for c in CAPABILITY_COLUMNS:
        reversed_df[f"a_{c}"], reversed_df[f"b_{c}"] = pairs_df[f"b_{c}"], pairs_df[f"a_{c}"]
    reversed_df["label"] = 0

    return pd.concat([pairs_df, reversed_df], ignore_index=True)


def build_features(pairs_df: pd.DataFrame) -> np.ndarray:
    """Complexity features (what kind of prompt is this) + candidate A's
    capability vector + candidate B's capability vector + their
    difference. The model learns: given this prompt and these two
    capability profiles, which one wins.

    This is the step most likely to explain most of a multi-hour
    runtime -- extract_features() runs several regex passes per prompt,
    and this calls it once per PAIR (millions of rows), not once per
    unique prompt."""
    total = len(pairs_df)
    start_time = time.time()
    complexity_rows = []
    for i, p in enumerate(pairs_df["prompt"], 1):
        complexity_rows.append(extract_features(p).to_vector())
        _print_progress("Extracting complexity features", i, total, start_time)

    complexity = np.array(complexity_rows, dtype=np.float32)
    a = pairs_df[[f"a_{c}" for c in CAPABILITY_COLUMNS]].to_numpy(dtype=np.float32)
    b = pairs_df[[f"b_{c}" for c in CAPABILITY_COLUMNS]].to_numpy(dtype=np.float32)
    diff = a - b
    return np.hstack([complexity, a, b, diff])


def main():
    print("=" * 70)
    print("ROUTING PREDICTOR -- v2 (capability vectors)")
    print("=" * 70)

    df = load_data()
    df = compute_utility(df)
    print(f"Utility computed with LAMBDA_COST={LAMBDA_COST} "
          f"(mean quality-vs-utility gap: {(df['target_score'] - df['utility']).mean():.4f})")
    print(f"Rows: {len(df):,} | unique prompts: {df['prompt'].nunique():,}")

    train_df, test_df = create_prompt_split(df)
    print(f"Train prompts: {train_df['prompt'].nunique():,} | Test prompts: {test_df['prompt'].nunique():,}")

    train_pairs = build_pairwise_dataset(train_df)
    test_pairs = build_pairwise_dataset(test_df)
    print(f"Train pairs: {len(train_pairs):,} | Test pairs: {len(test_pairs):,}")

    X_train = build_features(train_pairs)
    y_train = train_pairs["label"].to_numpy()
    X_test = build_features(test_pairs)
    y_test = test_pairs["label"].to_numpy()

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, random_state=42)),
    ])
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"\nPairwise test accuracy: {acc:.3f}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model,
        "version": VERSION,
        "capability_columns": CAPABILITY_COLUMNS,
        "feature_names": FEATURE_NAMES,
        "pairwise_accuracy": float(acc),
    }
    joblib.dump(bundle, MODEL_PATH)
    print(f"\nSaved to {MODEL_PATH}")


if __name__ == "__main__":
    main()