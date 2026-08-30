"""
Prepare the Kairos Routing dataset for LLM Autopilot -- v2.

CHANGE FROM v1: this version keeps the model CAPABILITY columns
(price, context window, benchmark-style score) instead of just the
candidate_model name string. This is the actual fix for the routing
predictor's core problem: none of your registry's model names exist
in Kairos's training data, so a name-based router could never say
anything useful about your real models. A capability-based router
can, because capabilities generalize even when names don't.

Input:
    Hugging Face: sijirama/kairos-routing
    (requires real internet access -- run this on your own machine)

Output:
    data/kairos/kairos_routing.csv
"""

from pathlib import Path
import ast
import csv
from datasets import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "kairos"
OUTPUT_PATH = DATA_DIR / "kairos_routing.csv"

OUTPUT_COLUMNS = [
    "prompt",
    "input_price_per_1m",
    "output_price_per_1m",
    "context_window",
    "capability_score",
    "target_score",
]


def normalize_prompt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            try:
                return normalize_prompt(ast.literal_eval(value))
            except (ValueError, SyntaxError):
                pass
        return value
    if isinstance(value, list):
        parts = []
        for message in value:
            if isinstance(message, dict):
                content = message.get("content", "")
                if content:
                    parts.append(str(content).strip())
            elif isinstance(message, str) and message.strip():
                parts.append(message.strip())
        return "\n\n".join(parts)
    return str(value).strip()


def safe_float(value):
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def get_first(row, names, default=None):
    for name in names:
        if name in row:
            return row[name]
    return default


def prepare_row(row):
    """
    Pull capability fields directly from Kairos's per-route metadata
    (the dataset card documents these as real columns on each row --
    price, context window, param count, benchmark scores). If your
    actual pull has slightly different column names than guessed here,
    check dataset.column_names (printed by main() below) and adjust
    the name lists -- don't guess blind against the real schema.
    """
    prompt = normalize_prompt(get_first(row, ["prompt"]))

    input_price = safe_float(get_first(row, ["input_price_per_1m", "input_price", "price_input"]))
    output_price = safe_float(get_first(row, ["output_price_per_1m", "output_price", "price_output"]))
    context_window = safe_float(get_first(row, ["context_window", "max_context"]))

    # Combine whatever benchmark columns exist into one 0-1-ish score.
    # Real benchmark columns per the dataset card: mmlu_pro, gpqa,
    # humaneval, gsm8k, ifeval, arena_elo (some may be missing per row).
    benchmark_fields = ["mmlu_pro", "gpqa", "humaneval", "gsm8k", "ifeval"]
    scores = [safe_float(row.get(f)) for f in benchmark_fields]
    scores = [s for s in scores if s is not None]
    capability_score = sum(scores) / len(scores) if scores else None

    target_score = safe_float(get_first(row, ["target_score", "score"]))

    return {
        "prompt": prompt,
        "input_price_per_1m": input_price,
        "output_price_per_1m": output_price,
        "context_window": context_window,
        "capability_score": capability_score,
        "target_score": target_score,
    }


def validate_row(row) -> bool:
    if not row["prompt"].strip():
        return False
    if row["target_score"] is None:
        return False
    # Capability fields can be individually missing for some rows/sources
    # -- require at least SOME capability signal, not all four, so we
    # don't throw away large chunks of the dataset over one missing field.
    capability_fields = ["input_price_per_1m", "output_price_per_1m", "context_window", "capability_score"]
    if all(row[f] is None for f in capability_fields):
        return False
    return True


def main():
    print("=" * 70)
    print("KAIROS ROUTING DATA PREPARATION (v2, capability columns)")
    print("=" * 70)

    print("\nLoading Kairos dataset...")
    dataset = load_dataset("sijirama/kairos-routing")
    train = dataset["train"]

    print(f"Source rows: {len(train):,}")
    print("\nSource columns:")
    for column in train.column_names:
        print(f"  - {column}")

    print("\nPreparing records...")
    rows, invalid_rows, seen = [], 0, set()

    for row in train:
        prepared = prepare_row(row)
        if not validate_row(prepared):
            invalid_rows += 1
            continue

        key = (prepared["prompt"], prepared["input_price_per_1m"], prepared["output_price_per_1m"])
        if key in seen:
            continue
        seen.add(key)
        rows.append(prepared)

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 70)
    print("PREPARATION COMPLETE")
    print("=" * 70)
    print(f"Source rows  : {len(train):,}")
    print(f"Valid rows   : {len(rows):,}")
    print(f"Invalid rows : {invalid_rows:,}")
    print(f"Output       : {OUTPUT_PATH}")

    if rows:
        print("\nExample normalized record:")
        for key, value in rows[0].items():
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()