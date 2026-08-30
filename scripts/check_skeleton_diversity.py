"""
Measures real skeleton (sentence-shape) diversity in a labeled prompts
file -- the same check that caught the 30,000-row dataset's severe
template repetition (44.5% of rows from just 50 skeletons).

Run: uv run python scripts/check_skeleton_diversity.py data/labeled_prompts_llm_generated.csv
"""

import sys
from collections import Counter
import pandas as pd


def skeletonize(text: str) -> str:
    opening = text.split(":")[0]
    words = opening.split()[:12]
    return " ".join(words)


def main():
    if len(sys.argv) != 2:
        print("Usage: uv run python scripts/check_skeleton_diversity.py <csv_path>")
        sys.exit(1)

    path = sys.argv[1]
    df = pd.read_csv(path)
    df["skeleton"] = df["prompt"].apply(skeletonize)
    skeleton_counts = Counter(df["skeleton"])

    total = len(df)
    unique_skeletons = len(skeleton_counts)
    top50_coverage = sum(c for _, c in skeleton_counts.most_common(50))

    print("=" * 70)
    print(f"File: {path}")
    print("=" * 70)
    print(f"Total rows: {total:,}")
    print(f"Unique skeletons (first ~12 words): {unique_skeletons:,}")
    print(f"Rows covered by top 50 skeletons: {top50_coverage:,} ({top50_coverage/total*100:.1f}%)")
    print()
    print("Top 10 most repeated skeletons:")
    for skeleton, count in skeleton_counts.most_common(10):
        print(f"  {count:4d}x  {skeleton[:70]}")
    print()

    # Same threshold reasoning as the 30k-file diagnosis: 44.5% top-50
    # coverage was judged severe. Under 10% is a reasonable "healthy"
    # bar -- no hard science behind this exact number, just a sanity
    # check relative to what we already proved was bad.
    pct = top50_coverage / total * 100
    if pct > 25:
        print(f"VERDICT: SEVERE repetition ({pct:.1f}% in top 50) -- do not trust this file's accuracy numbers.")
    elif pct > 10:
        print(f"VERDICT: MODERATE repetition ({pct:.1f}% in top 50) -- usable but not great.")
    else:
        print(f"VERDICT: HEALTHY diversity ({pct:.1f}% in top 50).")


if __name__ == "__main__":
    main()