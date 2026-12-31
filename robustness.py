import re
import sys
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
SAMPLE_CSV = BASE / "brand_reviews_balanced_sample.csv"
IN_CSV = BASE / "sentiment_scores.csv"
FLAG_CSV = BASE / "robustness_flagged.csv"
SUM_CSV = BASE / "robustness_summary.csv"

BURST_SAME_PRODUCT = 3     # same reviewer, same phone, 3+ reviews
REVIEWER_VOLUME = 10       # same reviewer across the dataset, 10+ reviews


def text_key(t):
    """Lowercase, letters and digits only — catches copy-paste with a changed comma."""
    return re.sub(r"[^a-z0-9 ]", "", str(t).lower()).strip()


def main():
    for p in (SAMPLE_CSV, IN_CSV):
        if not p.exists():
            sys.exit(f"missing input: {p}")

    sample = pd.read_csv(SAMPLE_CSV, encoding="utf-8-sig")
    scores = pd.read_csv(IN_CSV, encoding="utf-8-sig")
    df = sample.merge(scores[["review_id", "sentiment"]], on="review_id", how="left")
    df["text_key"] = df["review_text"].map(text_key)
    reasons = pd.Series("", index=df.index)

    # 1. same text, same product, different reviewers -> copy-paste campaign
    dup = df[df.duplicated(subset=["asin", "text_key"], keep=False)]
    dup = dup[dup["text_key"].str.len() > 20]
    reasons.loc[dup.index] += "copy-paste|"

    # 2. one reviewer hammering one product
    burst = df.groupby(["reviewer", "asin"]).size()
    burst = burst[burst >= BURST_SAME_PRODUCT].index
    for reviewer, asin in burst:
        m = (df["reviewer"] == reviewer) & (df["asin"] == asin)
        reasons.loc[m] += "burst|"

    # 3. reviewers with very high totals (review-for-hire pattern)
    heavy = df["reviewer"].value_counts()
    heavy = heavy[(heavy >= REVIEWER_VOLUME) & (df["reviewer"] != "Amazon Customer")].index
    reasons.loc[df["reviewer"].isin(heavy)] += "high-volume reviewer|"

    df["flag"] = reasons.str.strip("|")
    flagged = df[df["flag"] != ""]

    flagged[["review_id", "brand", "asin", "rating", "reviewer", "flag", "review_text"]] \
        .sort_values(["flag", "brand"]).to_csv(FLAG_CSV, index=False, encoding="utf-8-sig")

    # ---- does removing them change anything?
    rows = []
    for brand, g in df.groupby("brand"):
        clean = g[g["flag"] == ""]
        rows.append({
            "brand": brand,
            "reviews_total": len(g),
            "reviews_flagged": int((g["flag"] != "").sum()),
            "flagged_pct": round((g["flag"] != "").mean() * 100, 1),
            "positive_all": round((g["sentiment"] == "positive").mean() * 100, 1),
            "positive_clean": round((clean["sentiment"] == "positive").mean() * 100, 1),
            "negative_all": round((g["sentiment"] == "negative").mean() * 100, 1),
            "negative_clean": round((clean["sentiment"] == "negative").mean() * 100, 1),
        })
    summary = pd.DataFrame(rows)
    summary["positive_shift_pts"] = (summary["positive_clean"] - summary["positive_all"]).round(1)
    summary["negative_shift_pts"] = (summary["negative_clean"] - summary["negative_all"]).round(1)
    summary.to_csv(SUM_CSV, index=False, encoding="utf-8-sig")

    print(f"wrote {FLAG_CSV.name} ({len(flagged):,} flagged of {len(df):,})")
    print(f"wrote {SUM_CSV.name}")
    print()
    print(summary.to_string(index=False))
    print()
    print("Flag breakdown:")
    print(flagged["flag"].value_counts().to_string())
    print()
    worst = summary["positive_shift_pts"].abs().max()
    print(f"Largest movement from removing flagged reviews: {worst} points. "
          f"{'Rankings hold.' if worst < 2 else 'Rankings move — say so in the report.'}")


if __name__ == "__main__":
    main()


