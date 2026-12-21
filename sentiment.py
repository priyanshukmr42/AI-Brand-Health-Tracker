import sys
from pathlib import Path
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

BASE = Path(__file__).resolve().parent
IN_CSV = BASE / "brand_reviews_balanced_sample.csv"
OUT_CSV = BASE / "sentiment_scores.csv"
SUMMARY_CSV = BASE / "brand_sentiment_summary.csv"

POS_THRESHOLD = 0.05
NEG_THRESHOLD = -0.05


def label_from_compound(score):
    if score >= POS_THRESHOLD:
        return "positive"
    if score <= NEG_THRESHOLD:
        return "negative"
    return "neutral"


def main():
    if not IN_CSV.exists():
        sys.exit(f"missing input: {IN_CSV}\nrun build_dataset.py first")

    df = pd.read_csv(IN_CSV, encoding="utf-8-sig")
    print(f"loaded {len(df):,} reviews")

    analyzer = SentimentIntensityAnalyzer()
    texts = (df["review_title"].fillna("") + ". " + df["review_text"].fillna("")).str.strip()

    scores = texts.map(lambda t: analyzer.polarity_scores(t))
    df["compound"] = scores.map(lambda d: d["compound"])
    df["vader_pos"] = scores.map(lambda d: d["pos"])
    df["vader_neg"] = scores.map(lambda d: d["neg"])
    df["vader_neu"] = scores.map(lambda d: d["neu"])
    df["sentiment"] = df["compound"].map(label_from_compound)
    df["confidence"] = df["compound"].abs()

    keep = ["review_id", "brand", "asin", "rating", "review_date",
            "verified_purchase", "review_title", "review_text",
            "compound", "vader_pos", "vader_neg", "vader_neu",
            "sentiment", "confidence"]
    out = df[keep].copy()
    out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"wrote {OUT_CSV.name} ({len(out):,} rows)")

    rows = []
    for brand, g in out.groupby("brand"):
        rows.append({
            "brand": brand,
            "reviews": len(g),
            "avg_rating": round(g["rating"].mean(), 2),
            "avg_compound": round(g["compound"].mean(), 3),
            "positive_share": round((g["sentiment"] == "positive").mean() * 100, 1),
            "neutral_share": round((g["sentiment"] == "neutral").mean() * 100, 1),
            "negative_share": round((g["sentiment"] == "negative").mean() * 100, 1),
            "verified_share": round((g["verified_purchase"].astype(str).str.lower() == "true").mean() * 100, 1),
            "low_confidence_share": round((g["confidence"] < 0.2).mean() * 100, 1),
        })
    summary = pd.DataFrame(rows).sort_values("avg_compound", ascending=False)
    summary.to_csv(SUMMARY_CSV, index=False, encoding="utf-8-sig")
    print(f"wrote {SUMMARY_CSV.name}")
    print()
    print(summary.to_string(index=False))

    print()
    print("VADER label vs star rating (all brands):")
    df["rating_class"] = pd.cut(df["rating"], bins=[0, 2, 3, 5],
                                labels=["1-2 stars", "3 stars", "4-5 stars"])
    print((pd.crosstab(df["rating_class"], df["sentiment"], normalize="index") * 100).round(1).to_string())
    print()
    print("A star rating is not ground truth — treat this as agreement, not accuracy.")
    print(f"ambiguous reviews (|compound| < 0.2): {(df['confidence'] < 0.2).mean() * 100:.1f}%")


if __name__ == "__main__":
    main()
