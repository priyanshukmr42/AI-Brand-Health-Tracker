import re
import sys
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent
IN_CSV = BASE / "sentiment_scores.csv"
OUT_CSV = BASE / "review_themes.csv"
SUMMARY_CSV = BASE / "theme_summary.csv"

THEMES = {
    "battery":        r"batter(?:y|ies)|charge|charging|charger|power ?bank|drains?|dying|dies",
    "camera":         r"camera|photo|picture|video|selfie|megapixel|flash|zoom",
    "screen":         r"screen|display|touch ?screen|lcd|oled|resolution|brightness|cracked screen",
    "performance":    r"slow|fast|lag|laggy|speed|processor|ram|storage|memory|hang(?:s|ing)?|freez",
    "price_value":    r"price|cheap|expensive|value|worth|money|cost|affordable|overpriced|deal",
    "delivery":       r"deliver|shipping|shipped|arrived|package|packaging|late|on time|tracking|courier",
    "seller_support": r"seller|support|customer service|warranty|refund|return|replacement|contact(?:ed)? (?:the )?seller",
    "build_quality":  r"build|quality|durable|sturdy|flimsy|plastic|scratch|broken|broke|crack|damaged",
    "connectivity":   r"signal|network|carrier|unlock(?:ed)?|sim|verizon|at&t|t-?mobile|sprint|wifi|bluetooth|lte|4g|5g",
    "software":       r"android|ios|update|software|app|apps|bloatware|version|settings|google play|itunes",
}


def mention_counts(text, patterns):
    return {theme: int(bool(re.search(pattern, text, flags=re.IGNORECASE)))
            for theme, pattern in patterns.items()}


def main():
    if not IN_CSV.exists():
        sys.exit(f"missing input: {IN_CSV}\nrun sentiment.py first")

    df = pd.read_csv(IN_CSV, encoding="utf-8-sig")
    text = (df["review_title"].fillna("") + " " + df["review_text"].fillna("")).str.lower()

    flags = pd.DataFrame([mention_counts(t, THEMES) for t in text], index=df.index)
    out = pd.concat([df[["review_id", "brand", "rating", "review_date", "sentiment", "review_text"]], flags], axis=1)
    out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"wrote {OUT_CSV.name} ({len(out):,} rows, {len(THEMES)} themes)")

    rows = []
    for brand, g in out.groupby("brand"):
        for theme in THEMES:
            hit = g[g[theme] == 1]
            if hit.empty:
                continue
            rows.append({
                "brand": brand,
                "theme": theme,
                "reviews_mentioning": len(hit),
                "share_of_brand_pct": round(len(hit) / len(g) * 100, 1),
                "negative_share_pct": round((hit["sentiment"] == "negative").mean() * 100, 1),
                "positive_share_pct": round((hit["sentiment"] == "positive").mean() * 100, 1),
                "avg_rating": round(hit["rating"].mean(), 2),
            })
    summary = pd.DataFrame(rows).sort_values(["theme", "brand"])
    summary.to_csv(SUMMARY_CSV, index=False, encoding="utf-8-sig")
    print(f"wrote {SUMMARY_CSV.name}")

    print()
    print("Most negative themes:")
    print(summary.sort_values("negative_share_pct", ascending=False).head(12).to_string(index=False))

    print()
    print("Theme reach (% of all reviews mentioning):")
    print(out[list(THEMES)].mean().mul(100).round(1).sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
