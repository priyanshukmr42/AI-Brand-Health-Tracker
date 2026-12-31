import sys
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent
THEMES_CSV = BASE / "review_themes.csv"
SCORES_CSV = BASE / "sentiment_scores.csv"
OUT_BRAND = BASE / "brand_quarter_trend.csv"
OUT_THEME = BASE / "theme_quarter_trend.csv"

THEME_COLS = ["battery", "camera", "screen", "performance", "price_value",
              "delivery", "seller_support", "build_quality", "connectivity", "software"]


def main():
    for p in (THEMES_CSV, SCORES_CSV):
        if not p.exists():
            sys.exit(f"missing input: {p}")

    df = pd.read_csv(THEMES_CSV, encoding="utf-8-sig")
    df["review_date"] = pd.to_datetime(df["review_date"], errors="coerce")
    df = df.dropna(subset=["review_date"])
    df["quarter"] = df["review_date"].dt.to_period("Q").astype(str)

    rows = []
    for (brand, quarter), g in df.groupby(["brand", "quarter"]):
        rows.append({
            "brand": brand,
            "quarter": quarter,
            "reviews": len(g),
            "positive_share_pct": round((g["sentiment"] == "positive").mean() * 100, 1),
            "negative_share_pct": round((g["sentiment"] == "negative").mean() * 100, 1),
            "avg_rating": round(g["rating"].mean(), 2),
        })
    trend = pd.DataFrame(rows).sort_values(["brand", "quarter"])
    trend.to_csv(OUT_BRAND, index=False, encoding="utf-8-sig")
    print(f"wrote {OUT_BRAND.name}")

    print()
    print("Positive share by quarter (%):")
    print(trend.pivot(index="brand", columns="quarter", values="positive_share_pct").to_string())
    print()
    print("Review volume by quarter:")
    print(trend.pivot(index="brand", columns="quarter", values="reviews").to_string())

    rows = []
    for (brand, quarter), g in df.groupby(["brand", "quarter"]):
        for theme in THEME_COLS:
            hit = g[g[theme] == 1]
            if len(hit) < 10:
                continue
            rows.append({
                "brand": brand, "quarter": quarter, "theme": theme,
                "mentions": len(hit),
                "share_pct": round(len(hit) / len(g) * 100, 1),
                "negative_share_pct": round((hit["sentiment"] == "negative").mean() * 100, 1),
            })
    theme_trend = pd.DataFrame(rows).sort_values(["brand", "theme", "quarter"])
    theme_trend.to_csv(OUT_THEME, index=False, encoding="utf-8-sig")
    print()
    print(f"wrote {OUT_THEME.name}")

    print()
    print("Biggest negative-share swings, first to last quarter:")
    moves = []
    for (brand, theme), g in theme_trend.groupby(["brand", "theme"]):
        g = g.sort_values("quarter")
        if len(g) < 2:
            continue
        moves.append({
            "brand": brand, "theme": theme,
            "first": f"{g.iloc[0]['quarter']} {g.iloc[0]['negative_share_pct']}%",
            "last": f"{g.iloc[-1]['quarter']} {g.iloc[-1]['negative_share_pct']}%",
            "change_pts": round(g.iloc[-1]["negative_share_pct"] - g.iloc[0]["negative_share_pct"], 1),
        })
    m = pd.DataFrame(moves).sort_values("change_pts", ascending=False)
    print(pd.concat([m.head(5), m.tail(3)]).to_string(index=False))


if __name__ == "__main__":
    main()
