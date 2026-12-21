import random
import sys
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent
IN_CSV = BASE / "sentiment_scores.csv"
OUT_CSV = BASE / "validation_sheet.csv"
TARGET = 200
SEED = 7


def main():
    if not IN_CSV.exists():
        sys.exit(f"missing input: {IN_CSV}\nrun sentiment.py first")

    df = pd.read_csv(IN_CSV, encoding="utf-8-sig")
    df["rating_class"] = pd.cut(df["rating"], bins=[0, 2, 3, 5],
                                labels=["1-2 stars", "3 stars", "4-5 stars"])

    per_cell = TARGET // (df["brand"].nunique() * df["rating_class"].nunique())
    rng = random.Random(SEED)

    picked = []
    for (brand, klass), g in df.groupby(["brand", "rating_class"], observed=True):
        take = min(per_cell, len(g))
        picked.append(g.sample(n=take, random_state=rng.randint(0, 10**6)))
    sheet = pd.concat(picked)

    sheet = sheet[["review_id", "brand", "review_title", "review_text"]].copy()
    sheet["your_label"] = ""
    sheet["notes"] = ""
    sheet = sheet.sort_values(["brand", "review_id"])
    sheet.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    print(f"wrote {OUT_CSV.name}: {len(sheet)} reviews")
    print(sheet["brand"].value_counts().to_string())


if __name__ == "__main__":
    main()
