"""
BSAC WinterLab 2026-27 | Track 01: AI Brand Health Tracker
Builds the cleaned, filtered review dataset for Apple / Samsung / Xiaomi.

Inputs (raw, never modified):
    20191226-items.csv      product catalogue  (asin -> brand, title, price, rating)
    20191226-reviews.csv    customer reviews   (asin, name, rating, date, verified, title, body)

Outputs:
    brand_reviews_2018-08_2019-12.csv    full window, all rows per brand
    brand_reviews_balanced_sample.csv    equal sample (cap per brand) for fair comparison
    data_dictionary.md                   column definitions

Source: Kaggle "Amazon Cell Phones Reviews" (grikomsn/amazon-cell-phones-reviews),
scraped 2019-12-26. US Amazon marketplace, English reviews.
"""
import csv
import hashlib
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
ITEMS = BASE / "items.csv"
REVIEWS = BASE / "reviews" / "20191226-reviews.csv"

BRANDS = ("Apple", "Samsung", "Xiaomi")
WINDOW_START = datetime(2018, 8, 1)
WINDOW_END = datetime(2019, 12, 31)
BALANCED_N = 3900              # equal reviews per brand (Xiaomi keeps 3,919, the smallest)
PER_PRODUCT_CAP = 60           # unused floor, kept for reference
MIN_WORDS = 3                  # a 2-word body carries no theme
SEED = 42


def norm(s):
    """Whitespace/case/HTML-entity cleanup; keeps the original in review_text."""
    s = (s or "")
    s = re.sub(r"<[^>]+>", " ", s)
    s = s.replace("&amp;", "&").replace("&#39;", "'").replace("&quot;", '"')
    s = re.sub(r"\s+", " ", s).strip()
    return s


def main():
    for p in (ITEMS, REVIEWS):
        if not p.exists():
            sys.exit(f"missing input: {p}")

    # ---- 1. product catalogue: asin -> brand / title / price
    products = {}
    with open(ITEMS, encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            brand = (r["brand"] or "").strip()
            products[r["asin"]] = {
                "brand": brand,
                "product_title": norm(r["title"]),
                "price": r["price"],
                "product_rating": r["rating"],
            }
    unassigned = sum(1 for p in products.values() if not p["brand"])

    # ---- 2. read reviews, join brand, apply window
    rows = []
    seen_hash = Counter()
    stats = defaultdict(lambda: {"raw": 0, "out_of_window": 0, "bad_date": 0,
                                 "short": 0, "exact_dupe": 0, "kept": 0})

    with open(REVIEWS, encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            brand = products.get(r["asin"], {}).get("brand", "")
            if brand not in BRANDS:
                continue
            s = stats[brand]
            s["raw"] += 1
            try:
                d = datetime.strptime(r["date"].strip(), "%B %d, %Y")
            except ValueError:
                s["bad_date"] += 1
                continue
            if not (WINDOW_START <= d <= WINDOW_END):
                s["out_of_window"] += 1
                continue

            text = norm(r["body"])
            if len(text.split()) < MIN_WORDS:
                s["short"] += 1
                continue

            # exact-duplicate detection (same author + same text + same product)
            h = hashlib.md5(
                f"{r['asin']}|{r['name']}|{text}".lower().encode()
            ).hexdigest()
            seen_hash[(brand, h)] += 1
            if seen_hash[(brand, h)] > 1:
                s["exact_dupe"] += 1
                continue

            rows.append({
                "brand": brand,
                "asin": r["asin"],
                "product_title": products[r["asin"]]["product_title"],
                "price_usd": products[r["asin"]]["price"],
                "rating": r["rating"],
                "review_date": d.strftime("%Y-%m-%d"),
                "review_year": d.year,
                "verified_purchase": r["verified"].strip().lower(),
                "reviewer": r["name"],
                "review_title": norm(r["title"]),
                "review_text": text,
                "helpful_votes": r["helpfulVotes"],
                "word_count": len(text.split()),
                "source": "Amazon.com reviews, Kaggle grikomsn/amazon-cell-phones-reviews, scraped 2019-12-26",
            })
            s["kept"] += 1

    rows.sort(key=lambda x: (x["brand"], x["review_date"], x["asin"]))
    for i, row in enumerate(rows, 1):
        row["review_id"] = f"R{i:06d}"

    cols = ["review_id", "brand", "asin", "price_usd", "rating", "review_date",
        "verified_purchase", "reviewer", "review_title", "review_text",
        "helpful_votes"]
    
    def write(path, data):
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(data)

    full_path = BASE / "brand_reviews_2018-08_2019-12.csv"
    write(full_path, rows)

    # ---- 3. equal-sample: exactly BALANCED_N reviews per brand, allocated
    #        across that brand's products in proportion to review volume, with a
    #        per-product cap so one bestselling model cannot dominate the brand
    rng = random.Random(SEED)
    balanced = []
    by_brand = defaultdict(list)
    for r in rows:
        by_brand[r["brand"]].append(r)

    def allocate(counts, n, cap):
        """largest-remainder allocation of n slots over products, capped at cap"""
        total = sum(counts.values())
        quota = {a: min(c, cap, n * c / total) for a, c in counts.items()}
        # integer floor, then hand out the remainder by largest fractional part
        alloc = {a: int(q) for a, q in quota.items()}
        left = n - sum(alloc.values())
        order = sorted(counts, key=lambda a: (-(quota[a] - alloc[a]), -counts[a]))
        while left > 0:
            moved = False
            for a in order:
                if left <= 0:
                    break
                if alloc[a] < min(counts[a], cap):
                    alloc[a] += 1
                    left -= 1
                    moved = True
            if not moved:      # pool too small to reach n at this cap
                break
        return alloc

    for brand, data in by_brand.items():
        per_product = defaultdict(list)
        for r in data:
            per_product[r["asin"]].append(r)
        counts = {a: len(v) for a, v in per_product.items()}
        # proportional to each product's review volume (stratified); the cap only
        # stops a single model from taking more than half of its brand's sample
        alloc = allocate(counts, BALANCED_N, BALANCED_N // 2)
        for asin, k in alloc.items():
            sample = rng.sample(per_product[asin], k)
            balanced.extend(sample)
    balanced.sort(key=lambda x: (x["brand"], x["review_date"]))

    bal_path = BASE / "brand_reviews_balanced_sample.csv"
    write(bal_path, balanced)

    # ---- 4. report
    print(f"products in catalogue: {len(products)} (no brand: {unassigned})")
    print(f"brands kept: {', '.join(BRANDS)} | window {WINDOW_START:%Y-%m-%d}..{WINDOW_END:%Y-%m-%d}")
    print()
    print(f"{'brand':10}{'raw':>8}{'out window':>12}{'short':>8}{'dupes':>8}{'kept':>8}{'balanced':>10}")
    for b in BRANDS:
        s = stats[b]
        bal_n = sum(1 for r in balanced if r["brand"] == b)
        print(f"{b:10}{s['raw']:>8}{s['out_of_window']:>12}{s['short']:>8}"
              f"{s['exact_dupe']:>8}{s['kept']:>8}{bal_n:>10}")
    print(f"{'TOTAL':10}{sum(s['raw'] for s in stats.values()):>8}"
          f"{sum(s['out_of_window'] for s in stats.values()):>12}"
          f"{sum(s['short'] for s in stats.values()):>8}"
          f"{sum(s['exact_dupe'] for s in stats.values()):>8}"
          f"{len(rows):>8}{len(balanced):>10}")
    print()

    # validation checks the brief asks for
    print("--- validation ---")
    avg = defaultdict(list)
    rating_mix = defaultdict(Counter)
    for r in rows:
        avg[r["brand"]].append(int(r["rating"]))
        rating_mix[r["brand"]][r["rating"]] += 1
    for b in BRANDS:
        a = avg[b]
        print(f"{b}: n={len(a)} avg_rating={sum(a)/len(a):.2f} "
              f"1-star={rating_mix[b]['1']/len(a)*100:.1f}% "
              f"5-star={rating_mix[b]['5']/len(a)*100:.1f}% "
              f"verified={sum(1 for r in rows if r['brand']==b and r['verified_purchase']=='true')/len(a)*100:.0f}%")
    print(f"duplicate review_id check: {len({r['review_id'] for r in rows}) == len(rows)}")
    print(f"null text rows: {sum(1 for r in rows if not r['review_text'])}")
    print(f"date range: {rows[0]['review_date']} -> {max(r['review_date'] for r in rows)}")
    print(f"non-ascii bodies (possible non-English): "
          f"{sum(1 for r in rows if any(ord(c) > 127 for c in r['review_text']))}")
    print()

    # per-year volume, for the trend requirement
    print("--- reviews per year ---")
    yearly = defaultdict(Counter)
    for r in rows:
        yearly[r["brand"]][r["review_year"]] += 1
    years = sorted({r["review_year"] for r in rows})
    print("brand     " + "".join(f"{y:>8}" for y in years))
    for b in BRANDS:
        print(f"{b:10}" + "".join(f"{yearly[b][y]:>8}" for y in years))
    print()
    print(f"wrote {full_path.name} ({len(rows)} rows) and {bal_path.name} ({len(balanced)} rows)")


if __name__ == "__main__":
    main()