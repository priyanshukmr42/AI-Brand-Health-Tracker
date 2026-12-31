from pathlib import Path
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
SCORES = BASE / "sentiment_scores.csv"
THEMES = BASE / "review_themes.csv"
TREND = BASE / "brand_quarter_trend.csv"
evaluation_file = BASE / "evaluation_results.csv"

if evaluation_file.exists():
    evaluation_df = pd.read_csv(evaluation_file)
else:
    evaluation_df = pd.DataFrame()

FOCAL = "Apple"
THEME_COLS = ["battery", "camera", "screen", "performance", "price_value",
              "delivery", "seller_support", "build_quality", "connectivity", "software"]
THEME_NAMES = {"battery": "Battery & charging", "camera": "Camera", "screen": "Screen",
               "performance": "Speed & storage", "price_value": "Price & value",
               "delivery": "Delivery", "seller_support": "Seller & support",
               "build_quality": "Build quality", "connectivity": "Network & connectivity",
               "software": "Software & apps"}
BAND_ORDER = ["negative", "neutral", "positive"]
MIN_MENTIONS = 50

ACTIONS = {
    "camera": ("Run a camera check on every refurbished unit before listing and add a sample photo",
               "Refurb & seller operations", "Camera negative share"),
    "screen": ("Grade every screen in the listing (scratches, cracks) and tighten the cosmetic grade",
               "Refurb & seller operations", "Screen negative share"),
    "price_value": ("Reprice the refurbished lines against current flagships and state the condition grade clearly",
                    "Pricing", "Price/perception complaint share"),
    "performance": ("State processor, RAM and real-world speed for older models so expectations match the unit",
                    "Product marketing", "Speed complaint share"),
    "software": ("Publish the OS version and how long updates are supported for each model",
                 "Product marketing", "Software complaint share"),
    "build_quality": ("Improve packaging and touch-up checks before dispatch",
                      "Warehouse", "Build quality complaint share"),
    "seller_support": ("Set a 48-hour seller response SLA and a single returns path, then track seller ratings",
                       "Marketplace seller management", "Seller/support negative share"),
    "delivery": ("Move to a tracked carrier and a packaging standard",
                 "Logistics", "Delivery complaint share"),
    "battery": ("Disclose battery health on every refurbished listing",
                "Refurb & seller operations", "Battery complaint share"),
    "connectivity": ("Add a carrier compatibility checker to the listing page",
                     "Product team", "Connectivity complaint share"),
}

st.set_page_config(page_title="Brand Health Tracker", layout="wide")


@st.cache_data
def load():
    scores = pd.read_csv(SCORES, encoding="utf-8-sig", parse_dates=["review_date"])
    themes = pd.read_csv(THEMES, encoding="utf-8-sig", parse_dates=["review_date"])
    trend = pd.read_csv(TREND, encoding="utf-8-sig")
    return scores, themes, trend


for f in (SCORES, THEMES, TREND):
    if not f.exists():
        st.error(f"Missing {f.name}. Run sentiment.py, themes.py and trend.py first.")
        st.stop()

scores, themes, trend = load()

with st.sidebar:
    st.header("Filters")
    st.write(f"**Focal brand:** {FOCAL}")
    brands = st.multiselect("Brands in view", sorted(scores["brand"].unique()),
                            default=sorted(scores["brand"].unique()))
    lo, hi = scores["review_date"].min().date(), scores["review_date"].max().date()
    window = st.date_input("Date range", value=(lo, hi), min_value=lo, max_value=hi)
    ratings = st.multiselect("Star rating", [1, 2, 3, 4, 5], default=[1, 2, 3, 4, 5])
    verified_only = st.checkbox("Verified purchases only", value=False)

if FOCAL not in brands:
    st.warning(f"Keep {FOCAL} in the brand list to see the comparison.")
    st.stop()

mask = (
    scores["brand"].isin(brands)
    & scores["rating"].isin(ratings)
    & (scores["review_date"].dt.date >= window[0])
    & (scores["review_date"].dt.date <= (window[1] if len(window) > 1 else window[0]))
)
if verified_only:
    mask &= scores["verified_purchase"].astype(str).str.lower() == "true"
view = scores[mask]
if view.empty:
    st.warning("No reviews match these filters.")
    st.stop()

competitors = [b for b in brands if b != FOCAL]
focal_view = view[view["brand"] == FOCAL]

st.title("Brand health tracker")
st.caption(f"Focal brand: {FOCAL} · compared with {', '.join(competitors) or 'no competitor selected'} · "
           "Amazon.com mobile-phone reviews, Aug 2018 – Dec 2019 · VADER sentiment")

tab0, tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Focal vs competitor", "Brand comparison", "Themes", "Trend", "Reviews", "Model Evaluation"])

def theme_table():
    th = themes[themes["review_id"].isin(view["review_id"])]
    rows = []
    for t in THEME_COLS:
        row = {"theme": t, "name": THEME_NAMES[t]}
        for b in [FOCAL] + competitors:
            hit = th[(th["brand"] == b) & (th[t] == 1)]
            row[f"neg_{b}"] = round(hit["sentiment"].eq("negative").mean() * 100, 1) if len(hit) >= MIN_MENTIONS else float("nan")
            row[f"n_{b}"] = len(hit)
        comps = [row[f"neg_{c}"] for c in competitors if not pd.isna(row[f"neg_{c}"])]
        row["competitor_avg"] = round(sum(comps) / len(comps), 1) if comps else float("nan")
        row["gap_vs_avg"] = round(row[f"neg_{FOCAL}"] - row["competitor_avg"], 1) if comps and not pd.isna(row[f"neg_{FOCAL}"]) else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


tt = theme_table()
usable = tt.dropna(subset=["gap_vs_avg"])

with tab0:
    if not competitors:
        st.warning("Select at least one competitor in the sidebar.")
    else:
        f_pos = (focal_view["sentiment"] == "positive").mean() * 100
        f_neg = (focal_view["sentiment"] == "negative").mean() * 100
        st.subheader(f"{FOCAL} at a glance")
        c1, c2, c3 = st.columns(3)
        c1.metric("Positive share", f"{f_pos:.1f}%")
        c2.metric("Negative share", f"{f_neg:.1f}%")
        c3.metric("Average rating", f"{focal_view['rating'].mean():.2f}")

        # for each theme, compare Apple against every competitor separately
        def gaps_against(r):
            out = {}
            for c in competitors:
                cval = r.get(f"neg_{c}")
                if pd.isna(cval) or pd.isna(r[f"neg_{FOCAL}"]):
                    continue
                out[c] = round(r[f"neg_{FOCAL}"] - cval, 1)   # negative = Apple better
            return out

        records = usable.to_dict("records")
        for r in records:
            r["gaps"] = gaps_against(r)
        strengths = sorted([r for r in records if r["gaps"] and min(r["gaps"].values()) <= -1],
                           key=lambda r: min(r["gaps"].values()))[:3]
        weaknesses = sorted([r for r in records if r["gaps"] and max(r["gaps"].values()) >= 2],
                            key=lambda r: -max(r["gaps"].values()))[:3]

        left, right = st.columns(2)
        with left:
            st.subheader("Strongest points")
            if not strengths:
                st.write("No theme where Apple is clearly better than a competitor on this filter.")
            for r in strengths:
                c, g = min(r["gaps"].items(), key=lambda kv: kv[1])
                st.success(f"**{r['name']}** — {r[f'neg_{FOCAL}']}% negative vs {c} {r[f'neg_{c}']}% "
                           f"({abs(g)} pts better, {int(r[f'n_{FOCAL}'])} reviews)")
        with right:
            st.subheader("Weakest points")
            if not weaknesses:
                st.write("No theme where Apple is clearly worse than a competitor on this filter.")
            for r in weaknesses:
                c, g = max(r["gaps"].items(), key=lambda kv: kv[1])
                st.warning(f"**{r['name']}** — {r[f'neg_{FOCAL}']}% negative vs {c} {r[f'neg_{c}']}% "
                           f"({g} pts worse, {int(r[f'n_{FOCAL}'])} reviews)")

        st.subheader("What to fix first")
        plan = usable.sort_values("gap_vs_avg", ascending=False).head(4)
        plan["what to do"] = plan["theme"].map(lambda t: ACTIONS.get(t, ("", "", ""))[0])
        plan["owner"] = plan["theme"].map(lambda t: ACTIONS.get(t, ("", "", ""))[1])
        plan["track"] = plan["theme"].map(lambda t: ACTIONS.get(t, ("", "", ""))[2])
        plan_out = plan[["name", f"neg_{FOCAL}", "competitor_avg", "gap_vs_avg", "what to do", "owner", "track"]]
        plan_out.columns = ["Theme", f"{FOCAL} negative %", "Competitor avg %", "Gap (pts)",
                            "Recommended action", "Owner", "Metric to track"]
        st.dataframe(plan_out, hide_index=True, width="stretch")
        st.caption(f"Only themes with at least {MIN_MENTIONS} {FOCAL} reviews are ranked, so single "
                   "reviews cannot create a recommendation.")

        st.subheader(f"{FOCAL} vs each competitor")
        comp_rows = []
        for b in [FOCAL] + competitors:
            g = view[view["brand"] == b]
            comp_rows.append({
                "brand": b, "reviews": len(g),
                "positive_pct": round((g["sentiment"] == "positive").mean() * 100, 1),
                "negative_pct": round((g["sentiment"] == "negative").mean() * 100, 1),
                "avg_rating": round(g["rating"].mean(), 2),
            })
        st.dataframe(pd.DataFrame(comp_rows).set_index("brand"), width="stretch")

        gaps = pd.DataFrame([{
            "competitor": c,
            "positive gap (pts)": round((view[view["brand"] == c]["sentiment"] == "positive").mean() * 100 - f_pos, 1),
            "negative gap (pts)": round((view[view["brand"] == c]["sentiment"] == "negative").mean() * 100 - f_neg, 1),
            "rating gap (stars)": round(view[view["brand"] == c]["rating"].mean() - focal_view["rating"].mean(), 2),
        } for c in competitors]).set_index("competitor")
        st.dataframe(gaps, width="stretch")
        st.caption(f"Each cell is the competitor minus {FOCAL}. Negative 'negative gap' means "
                   f"{FOCAL} carries more complaints than that competitor.")

        st.subheader("Theme complaint rates (%)")
        cols = [c for c in [f"neg_{FOCAL}"] + [f"neg_{c}" for c in competitors] if c in tt.columns]
        chart = tt.set_index("name")[cols].rename(columns={f"neg_{b}": b for b in [FOCAL] + competitors})
        st.bar_chart(chart)

with tab1:
    mix = (view.assign(band=pd.Categorical(view["sentiment"], BAND_ORDER, ordered=True))
           .groupby(["brand", "band"], observed=True).size().unstack(fill_value=0))
    st.subheader("Sentiment mix per brand (%)")
    st.bar_chart(mix.div(mix.sum(axis=1), axis=0) * 100)

    st.subheader("Volume and average rating")
    table = view.groupby("brand").agg(
        reviews=("review_id", "count"),
        avg_rating=("rating", "mean"),
        avg_compound=("compound", "mean"),
        negative_share=("sentiment", lambda s: (s == "negative").mean() * 100),
    ).round(2)
    st.dataframe(table, width="stretch")

    st.subheader("Positive share by star rating")
    bands = pd.cut(view["rating"], [0, 2, 3, 5], labels=["1-2 stars", "3 stars", "4-5 stars"])
    by_band = (view.assign(star_band=bands)
               .groupby(["brand", "star_band"], observed=True)["sentiment"]
               .apply(lambda s: (s == "positive").mean() * 100)
               .rename("positive_pct").reset_index())
    st.bar_chart(by_band.pivot(index="star_band", columns="brand", values="positive_pct"))
    st.caption("VADER's positive share inside each star band. If a brand is flat across bands, "
               "its sentiment score is mostly the star mix, not the words.")

with tab2:
    th = (themes[themes["brand"].isin(brands) & themes["review_id"].isin(view["review_id"])]
          .merge(view[["review_id", "confidence"]], on="review_id", how="left"))
    share = pd.DataFrame({b: th[th["brand"] == b][THEME_COLS].mean() * 100 for b in brands}).round(1)
    st.subheader("Which themes customers mention (% of a brand's reviews)")
    st.bar_chart(share)

    st.subheader("Where the negativity sits")
    neg = pd.DataFrame({
        b: [th[(th["brand"] == b) & (th[t] == 1)]["sentiment"].eq("negative").mean() * 100
            if th[(th["brand"] == b) & (th[t] == 1)].shape[0] else float("nan")
            for t in THEME_COLS] for b in brands
    }, index=THEME_COLS).round(1)
    neg["mentions"] = [int(th[t].sum()) for t in THEME_COLS]
    st.dataframe(neg.sort_values("mentions", ascending=False), width="stretch")
    st.caption("Read it with the mention count: 60% negative across 12 reviews is noise.")

    st.subheader("Representative quotes")
    theme_pick = st.selectbox("Theme", THEME_COLS)
    picked = th[th[theme_pick] == 1]
    left, right = st.columns(2)
    for col, label, band_name in [(left, "Most negative", "negative"), (right, "Most positive", "positive")]:
        with col:
            st.markdown(f"**{label}**")
            ex = picked[picked["sentiment"] == band_name].nlargest(3, "confidence")
            if ex.empty:
                st.caption("No reviews in this band.")
            for _, row in ex.iterrows():
                st.markdown(f"> {str(row['review_text'])[:220]}")
                st.caption(f"{row['brand']} · {row['rating']}★ · {row['review_date']:%b %Y}")

with tab3:
    st.subheader("Positive share by quarter")
    tr = trend[trend["brand"].isin(brands)]
    st.line_chart(tr.pivot(index="quarter", columns="brand", values="positive_share_pct"))
    st.subheader("Reviews per quarter")
    st.bar_chart(tr.pivot(index="quarter", columns="brand", values="reviews"))
    st.caption("Thin quarters are noise: check the volume chart before reading the line.")

with tab4:
    st.subheader("Drill-through — every review behind the numbers")
    q = st.text_input("Search review text", "")
    band = st.multiselect("Sentiment", BAND_ORDER, default=BAND_ORDER)
    show = view[view["sentiment"].isin(band)]
    if q:
        show = show[show["review_text"].str.contains(q, case=False, na=False)]
    st.caption(f"{len(show):,} reviews shown")
    st.dataframe(show[["review_id", "brand", "rating", "review_date", "sentiment",
                       "confidence", "verified_purchase", "review_text"]]
                 .sort_values("confidence", ascending=False), width="stretch", height=520)


# TAB 5: MODEL EVALUATION

with tab5:
    st.header("Model Evaluation")

    if evaluation_df.empty:
        st.warning(
            "Evaluation results not found. "
            "Run score_validation.py first."
        )

    else:
        # Overall accuracy
        accuracy_row = evaluation_df[
            (evaluation_df["section"] == "overall_metrics") &
            (evaluation_df["item"] == "accuracy")
        ]

        if not accuracy_row.empty:
            accuracy = float(accuracy_row.iloc[0]["value"])

            st.metric(
                "Overall Accuracy",
                f"{accuracy * 100:.1f}%"
            )

        st.subheader("Class-wise Performance")

        metrics = evaluation_df[
            evaluation_df["section"] == "class_metrics"
        ].copy()

        if not metrics.empty:
            metrics["Sentiment"] = metrics["item"].str.split("_").str[0]
            metrics["Metric"] = metrics["item"].str.split("_").str[1]

            metrics_table = metrics.pivot(
                index="Sentiment",
                columns="Metric",
                values="value"
            )

            metrics_table = metrics_table[
                ["precision", "recall", "f1"]
            ]

            st.dataframe(
                (metrics_table * 100).round(1).rename(
                    columns={
                        "precision": "Precision (%)",
                        "recall": "Recall (%)",
                        "f1": "F1-score (%)"
                    }
                ),
                use_container_width=True
            )

        st.subheader("Confusion Matrix")

        confusion = evaluation_df[
            evaluation_df["section"] == "confusion_matrix"
        ].copy()

        if not confusion.empty:
            confusion["Actual"] = confusion["item"].str.extract(
                r"actual_(\w+)_predicted_"
            )
            confusion["Predicted"] = confusion["item"].str.extract(
                r"predicted_(\w+)"
            )

            matrix = confusion.pivot(
                index="Actual",
                columns="Predicted",
                values="value"
            ).fillna(0)

            st.dataframe(
                matrix.astype(int),
                use_container_width=True
            )

        st.subheader("VADER Disagreements")

        disagreements = evaluation_df[
            evaluation_df["section"] == "disagreement"
        ].copy()

        st.write(
            f"Total disagreements: {len(disagreements)}"
        )

        if not disagreements.empty:
            display_columns = [
                "review_id",
                "brand",
                "review_title",
                "review_text",
                "actual_label",
                "predicted_label"
            ]

            display_columns = [
                col for col in display_columns
                if col in disagreements.columns
            ]

            st.dataframe(
                disagreements[display_columns],
                use_container_width=True
            )
