from pathlib import Path
import sys
import pandas as pd

BASE = Path(__file__).resolve().parent
VALIDATION_FILE = BASE / "validation_sheet.csv"
SCORES_FILE = BASE / "sentiment_scores.csv"
OUTPUT_FILE = BASE / "evaluation_results.csv"

LABELS = ["positive", "negative", "neutral"]


def safe_divide(a, b):
    return a / b if b else 0.0


def main():
    if not VALIDATION_FILE.exists():
        sys.exit("Missing validation_sheet.csv. Run make_validation.py first.")

    if not SCORES_FILE.exists():
        sys.exit("Missing sentiment_scores.csv. Run sentiment.py first.")

    validation = pd.read_csv(VALIDATION_FILE, encoding="utf-8-sig")
    scores = pd.read_csv(SCORES_FILE, encoding="utf-8-sig")

    required_validation = {"review_id", "your_label"}
    required_scores = {"review_id", "sentiment"}

    if not required_validation.issubset(validation.columns):
        sys.exit("validation_sheet.csv must contain review_id and your_label columns.")

    if not required_scores.issubset(scores.columns):
        sys.exit("sentiment_scores.csv must contain review_id and sentiment columns.")

    # Keep only rows where a manual label has been entered.
    validation["your_label"] = validation["your_label"].astype("string").str.strip().str.lower()
    validation = validation[validation["your_label"].isin(LABELS)].copy()

    if validation.empty:
        sys.exit("No valid manual labels found. Fill your_label with positive, negative, or neutral.")

    # Match manual labels with VADER predictions using review_id.
    merged = validation.merge(
    scores[["review_id", "sentiment"]],
    on="review_id",
    how="inner"
)

    if merged.empty:
        sys.exit("No matching review_id values found between the two CSV files.")

    merged["sentiment"] = merged["sentiment"].astype("string").str.strip().str.lower()
    merged = merged[merged["sentiment"].isin(LABELS)].copy()

    if merged.empty:
        sys.exit("No valid VADER sentiment predictions found after matching.")

    actual = merged["your_label"]
    predicted = merged["sentiment"]

    # Build one CSV containing metrics, confusion matrix, and disagreements.
    output_rows = []

    accuracy = (actual == predicted).mean()
    output_rows.append({
        "section": "overall_metrics",
        "item": "accuracy",
        "value": round(float(accuracy), 4)
    })

    for label in LABELS:
        tp = int(((actual == label) & (predicted == label)).sum())
        fp = int(((actual != label) & (predicted == label)).sum())
        fn = int(((actual == label) & (predicted != label)).sum())

        precision = safe_divide(tp, tp + fp)
        recall = safe_divide(tp, tp + fn)
        f1 = safe_divide(2 * precision * recall, precision + recall)

        output_rows.extend([
            {"section": "class_metrics", "item": f"{label}_precision", "value": round(precision, 4)},
            {"section": "class_metrics", "item": f"{label}_recall", "value": round(recall, 4)},
            {"section": "class_metrics", "item": f"{label}_f1", "value": round(f1, 4)}
        ])

    # Confusion matrix: rows are actual labels, columns are VADER predictions.
    for actual_label in LABELS:
        for predicted_label in LABELS:
            count = int(((actual == actual_label) & (predicted == predicted_label)).sum())
            output_rows.append({
                "section": "confusion_matrix",
                "item": f"actual_{actual_label}_predicted_{predicted_label}",
                "value": count
            })

    # Add VADER/manual-label disagreements to the same output file.
    disagreements = merged[merged["your_label"] != merged["sentiment"]]
    for _, row in disagreements.iterrows():
        output_rows.append({
            "section": "disagreement",
            "item": "manual_label_vs_vader",
            "value": "",
            "review_id": row["review_id"],
            "brand": row.get("brand", ""),
            "review_title": row.get("review_title", ""),
            "review_text": row.get("review_text", ""),
            "actual_label": row["your_label"],
            "predicted_label": row["sentiment"]
        })

    result = pd.DataFrame(output_rows)
    result.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    print("\nVALIDATION RESULTS")
    print("------------------")
    print(f"Matched labelled reviews: {len(merged)}")
    print(f"Accuracy: {accuracy:.3f}")

    print("\nCLASS METRICS")
    for label in LABELS:
        tp = int(((actual == label) & (predicted == label)).sum())
        fp = int(((actual != label) & (predicted == label)).sum())
        fn = int(((actual == label) & (predicted != label)).sum())
        precision = safe_divide(tp, tp + fp)
        recall = safe_divide(tp, tp + fn)
        f1 = safe_divide(2 * precision * recall, precision + recall)
        print(f"{label.capitalize():8} Precision: {precision:.3f} | Recall: {recall:.3f} | F1: {f1:.3f}")

    print("\nCONFUSION MATRIX")
    matrix = pd.crosstab(
        actual,
        predicted,
        rownames=["Actual"],
        colnames=["VADER prediction"]
    ).reindex(index=LABELS, columns=LABELS, fill_value=0)
    print(matrix)

    print(f"\nVADER disagreements: {len(disagreements)}")
    print(f"All results saved in one file: {OUTPUT_FILE.name}")


if __name__ == "__main__":
    main()
