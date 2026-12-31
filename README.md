# AI-Brand-Health-Tracker

## About the Project
Brand Health Tracker is a Python project that analyses customer reviews of mobile phones.

In this project, I have analysed reviews of three brands:
- Apple
- Samsung
- Xiaomi

The main aim is to understand what customers think about these brands, find common problems in their reviews and suggest areas where Apple can improve.

## What Does This Project Do?

1. Reads customer reviews from CSV files.
2. Checks whether a review is positive, negative or neutral.
3. Finds common topics like battery, camera, screen, price and delivery.
4. Compares Apple with Samsung and Xiaomi.
5. Checks how customer reviews change over time.
6. Shows the results in an interactive dashboard.
7. Suggests four important areas where Apple can improve.

## Dataset Information

The project uses Amazon mobile phone reviews.

| Information | Count |

| Phone models | 720 |
| Total raw reviews | 67,986 |
| Reviews after filtering | 21,308 |
| Final reviews | 11,700 |
| Apple reviews | 3,900 |
| Samsung reviews | 3,900 |
| Xiaomi reviews | 3,900 |

**Review period:** August 2018 to December 2019.

I selected an equal number of reviews for all three brands so that their comparison is fairer.

## Tools and Technologies Used

- Python
- Pandas
- VADER Sentiment Analysis
- Streamlit
- Excel

## Project Files

| File | Purpose |
|---|---|
| `build_dataset.py` | Prepares the review dataset |
| `sentiment.py` | Finds sentiment of each review |
| `make_validation.py` | Creates a file for manual checking |
| `score_validation.py` | Compares manual labels with VADER |
| `themes.py` | Finds common topics in reviews |
| `trend.py` | Checks sentiment changes over time |
| `robustness.py` | Checks the effect of suspicious reviews |
| `app.py` | Runs the main dashboard |

## Dashboard Features

### 1. Apple vs Competitors
Compares Apple's positive and negative reviews with Samsung and Xiaomi.

### 2. Brand Comparison
Shows sentiment percentages, average ratings and review counts.

### 3. Review Themes
Shows customer opinions about:
- Battery
- Camera
- Screen
- Performance
- Price
- Delivery
- Seller and support
- Build quality
- Connectivity
- Software

### 4. Trend Analysis
Shows how positive reviews and review counts change every quarter.

### 5. Review Explorer
Allows users to search and read individual customer reviews.

### 6. Model Evaluation

Evaluates VADER using 198 manually labelled customer reviews.
It shows:
- Accuracy
- Precision, recall and F1-score
- Confusion matrix
- Reviews where VADER predictions differ from manual labels

The evaluation results are saved in `evaluation_results.csv`.

## How Does It Suggest Improvements?

The project checks which topics have more negative reviews for Apple compared to Samsung and Xiaomi.

It calculates the negative review percentage for each topic and compares the results.

Then it selects the four topics where Apple needs the most improvement.

For example:
- Camera complaints → Improve camera checking before selling refurbished phones.
- Seller complaints → Improve customer support and return services.
- Battery complaints → Show battery condition clearly in product listings.

## Some Findings

From the analysed reviews:

| Brand | Positive Reviews | Negative Reviews |
| Apple | 65.3% | 25.0% |
| Samsung | 68.2% | 21.5% |
| Xiaomi | 70.4% | 15.1% |

Other findings:
- Seller and support is an important complaint area for Apple.
- Apple has more camera-related negative reviews than Samsung in the analysed data.
- 829 reviews were flagged during the robustness check.

## How to Run the Project

### Step 1: Install required libraries

```
pip install pandas streamlit vaderSentiment
```

### Step 2: Run Python files in this order

```
python build_dataset.py
python sentiment.py
python make_validation.py
python score_validation.py
python themes.py
python trend.py
python robustness.py
```

**Note:** Before running `score_validation.py`, fill the `your_label` column in `validation_sheet.csv` manually and save it.

### Step 3: Start the dashboard

```bash
python -m streamlit run app.py
```

The dashboard will open in your browser.

## Conclusion

This project helped me learn how Python can be used to analyse customer reviews and understand customer opinions.

It also shows how data can help compare different brands, find common problems and suggest possible improvements.
