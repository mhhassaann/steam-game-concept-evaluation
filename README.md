# Steam Game Concept Evaluator

Estimates how likely a **pre-launch game concept** is to be well received on Steam, shows what helps or hurts it, and suggests additions that did well in similar games.

**Live app:** https://steam-game-concept-evaluation.streamlit.app/

*Well received* means at least 80% positive reviews, among games with at least 50 reviews. This is supervised binary classification on tabular data.

## Project structure

```
app/          Streamlit app with the saved model, results and charts (self-contained for hosting)
notebooks/    01: data understanding, cleaning and EDA
              02: feature extraction, five models, tuning and evaluation
docs/         Deployment guide
data/         Dataset download instructions (the CSV files are not in the repository)
```

## Dataset

[130K+ Steam Games: Prices, Tags, Reviews, CCU](https://www.kaggle.com/datasets/sibamsamanta07/130k-steam-games-prices-tags-reviews-ccu) on Kaggle: 130,100 rows and 40 columns. See [data/README.md](data/README.md).

## Pipeline

1. **Cleaning:** repair a joined column header, remove copied games, keep games with 50+ reviews, remove non-game software, rebuild original prices (30,149 games remain).
2. **Split:** 19,295 train, 4,824 validation, 6,030 test, stratified.
3. **EDA** on the training part.
4. **Feature extraction:** 382 numeric inputs (tags, categories, genres, price, achievements, languages, platforms).
5. **Models:** five algorithms with default and tuned settings (5-fold cross-validation).
6. **Evaluation** and model choice, then the app.

## Results (test set)

| Model | ROC-AUC | Accuracy | F1 |
|---|---|---|---|
| Gradient Boosting | 0.764 | 0.703 | 0.739 |
| Random Forest | 0.759 | 0.690 | 0.737 |
| **Logistic Regression (chosen)** | **0.745** | **0.681** | **0.717** |
| Naive Bayes | 0.712 | 0.660 | 0.684 |
| Decision Tree | 0.684 | 0.645 | 0.666 |

Logistic Regression was chosen because every input has a readable weight and it overfits very little. Always predicting "well received" would be right 55% of the time.

## Run the app locally

```
cd app
pip install -r requirements.txt
streamlit run app.py
```

## Run the notebooks

Open them in Google Colab or Jupyter. Notebook 1 needs `games.csv` and saves `cleaned_games.csv`, which Notebook 2 uses. Each notebook has the file path near the top.

## Limitations

- Scores apply only to games that reach 50 reviews, and accuracy is moderate.
- Tags, categories and prices show their values when the data was collected, so some information from after launch may remain.
- Results are associations, not causes. Suggestions do not guarantee better reviews.
- The split is random, so it does not test predictions for future releases.
- The test games were also looked at in earlier experiments, before the split was reorganised.

## Status

Planned next: feature selection and feature engineering stages.

## Deployment

See [docs/deployment.md](docs/deployment.md).
