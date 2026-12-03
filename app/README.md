---
title: Steam Game Concept Evaluator
emoji: 🎮
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8501
pinned: false
---

# Steam Game Concept Evaluator

Estimates how likely a game concept is to be well received on Steam (at least 80% positive reviews among games with at least 50 reviews), shows the strengths and risks of the concept, and suggests additions that did well in similar games.

Built with scikit-learn (logistic regression) and Streamlit. Trained on the Kaggle dataset *130K+ Steam Games: Prices, Tags, Reviews, CCU*.

Results are estimates from patterns in past games, not guarantees.

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

## Files

| File | Purpose |
|---|---|
| `app.py` | The Streamlit app |
| `model/model.joblib` | Trained model with its preprocessing |
| `model/model_info.json` | Input columns, label lists, library versions |
| `model/average_z.json` | Training averages used for the explanations |
| `model/reference_games.joblib` | Training games used for genre comparisons and suggestions |
| `results/` | Model comparison, test results, confusion matrix |
| `assets/` | Charts and captions shown in the app |
| `make_assets.py` | Rebuilds `assets/` from the data |
