# Steam Game Concept Evaluator

Estimates how likely a game concept is to be well received on Steam (at least 80% positive reviews among games with at least 50 reviews), shows the strengths and risks of the concept, summarises the premise from a description of at least 100 words, and suggests additions that did well in similar games.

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
| `model/topics.joblib` | NMF topics, used only to summarise a description |
| `random_concepts.py` | Made-up concepts for the random button |
| `update.md` | Text of the Update page (open with `?tab=update`) |
| `style.css`, `.streamlit/config.toml` | The app's design and colours |
| `steam_logo.png` | Header logo (a Valve trademark; this project is not affiliated with Valve) |
| `features.py` | The similar-games feature; needed to load the model |
| `build_model.py` | Trains the final model and saves `model/` and test results |
| `results/` | Model comparison, test results, confusion matrix |
| `assets/` | Charts and captions shown in the app |
| `make_assets.py` | Rebuilds `assets/` from the data |
