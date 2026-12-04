"""Train the final model and save everything the app loads.

Run from the project folder:  python app/build_model.py
Needs data/cleaned_games.csv (from Notebook 1). Use the library versions in app/requirements.txt.
"""
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from features import LIST_COLUMNS, SimilarGames

APP = Path(__file__).parent
MIN_WORDS = 100
MIN_TAGS = 5
NEIGHBOURS = 25
RANDOM_STATE = 42
TEXT = "About the game"

# Readable names for the 20 NMF topics, given after reading each topic's top words (same order as NMF returns them).
# None hides a topic whose words are everyday wording and not a theme.
TOPIC_NAMES = ["Turn-based combat", None, "Online multiplayer", "Business and management", "Survival and crafting",
               "Exploration and adventure", "Action shooting", "War strategy", "Horror", "Story and visual novel",
               "Racing and vehicles", "Fantasy and magic", None, "Mystery and detective", "Virtual reality",
               "Space and sci-fi", "Levels and music", "Card games", "Dungeons and loot", "Puzzles and logic"]


def make_features(frame):
    X = pd.DataFrame(index=frame.index)
    for col in ["list_price", "Achievements", "num_languages", "num_audio_languages", "Required age"]:
        X[col] = frame[col]
    X["is_free"] = (frame["list_price"] == 0).astype(int)
    for col in ["Windows", "Mac", "Linux"]:
        X[col] = frame[col].astype(int)
    for col in LIST_COLUMNS + [TEXT]:
        X[col] = frame[col]
    return X


def labels(min_games):
    return CountVectorizer(token_pattern=r"[^|]+", lowercase=False, binary=True, min_df=min_games)


def words():
    return TfidfVectorizer(stop_words="english", max_features=5000, min_df=20, sublinear_tf=True)


def final_model():
    prep = ColumnTransformer([
        ("skewed", Pipeline([("fill", SimpleImputer(strategy="median")),
                             ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                             ("scale", StandardScaler())]),
         ["list_price", "Achievements", "num_languages", "num_audio_languages"]),
        ("plain", Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
         ["Required age"]),
        ("binary", "passthrough", ["is_free", "Windows", "Mac", "Linux"]),
        ("genres", labels(20), "genres_text"),
        ("tags", labels(100), "tags_text"),
        ("categories", labels(100), "categories_text"),
        ("similar", Pipeline([("rate", SimilarGames(NEIGHBOURS)), ("scale", StandardScaler())]), LIST_COLUMNS),
        ("words", words(), TEXT),
    ], sparse_threshold=0)
    return Pipeline([("prep", prep), ("model", LogisticRegression(C=0.3, solver="liblinear", max_iter=2000))])


def main():
    df = pd.read_csv(APP.parent / "data" / "cleaned_games.csv")
    for col in LIST_COLUMNS + [TEXT]:
        df[col] = df[col].fillna("")
    parts = {n: df[df["split"] == n] for n in ["train", "validation", "test"]}
    X = {n: make_features(p) for n, p in parts.items()}
    y = {n: p["good"] for n, p in parts.items()}

    model = final_model().fit(X["train"], y["train"])
    prep = model.named_steps["prep"]
    proba = model.predict_proba(X["test"])[:, 1]
    pred = (proba >= 0.5).astype(int)

    (APP / "model").mkdir(exist_ok=True)
    prep.named_transformers_["words"].stop_words_ = None    # not needed for predictions, only makes the file big
    joblib.dump(model, APP / "model" / "model.joblib", compress=3)

    # training averages, used to explain a score
    Z = prep.transform(X["train"])
    (APP / "model" / "average_z.json").write_text(json.dumps(
        {"names": list(prep.get_feature_names_out()), "mean": Z.mean(axis=0).tolist()}))

    # training games, used for genre comparisons and suggestions
    split_labels = lambda text: [x for x in text.split("|") if x]
    reference = pd.DataFrame({"genre_list": parts["train"]["genres_text"].apply(split_labels),
                              "tag_list": parts["train"]["tags_text"].apply(split_labels),
                              "category_list": parts["train"]["categories_text"].apply(split_labels),
                              "good": parts["train"]["good"]}).reset_index(drop=True)
    joblib.dump(reference, APP / "model" / "reference_games.joblib", compress=3)

    # topics: only a readable summary of the description, NOT an input of the model
    vectorizer = words()
    nmf = NMF(n_components=20, init="nndsvda", max_iter=400, random_state=RANDOM_STATE)
    nmf.fit(vectorizer.fit_transform(X["train"][TEXT]))
    vectorizer.stop_words_ = None
    vocabulary = vectorizer.get_feature_names_out()
    top_words = [[str(w) for w in vocabulary[row.argsort()[::-1][:8]]] for row in nmf.components_]
    joblib.dump({"vectorizer": vectorizer, "nmf": nmf, "names": TOPIC_NAMES, "top_words": top_words},
                APP / "model" / "topics.joblib", compress=3)
    for name, top in zip(TOPIC_NAMES, top_words):
        print(f"{name or '(hidden)':28s} {', '.join(top)}")

    vocab = lambda step: sorted(prep.named_transformers_[step].vocabulary_)
    info = {"feature_columns": list(X["train"].columns),
            "genres": vocab("genres"), "tags": vocab("tags"), "categories": vocab("categories"),
            "train_good_rate": float(y["train"].mean()), "min_words": MIN_WORDS, "min_tags": MIN_TAGS, "neighbours": NEIGHBOURS,
            "inputs": int(Z.shape[1]),
            "test_roc_auc": float(roc_auc_score(y["test"], proba)),
            "test_accuracy": float(accuracy_score(y["test"], pred)), "min_reviews": 50,
            "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                         "numpy": np.__version__, "pandas": pd.__version__, "joblib": joblib.__version__}}
    (APP / "model" / "model_info.json").write_text(json.dumps(info, indent=2))

    pd.DataFrame([{"Model": "Logistic Regression", "Accuracy": accuracy_score(y["test"], pred),
                   "Precision": precision_score(y["test"], pred), "Recall": recall_score(y["test"], pred),
                   "F1": f1_score(y["test"], pred), "ROC-AUC": roc_auc_score(y["test"], proba),
                   "PR-AUC": average_precision_score(y["test"], proba),
                   "Brier (lower is better)": brier_score_loss(y["test"], proba)}]
                 ).to_csv(APP / "results" / "test_metrics.csv", index=False)
    matrix = confusion_matrix(y["test"], pred)
    pd.DataFrame({"Actual": ["Not good", "Good"], "Predicted not good": matrix[:, 0],
                  "Predicted good": matrix[:, 1]}).to_csv(APP / "results" / "confusion_matrix.csv", index=False)

    for part in X:
        print(part, "ROC-AUC", round(roc_auc_score(y[part], model.predict_proba(X[part])[:, 1]), 4))
    assert abs(info["test_roc_auc"] - 0.765) < 0.002, "Result differs from the recorded test run"
    reloaded = joblib.load(APP / "model" / "model.joblib")
    assert np.allclose(reloaded.predict_proba(X["test"])[:, 1], proba), "Reloaded model gives different results"
    print("saved; reload check passed")


if __name__ == "__main__":
    main()
