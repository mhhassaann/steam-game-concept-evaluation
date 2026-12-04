"""Custom feature used by the final model.

It lives in its own file because a saved model can only be loaded
if the app can import the same class the model was built with.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors

LIST_COLUMNS = ["genres_text", "tags_text", "categories_text"]


def keep_labels(labels):
    # each game is already a list of labels, so there is nothing to split
    return labels


class SimilarGames(BaseEstimator, TransformerMixin):
    """Share of well-received games among the k most similar training games."""

    def __init__(self, k=25):
        self.k = k

    def _labels(self, X):
        return [[f"{column}:{label}" for i, column in enumerate(LIST_COLUMNS)
                 for label in row[i].split("|") if label]
                for row in X[LIST_COLUMNS].to_numpy()]

    def fit(self, X, y):
        self.vectorizer_ = CountVectorizer(analyzer=keep_labels, binary=True)
        matrix = self.vectorizer_.fit_transform(self._labels(X))
        self.neighbours_ = NearestNeighbors(n_neighbors=self.k, metric="cosine").fit(matrix)
        self.y_ = np.asarray(y)
        return self

    def transform(self, X):
        matrix = self.vectorizer_.transform(self._labels(X))
        index = self.neighbours_.kneighbors(matrix, return_distance=False)
        return self.y_[index].mean(axis=1).reshape(-1, 1)

    def fit_transform(self, X, y):
        # training games only look at games outside their own group, so none sees its own result
        y = np.asarray(y)
        out = np.zeros((len(X), 1))
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for others, mine in folds.split(X, y):
            out[mine] = SimilarGames(self.k).fit(X.iloc[others], y[others]).transform(X.iloc[mine])
        self.fit(X, y)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(["good_rate"])
