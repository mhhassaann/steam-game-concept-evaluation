"""Draw every chart the app shows and save it to app/assets/.

Run from the project folder:  python app/make_assets.py
Needs data/games.csv and data/cleaned_games.csv (from Notebook 1).
Uses the same split and the same best model settings as Notebook 2.
"""
import csv
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibrationDisplay
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             roc_auc_score)
from sklearn.naive_bayes import BernoulliNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

APP = Path(__file__).parent
ROOT = APP.parent
OUT = APP / "assets"
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42
BLUE, GREEN, RED = "#4c72b0", "#55a868", "#c44e52"
sns.set_theme(style="whitegrid")
captions = {}


def save(name, caption):
    plt.tight_layout()
    plt.savefig(OUT / f"{name}.png", dpi=110, bbox_inches="tight")
    plt.close("all")
    captions[name] = caption
    print("saved", name)


# ------------------------------------------------------------------ raw data
header = next(csv.reader(open(ROOT / "data" / "games.csv", encoding="utf-8-sig", newline="")))
i = header.index("DiscountDLC count")
header[i:i + 1] = ["Discount", "DLC count"]
raw = pd.read_csv(ROOT / "data" / "games.csv", names=header, skiprows=1, header=None, index_col=False, low_memory=False)

missing = (raw.isnull().mean() * 100).sort_values()
missing = missing[missing >= 0.1]
plt.figure(figsize=(10, 6))
bars = plt.barh(missing.index, missing.values, color=BLUE)
plt.bar_label(bars, fmt="%.1f%%", padding=3)
plt.xlim(0, 112)
plt.title("Missing values in the raw data")
save("missing_raw", f"Some columns are mostly empty (links, notes, review text). The columns used as inputs are "
     f"complete for most games; Tags is empty for {raw['Tags'].isnull().mean():.0%} of raw entries, mostly games "
     "with few or no reviews.")

# cleaning funnel (same rules as Notebook 1)
data = raw[["AppID", "Name", "Developers", "Release date", "Header image", "Positive", "Negative", "Genres"]].copy()
data["total"] = data["Positive"] + data["Negative"]
page = data["Header image"].str.extract(r"/apps/(\d+)/")[0]
data["page"] = page.fillna(data["AppID"].astype(str))
data["original"] = data["page"] == data["AppID"].astype(str)
data = data.sort_values(["original", "total", "AppID"], ascending=[False, False, True]).drop_duplicates("page")
data = data.sort_values(["total", "AppID"], ascending=[False, True])
data = data[~(data["Developers"].notna() & data.duplicated(["Name", "Developers", "Release date"]))]
funnel = [("Raw rows", len(raw)), ("After removing copied games", len(data))]
data = data[data["total"] >= 50]
funnel.append(("At least 50 reviews", len(data)))
software = {"Utilities", "Design & Illustration", "Animation & Modeling", "Video Production", "Game Development",
            "Education", "Audio Production", "Software Training", "Web Publishing", "Photo Editing", "Accounting",
            "Movie"}
data = data[~data["Genres"].fillna("").apply(lambda g: bool(software & set(g.split(","))))]
funnel.append(("After removing software", len(data)))
plt.figure(figsize=(10, 4))
bars = plt.barh([f[0] for f in funnel][::-1], [f[1] for f in funnel][::-1], color=BLUE)
plt.bar_label(bars, fmt="{:,.0f}", padding=3)
plt.xlim(0, len(raw) * 1.15)
plt.title("Data cleaning: rows left after each step")
save("cleaning_funnel", f"From {funnel[0][1]:,} raw rows: {funnel[0][1] - funnel[1][1]:,} copied games were removed, "
     f"then games with fewer than 50 reviews and non-game software, leaving {funnel[-1][1]:,} games.")

# ------------------------------------------------------------------ cleaned data and split
df = pd.read_csv(ROOT / "data" / "cleaned_games.csv")
for col in ["genres_text", "tags_text", "categories_text", "About the game"]:
    df[col] = df[col].fillna("")
assert len(df) == funnel[-1][1], "cleaned_games.csv does not match the cleaning rules"
parts = {n: df[df["split"] == n] for n in ["train", "validation", "test"]}
train = parts["train"].copy()
average = train["good"].mean()
for col, new in [("genres_text", "genre_list"), ("tags_text", "tag_list"), ("categories_text", "category_list")]:
    train[new] = train[col].apply(lambda t: [x for x in t.split("|") if x])

# target
counts = train["good"].value_counts().sort_index()
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
bars = ax[0].bar(["Not well received", "Well received"], counts.values, color=[RED, GREEN])
ax[0].bar_label(bars, labels=[f"{v:,}" for v in counts.values])
ax[0].set_title("Target: number of games")
ax[0].margins(y=0.12)
ax[1].pie(counts, labels=["Not well received", "Well received"], autopct="%1.1f%%", colors=[RED, GREEN], startangle=90)
ax[1].set_title("Class balance")
save("target", f"{average:.1%} of training games are well received (ratio {counts[1] / counts[0]:.2f} : 1). "
     "The classes are fairly balanced, so no resampling or class weighting was used.")

near = train["ref_positive_ratio"].between(0.75, 0.85).mean()
plt.figure(figsize=(11, 4.5))
sns.histplot(train["ref_positive_ratio"] * 100, bins=range(0, 101, 5), color=BLUE)
plt.gca().bar_label(plt.gca().containers[0], fmt="{:,.0f}", rotation=90, padding=3, fontsize=8)
plt.gca().margins(y=0.18)
plt.axvline(80, color="red", linestyle="--", label="80% target")
plt.xlabel("Positive reviews (%)")
plt.ylabel("Number of games")
plt.title("Distribution of the positive review percentage")
plt.legend()
save("positive_ratio", f"Most games have a high positive share. {near:.1%} lie between 75% and 85%, close to the "
     "80% line, which makes them hard to classify.")

# numeric distributions and outliers
numeric = {"list_price": "Price (USD)", "Achievements": "Achievements", "num_languages": "Supported languages",
           "num_audio_languages": "Audio languages"}
fig, ax = plt.subplots(1, 4, figsize=(18, 4))
for a, (col, label) in zip(ax, numeric.items()):
    a.hist(np.log1p(train[col].dropna()), bins=30, color=BLUE, edgecolor="white")
    ticks = {"list_price": [0, 1, 5, 10, 20, 60, 200], "Achievements": [0, 1, 10, 50, 200, 1000, 10000],
             "num_languages": [0, 1, 3, 10, 30, 100], "num_audio_languages": [0, 1, 3, 10, 30, 100]}[col]
    names = [("Free" if t == 0 else f"${t}") if col == "list_price" else f"{t:,}" for t in ticks]
    a.set_xticks(np.log1p(ticks), names, rotation=45)
    a.set_title(label)
    a.set_xlabel(f"{label} (stretched scale)")
    a.set_ylabel("Number of games")
save("numeric_distributions", "All four are strongly right-skewed (many small values, a few very large ones), "
     "so they are log-transformed before modelling.")

rows = []
for col, label in {**numeric, "Required age": "Age rating"}.items():
    s = train[col].dropna()
    q1, q3 = s.quantile([0.25, 0.75])
    upper = q3 + 1.5 * (q3 - q1)
    flag = train[col] > upper
    rows.append({"Column": label, "Upper limit": upper, "Outliers": int(flag.sum()),
                 "Share of games (%)": flag.mean() * 100, "Largest value": s.max(),
                 "Good rate, outliers (%)": train.loc[flag, "good"].mean() * 100,
                 "Good rate, others (%)": train.loc[~flag, "good"].mean() * 100})
pd.DataFrame(rows).round(1).to_csv(OUT / "outliers.csv", index=False)
fig, ax = plt.subplots(1, 5, figsize=(18, 4.5))
for a, (col, label) in zip(ax, {**numeric, "Required age": "Age rating"}.items()):
    sns.boxplot(y=train[col], ax=a, color=BLUE)
    a.set_yscale("symlog")
    money = "$" if col == "list_price" else ""
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _, money=money: f"{money}{v:,.0f}"))
    a.set_ylim(bottom=-0.3)     # none of these can be negative
    a.set_title(label)
    a.set_ylabel("")
save("outliers_box", "Box plots with the IQR rule. The flagged values are real games (for example very expensive "
     "titles or thousands of achievements), so they are kept; the log transform reduces their influence.")


def group_chart(name, groups, title, caption):
    table = train.groupby(groups, observed=False)["good"].agg(["count", "mean"])
    labels = table.index.astype(str)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
    bars = ax[0].bar(labels, table["count"], color=BLUE)
    ax[0].bar_label(bars, labels=[f"{v:,}" for v in table["count"]], padding=2)
    ax[0].set_title(f"{title}: number of games")
    ax[0].margins(y=0.12)
    colors = [GREEN if v >= average else RED for v in table["mean"]]
    bars = ax[1].bar(labels, table["mean"] * 100, color=colors)
    ax[1].bar_label(bars, fmt="%.0f%%", label_type="center", color="white", fontweight="bold")
    ax[1].axhline(average * 100, color="black", linestyle="--", label=f"Average {average:.0%}")
    ax[1].set_ylim(0, 100)
    ax[1].set_title(f"{title}: share well received")
    ax[1].legend()
    save(name, caption(table["mean"] * 100))


price = pd.cut(train["list_price"], bins=[-0.01, 0, 5, 10, 20, 30, 60, np.inf],
               labels=["Free", "Up to $5", "$5-10", "$10-20", "$20-30", "$30-60", "Over $60"])
group_chart("price_groups", price, "Price group",
            lambda m: f"Free games ({m['Free']:.0f}%) do worse than $10-20 games ({m['$10-20']:.0f}%). "
                      "The over-$60 group is very small, so its rate is not reliable.")
ach = pd.cut(train["Achievements"], bins=[-1, 0, 10, 25, 50, 100, np.inf],
             labels=["0", "1-10", "11-25", "26-50", "51-100", "Over 100"])
group_chart("achievement_groups", ach, "Achievements",
            lambda m: f"Games without achievements do worst ({m['0']:.0f}%); above zero the rate does not rise steadily.")
lang = pd.cut(train["num_languages"], bins=[-1, 0, 1, 3, 9, 19, np.inf],
              labels=["0", "1", "2-3", "4-9", "10-19", "20+"])
group_chart("language_groups", lang, "Supported languages",
            lambda m: f"Games with 20 or more languages do better ({m['20+']:.0f}%) than single-language games "
                      f"({m['1']:.0f}%). The 0-language group has very few games, so ignore its rate.")

# platforms
combo = train[["Windows", "Mac", "Linux"]].apply(
    lambda r: " + ".join(n for n in ["Windows", "Mac", "Linux"] if r[n]) or "None", axis=1).value_counts()
rates = {p: (train.loc[train[p].astype(bool), "good"].mean() * 100, train.loc[~train[p].astype(bool), "good"].mean() * 100)
         for p in ["Mac", "Linux"]}
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
ax[0].pie(combo, labels=combo.index, autopct="%1.1f%%", startangle=90)
ax[0].set_title("Platform combinations")
x = np.arange(2)
for offset, k, label, color in [(-0.2, 0, "Supported", GREEN), (0.2, 1, "Not supported", RED)]:
    bars = ax[1].bar(x + offset, [rates[p][k] for p in rates], 0.4, label=label, color=color)
    ax[1].bar_label(bars, fmt="%.0f%%")
ax[1].set_xticks(x, list(rates))
ax[1].set_ylim(0, 80)
ax[1].set_title("Share well received by platform support")
ax[1].legend()
save("platforms", f"Games that also support Mac ({rates['Mac'][0]:.0f}% vs {rates['Mac'][1]:.0f}%) or Linux "
     f"({rates['Linux'][0]:.0f}% vs {rates['Linux'][1]:.0f}%) are well received more often. Nearly all games run on Windows.")


def label_stats(column, frame=train):
    rows = frame[[column, "good"]].explode(column).dropna(subset=[column])
    return rows.groupby(column)["good"].agg(Games="count", Rate="mean")


def label_chart(name, stats, title, caption):
    stats = stats.iloc[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(15, max(4.5, len(stats) * 0.36)), sharey=True)
    bars = ax[0].barh(stats.index, stats["Games"], color=BLUE)
    ax[0].bar_label(bars, labels=[f"{v:,}" for v in stats["Games"]], padding=2)
    ax[0].set_title(f"{title}: number of games")
    ax[0].margins(x=0.15)
    colors = [GREEN if v >= average else RED for v in stats["Rate"]]
    bars = ax[1].barh(stats.index, stats["Rate"] * 100, color=colors)
    ax[1].bar_label(bars, fmt="%.0f%%", label_type="center", color="white", fontweight="bold")
    ax[1].axvline(average * 100, color="black", linestyle="--", label=f"Average {average:.0%}")
    ax[1].set_xlim(0, 100)
    ax[1].set_title("Share well received")
    ax[1].legend(loc="lower right")
    save(name, caption)


genre = label_stats("genre_list")
tag = label_stats("tag_list")
label_chart("genres", genre[genre["Games"] >= 100].sort_values("Games", ascending=False), "Genres",
            f"Indie, Adventure and Action are the most common genres. Massively Multiplayer games are well received "
            f"far less often ({genre.loc['Massively Multiplayer', 'Rate']:.0%}).")
label_chart("tags", tag.nlargest(15, "Games"), "Top 15 tags",
            f"2D ({tag.loc['2D', 'Rate']:.0%}), Story Rich ({tag.loc['Story Rich', 'Rate']:.0%}) and Puzzle "
            f"({tag.loc['Puzzle', 'Rate']:.0%}) are well above the average.")
category = label_stats("category_list")
label_chart("categories", category.nlargest(15, "Games"), "Top 15 categories",
            f"Online features such as Online PvP ({category.loc['Online PvP', 'Rate']:.0%}) are below average.")
frequent = tag[tag["Games"] >= 200].sort_values("Rate", ascending=False)
label_chart("extreme_tags", pd.concat([frequent.head(10), frequent.tail(10)]), "Highest and lowest tags (200+ games)",
            f"Highest: {frequent.index[0]} ({frequent['Rate'].iloc[0]:.0%}). Lowest: {frequent.index[-1]} "
            f"({frequent['Rate'].iloc[-1]:.0%}). Some tags may describe how players felt about a game.")

top_genres = genre.nlargest(8, "Games").index.tolist()
top_tags = [t for t in tag.sort_values("Games", ascending=False).index if t not in top_genres][:12]
lift = {}
for g in top_genres:
    inside = train[train["genre_list"].apply(lambda items: g in items)]
    stats = label_stats("tag_list", inside).reindex(top_tags)
    lift[g] = (stats["Rate"] - inside["good"].mean()).where(stats["Games"] >= 50) * 100
plt.figure(figsize=(13, 5.5))
sns.heatmap(pd.DataFrame(lift).T, annot=True, fmt="+.0f", cmap="RdYlGn", center=0,
            cbar_kws={"label": "Percentage points"})
plt.title("Tags within each genre: points above or below that genre's average")
plt.xlabel("")
plt.ylabel("")
save("genre_tag_heatmap", "The same tag can matter differently by genre; for example, Multiplayer is much further "
     "below average in RPGs than in Strategy games. Blank cells have fewer than 50 games.")

# release year
train["year"] = pd.to_datetime(train["Release date"], format="mixed", errors="coerce").dt.year
yearly = train.groupby("year")["good"].agg(["count", "mean"])
yearly = yearly[yearly["count"] >= 50]
years = yearly.index.astype(int).astype(str)
fig, ax = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
bars = ax[0].bar(years, yearly["count"], color=BLUE)
ax[0].bar_label(bars, labels=[f"{v:,}" for v in yearly["count"]], padding=2, fontsize=8)
ax[0].margins(y=0.15)
ax[0].set_title("Games per release year")
ax[1].plot(years, yearly["mean"] * 100, marker="o", color=GREEN)
for xx, v in zip(years, yearly["mean"] * 100):
    ax[1].annotate(f"{v:.0f}%", (xx, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
ax[1].axhline(average * 100, color="black", linestyle="--")
ax[1].margins(y=0.15)
ax[1].set_title("Share well received by release year")
save("release_year", "Reception changes strongly with release year (lowest around 2014-2015, rising since). "
     "Release year is not used as an input, and the random split does not test future releases.")

names = {"list_price": "Price", "Achievements": "Achievements", "num_languages": "Languages",
         "num_audio_languages": "Audio languages", "Required age": "Age rating", "good": "Well received"}
corr = train[list(names)].rename(columns=names).corr(method="spearman")
plt.figure(figsize=(7.5, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True)
plt.title("Spearman correlation")
save("correlation", f"No numeric input is strongly related to the target (all between "
     f"{corr['Well received'].drop('Well received').min():.2f} and "
     f"{corr['Well received'].drop('Well received').max():.2f}).")

sample = train.sample(5000, random_state=RANDOM_STATE)
charts = [
    ("list_price", "Price", [-0.01, 0, 5, 10, 20, 30, 60, np.inf],
     ["Free", "Up to $5", "$5-10", "$10-20", "$20-30", "$30-60", "Over $60"]),
    ("Achievements", "Achievements", [-1, 0, 10, 25, 50, 100, np.inf],
     ["None", "1-10", "11-25", "26-50", "51-100", "Over 100"]),
    ("num_languages", "Supported languages", [-1, 1, 3, 9, 19, np.inf],
     ["0-1", "2-3", "4-9", "10-19", "20 or more"]),
]

fig, ax = plt.subplots(3, 1, figsize=(14, 15))
for a, (col, title, bins, labels) in zip(ax, charts):
    sns.stripplot(x=pd.cut(sample[col], bins=bins, labels=labels), y=sample["ref_positive_ratio"] * 100,
                  jitter=0.35, size=2.5, alpha=0.35, color="#4c72b0", ax=a)
    # share of good games in each group, from all training games
    stats = train.groupby(pd.cut(train[col], bins=bins, labels=labels), observed=False)["good"].agg(["count", "mean"])
    for i, (count, mean) in enumerate(zip(stats["count"], stats["mean"])):
        a.text(i, 104, f"{mean:.0%} good\n{count:,} games", ha="center", va="bottom", fontsize=9)
    a.axhline(80, color="red", linestyle="--", label="80% target")
    a.set_ylim(0, 122)
    a.set_yticks(range(0, 101, 20))
    a.set_title(f"{title} and positive reviews")
    a.set_xlabel(title)
    a.set_ylabel("Positive reviews (%)")
    a.legend(loc="lower right")
save("scatter", "Each dot is a game (sample of 5,000). Every group has games both above and below the 80% "
     "line, so price, achievements or languages alone say little about reception. The text above each group "
     "shows the share of well-received games.")

extra = raw[["AppID", "Categories", "Tags"]].merge(train[["AppID", "ref_total_reviews"]], on="AppID")
group = pd.qcut(extra["ref_total_reviews"], 4, labels=["Fewest reviews", "Low", "High", "Most reviews"])
cats = extra["Categories"].fillna("").str.split(",")
shares = pd.DataFrame({n: cats.apply(lambda items: n in items).groupby(group, observed=True).mean() * 100
                       for n in ["Steam Trading Cards", "Steam Cloud", "Steam Achievements", "Steam Workshop"]})
tag_count = extra["Tags"].fillna("").apply(lambda t: len(t.split(",")) if t else 0).groupby(group, observed=True).mean()
fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
shares.plot(ax=ax[0], marker="o")
ax[0].set_title("Share of games with each category (%)")
ax[0].set_xlabel("")
bars = ax[1].bar(tag_count.index.astype(str), tag_count.values, color=BLUE)
ax[1].bar_label(bars, fmt="%.1f")
ax[1].set_title("Average number of tags")
save("leakage", f"Leakage check: trading cards rise from {shares['Steam Trading Cards'].iloc[0]:.0f}% to "
     f"{shares['Steam Trading Cards'].iloc[-1]:.0f}% and tag counts from {tag_count.iloc[0]:.1f} to "
     f"{tag_count.iloc[-1]:.1f} as games get more reviews. Trading cards and tag count are therefore not inputs.")


# ------------------------------------------------------------------ models (same settings as Notebook 2)
def make_features(frame):
    X = pd.DataFrame(index=frame.index)
    for col in ["list_price", "Achievements", "num_languages", "num_audio_languages", "Required age"]:
        X[col] = frame[col]
    X["is_free"] = (frame["list_price"] == 0).astype(int)
    for col in ["Windows", "Mac", "Linux"]:
        X[col] = frame[col].astype(int)
    for col in ["genres_text", "tags_text", "categories_text"]:
        X[col] = frame[col]
    return X


X = {n: make_features(p) for n, p in parts.items()}
y = {n: p["good"] for n, p in parts.items()}
vec = lambda n: CountVectorizer(token_pattern=r"[^|]+", lowercase=False, binary=True, min_df=n)


def preprocess():
    return ColumnTransformer([
        ("skewed", Pipeline([("fill", SimpleImputer(strategy="median")),
                             ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                             ("scale", StandardScaler())]),
         ["list_price", "Achievements", "num_languages", "num_audio_languages"]),
        ("plain", Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
         ["Required age"]),
        ("binary", "passthrough", ["is_free", "Windows", "Mac", "Linux"]),
        ("genres", vec(20), "genres_text"), ("tags", vec(100), "tags_text"),
        ("categories", vec(100), "categories_text")], sparse_threshold=0)


settings = {
    "Logistic Regression": LogisticRegression(max_iter=2000, C=0.03, penalty="l2", solver="liblinear"),
    "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE, criterion="entropy", max_depth=12,
                                            min_samples_split=100),
    "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE, n_estimators=100, min_samples_split=10,
                                            min_samples_leaf=5, max_depth=None),
    "Gradient Boosting": HistGradientBoostingClassifier(random_state=RANDOM_STATE, max_leaf_nodes=63, max_iter=200,
                                                        learning_rate=0.03, l2_regularization=0),
    "Naive Bayes": BernoulliNB(alpha=0.1, binarize=0.0, fit_prior=True),
}
reported = pd.read_csv(APP / "results" / "model_comparison.csv").set_index("Model")
models, proba = {}, {}
for name, model in settings.items():
    models[name] = Pipeline([("prep", preprocess()), ("model", model)]).fit(X["train"], y["train"])
    proba[name] = models[name].predict_proba(X["test"])[:, 1]
    mine, theirs = roc_auc_score(y["test"], proba[name]), reported.loc[name, "Test ROC-AUC"]
    print(f"{name}: test ROC-AUC {mine:.4f} (notebook {theirs:.4f})")
    assert abs(mine - theirs) < 0.003, f"{name} does not match the notebook results"

fig, axes = plt.subplots(2, 3, figsize=(14, 9))
for ax, (name, p) in zip(axes.ravel(), proba.items()):
    ConfusionMatrixDisplay.from_predictions(y["test"], (p >= 0.5).astype(int), display_labels=["Not good", "Good"],
                                            cmap="Blues", colorbar=False, values_format=",", ax=ax)
    ax.set_title(name)
    ax.grid(False)
axes.ravel()[-1].axis("off")
save("confusion_matrices", "Test set (6,030 games). Top-left and bottom-right are correct predictions. For the "
     "first-round Logistic Regression, false positives (predicted good, actually not) are the more common mistake.")

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
for name, p in proba.items():
    RocCurveDisplay.from_predictions(y["test"], p, name=name, ax=axes[0])
    PrecisionRecallDisplay.from_predictions(y["test"], p, name=name, ax=axes[1])
axes[0].plot([0, 1], [0, 1], "k--", label="Guessing")
axes[0].set_title("ROC curves (test set)")
axes[0].legend(loc="lower right")
axes[1].axhline(y["test"].mean(), color="black", linestyle="--", label="Guessing")
axes[1].set_title("Precision-recall curves (test set)")
axes[1].legend(loc="lower left")
save("roc_pr", "First round (382 inputs). All models beat guessing. Gradient Boosting and Random Forest are highest, Logistic Regression is "
     "close behind, and the Decision Tree is weakest.")

fit = pd.DataFrame({name: {part.title(): roc_auc_score(y[part], m.predict_proba(X[part])[:, 1])
                           for part in ["train", "validation", "test"]} for name, m in models.items()}).T
ax = fit.plot.bar(figsize=(12, 4.5), rot=0, color=[BLUE, "#dd8452", GREEN])
ax.set_ylim(0.5, 1)
ax.set_title("Overfitting check: ROC-AUC on train, validation and test")
gaps = fit["Train"] - fit["Test"]
save("fit", f"First round (382 inputs). Random Forest has the largest train-test gap ({gaps['Random Forest']:.2f}), a sign of overfitting. "
     f"Logistic Regression has a very small gap ({gaps['Logistic Regression']:.2f}).")

# the remaining charts are about the final model (built by build_model.py)
sys.path.insert(0, str(APP))
final = joblib.load(APP / "model" / "model.joblib")
final_X = X["test"].assign(**{"About the game": parts["test"]["About the game"]})
final_proba = final.predict_proba(final_X)[:, 1]

plt.figure(figsize=(6.5, 5.5))
CalibrationDisplay.from_predictions(y["test"], final_proba, n_bins=10, strategy="quantile",
                                    name="Final model", ax=plt.gca())
plt.title("Calibration of the final model")
save("calibration", "Points close to the diagonal mean the shown percentages are trustworthy: when the model says "
     "about 70%, about 70% of such games should be well received.")

# error analysis for the final model
errors = parts["test"][["Name", "genres_text", "ref_positive_ratio", "ref_total_reviews", "good"]].copy()
errors["probability"] = final_proba
errors["wrong"] = ((errors["probability"] >= 0.5).astype(int) != errors["good"]).astype(int)
close = (errors["ref_positive_ratio"] - 0.80).abs() <= 0.05
by_genre = (errors.assign(genre=errors["genres_text"].str.split("|")).explode("genre")
            .groupby("genre")["wrong"].agg(["size", "mean"]))
by_genre = by_genre[(by_genre["size"] >= 100) & (by_genre.index != "")].sort_values("mean")
fig, ax = plt.subplots(1, 2, figsize=(15, 4.8))
bars = ax[0].barh(by_genre.index, by_genre["mean"] * 100, color=BLUE)
ax[0].bar_label(bars, fmt="%.0f%%", padding=2)
ax[0].set_xlim(0, 45)
ax[0].set_title("Error rate by genre (test)")
values = [errors.loc[close, "wrong"].mean() * 100, errors.loc[~close, "wrong"].mean() * 100]
bars = ax[1].bar(["Within 5 points of 80%", "Farther from 80%"], values, color=[RED, GREEN])
ax[1].bar_label(bars, fmt="%.1f%%")
ax[1].set_ylim(0, 55)
ax[1].set_title("Error rate near the 80% line")
save("errors", f"Overall error rate {errors['wrong'].mean():.1%}. Games close to the 80% line are wrong much more "
     f"often ({values[0]:.1f}% vs {values[1]:.1f}%).")

mistakes = errors[errors["wrong"] == 1]
confident = pd.concat([mistakes[mistakes["good"] == 0].nlargest(5, "probability").assign(Mistake="False positive"),
                       mistakes[mistakes["good"] == 1].nsmallest(5, "probability").assign(Mistake="False negative")])
confident = pd.DataFrame({"Mistake": confident["Mistake"], "Game": confident["Name"],
                          "Predicted chance (%)": (confident["probability"] * 100).round(),
                          "Real positive reviews (%)": (confident["ref_positive_ratio"] * 100).round(1),
                          "Reviews": confident["ref_total_reviews"].astype(int)})
confident.to_csv(OUT / "confident_mistakes.csv", index=False)

# weights of the chosen model
prep = final.named_steps["prep"]
weights = pd.Series(final.named_steps["model"].coef_[0], index=prep.get_feature_names_out())
weights = weights[[n for n in weights.index if n.startswith(("genres", "tags", "categories"))]]
weights.index = [{"genres": "Genre: ", "tags": "Tag: ", "categories": "Category: "}[n.split("__")[0]]
                 + n.split("__", 1)[1] for n in weights.index]
top = pd.concat([weights.nsmallest(10), weights.nlargest(10).sort_values()])
plt.figure(figsize=(10, 7.5))
plt.barh(top.index, top.values, color=[GREEN if v > 0 else RED for v in top.values])
plt.axvline(0, color="black", linewidth=0.8)
plt.title("Largest label weights in the final model")
plt.xlabel("Weight (log-odds)")
save("weights", "Green labels push the predicted chance up and red labels push it down. These are associations, "
     "not causes, and some categories are set by Steam rather than chosen by developers.")

(OUT / "captions.json").write_text(json.dumps(captions, indent=2), encoding="utf-8")
(OUT / "facts.json").write_text(json.dumps({
    "raw_rows": len(raw), "raw_columns": raw.shape[1], "clean_games": len(df),
    "train": len(parts["train"]), "validation": len(parts["validation"]), "test": len(parts["test"]),
    "features": len(prep.get_feature_names_out()), "good_share": float(df["good"].mean())}, indent=2))
print("done:", len(captions), "charts")
