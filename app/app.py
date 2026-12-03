"""Steam Game Concept Evaluator: a Streamlit app for the trained model."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

BASE = Path(__file__).parent

st.set_page_config(page_title="Steam Game Concept Evaluator", page_icon="🎮", layout="wide")

# Categories that Steam sets itself; we do not suggest these to developers
SKIP = {"Steam Cloud", "Steam Workshop", "Family Sharing", "Steam Achievements", "Steam Leaderboards",
        "Remote Play on Tablet", "Remote Play on Phone", "Remote Play on TV", "Remote Play Together",
        "Steam Trading Cards"}

NICE = {"skewed__list_price": "Price", "skewed__Achievements": "Achievements",
        "skewed__num_languages": "Supported languages", "skewed__num_audio_languages": "Audio languages",
        "plain__Required age": "Age rating", "binary__is_free": "Free game",
        "binary__Windows": "Windows", "binary__Mac": "Mac", "binary__Linux": "Linux"}


# ---------------------------------------------------------------- loading
@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE / "model" / "model.joblib")
    info = json.loads((BASE / "model" / "model_info.json").read_text())
    average_z = np.array(json.loads((BASE / "model" / "average_z.json").read_text())["mean"])
    reference = joblib.load(BASE / "model" / "reference_games.joblib")
    results = {name: pd.read_csv(BASE / "results" / f"{name}.csv")
               for name in ("model_comparison", "test_metrics", "confusion_matrix")}
    prep = model.named_steps["prep"]
    return {"model": model, "info": info, "average_z": average_z, "reference": reference,
            "results": results, "prep": prep, "clf": model.named_steps["model"],
            "names": prep.get_feature_names_out()}


A = load_artifacts()
info = A["info"]
CAPTIONS = json.loads((BASE / "assets" / "captions.json").read_text(encoding="utf-8"))
FACTS = json.loads((BASE / "assets" / "facts.json").read_text())


def figure(name):
    """Show a saved chart with its explanation (charts are made by make_assets.py)."""
    st.image(str(BASE / "assets" / f"{name}.png"), width="stretch")
    st.caption(CAPTIONS[name])


# ---------------------------------------------------------------- model logic
def pretty(name):
    if name in NICE:
        return NICE[name]
    group, label = name.split("__", 1)
    return {"genres": "Genre: ", "tags": "Tag: ", "categories": "Category: "}[group] + label


def concept_to_row(genres, tags, categories, price, achievements, languages,
                   audio_languages, windows, mac, linux, required_age=0):
    """Turn the form inputs into the one-row table the model was trained on."""
    return pd.DataFrame([{
        "list_price": price, "Achievements": achievements, "num_languages": languages,
        "num_audio_languages": audio_languages, "Required age": required_age,
        "is_free": int(price == 0), "Windows": int(windows), "Mac": int(mac), "Linux": int(linux),
        "genres_text": "|".join(genres), "tags_text": "|".join(tags),
        "categories_text": "|".join(categories),
    }])[info["feature_columns"]]


def score(row):
    return float(A["model"].predict_proba(row)[0, 1])


def explain(row, top=5):
    """Strengths and risks: each selected input's effect compared with a typical game."""
    weights, names, average_z = A["clf"].coef_[0], A["names"], A["average_z"]
    z = A["prep"].transform(row)[0]
    push = weights * (z - average_z)
    sigmoid = lambda x: 1 / (1 + np.exp(-x))
    base_logit = A["clf"].intercept_[0] + weights @ average_z
    points = (sigmoid(base_logit + push) - sigmoid(base_logit)) * 100

    chosen = np.array([n.startswith(("skewed", "plain")) or z[i] == 1 for i, n in enumerate(names)])

    # Show the entered value next to each number input, for example "Price ($14.99)"
    shown = {"skewed__list_price": ("list_price", "${:.2f}"), "skewed__Achievements": ("Achievements", "{:.0f}"),
             "skewed__num_languages": ("num_languages", "{:.0f}"),
             "skewed__num_audio_languages": ("num_audio_languages", "{:.0f}"),
             "plain__Required age": ("Required age", "{:.0f}")}
    labels = [f"{pretty(n)} ({shown[n][1].format(row[shown[n][0]].iloc[0])})" if n in shown else pretty(n)
              for n in names]
    table = pd.DataFrame({"Input": labels, "Effect (points)": points})[chosen]
    strengths = table.sort_values("Effect (points)", ascending=False).head(top)
    risks = table.sort_values("Effect (points)").head(top)
    return (sigmoid(base_logit), strengths[strengths["Effect (points)"] >= 0.5],
            risks[risks["Effect (points)"] <= -0.5])


def similar_games(genres):
    reference = A["reference"]
    if not genres:
        return reference, "all games"
    wanted = set(genres)
    any_match = reference[reference["genre_list"].apply(lambda g: bool(wanted & set(g)))]
    all_match = reference[reference["genre_list"].apply(lambda g: wanted <= set(g))]
    if len(all_match) >= 200:
        return all_match, "games with all of the selected genres"
    return any_match, "games with any of the selected genres"


def suggest(row, genres, current, top=5, min_games=50):
    """Add one tag or category at a time; keep only those the real data supports."""
    group, kind = similar_games(genres)
    group_rate = group["good"].mean()
    rows, info_rows = [], []
    for text_col, list_col, vocab in [("tags_text", "tag_list", info["tags"]),
                                      ("categories_text", "category_list", info["categories"])]:
        have = set(filter(None, row[text_col].iloc[0].split("|")))
        stats = (group[[list_col, "good"]].explode(list_col).dropna(subset=[list_col])
                 .groupby(list_col)["good"].agg(["count", "mean"]))
        for label, (count, mean) in stats.iterrows():
            if label in vocab and label not in have and label not in SKIP and count >= min_games:
                new = row.copy()
                new[text_col] = (row[text_col].iloc[0] + "|" + label) if row[text_col].iloc[0] else label
                rows.append(new)
                info_rows.append({"Add": label, "Type": "Tag" if list_col == "tag_list" else "Category",
                                  "Games like this": int(count), "Observed good rate": mean * 100})
    if not rows:
        return pd.DataFrame(), group_rate, kind, len(group)
    result = pd.DataFrame(info_rows)
    result["Score change (points)"] = (A["model"].predict_proba(pd.concat(rows))[:, 1] - current) * 100
    result["Observed vs similar games (points)"] = result["Observed good rate"] - group_rate * 100
    result = result[result["Observed vs similar games (points)"] > 0]
    result = result.sort_values("Score change (points)", ascending=False).head(top)
    return (result[["Add", "Type", "Score change (points)", "Observed good rate",
                    "Observed vs similar games (points)", "Games like this"]],
            group_rate, kind, len(group))


# ---------------------------------------------------------------- page
st.title("🎮 Steam Game Concept Evaluator")
st.caption("Estimate how likely a game concept is to be well received on Steam, "
           "and see what helps or hurts it.")

if sklearn.__version__ != info["versions"]["scikit-learn"]:
    st.warning(f"This app uses scikit-learn {sklearn.__version__}, but the model was saved with "
               f"{info['versions']['scikit-learn']}. Results may be wrong.")

tab_overview, tab_predict, tab_about, tab_data, tab_models, tab_limits = st.tabs(
    ["📌 Overview", "🔮 Evaluate a concept", "ℹ️ About", "📊 Dataset and EDA", "🏆 Model results", "⚠️ Limitations"])

# ------------------------------------------------ overview
with tab_overview:
    st.subheader("Project at a glance")
    st.write("**Question:** will a game concept be well received on Steam (at least 80% positive reviews, among "
             "games with at least 50 reviews)? A supervised **binary classification** problem.")
    best = A["results"]["test_metrics"].set_index("Model")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Games used", f"{FACTS['clean_games']:,}")
    k2.metric("Model inputs", FACTS["features"])
    k3.metric("Algorithms compared", 5)
    k4.metric("Test ROC-AUC", f"{best.loc['Logistic Regression', 'ROC-AUC']:.3f}", help="0.5 is guessing")
    k5.metric("Test accuracy", f"{best.loc['Logistic Regression', 'Accuracy']:.1%}")
    st.markdown("**Pipeline:** raw data → cleaning → train / validation / test split → EDA → feature extraction → "
                "five algorithms (default, then tuned) → evaluation → final model (**Logistic Regression**) → app")
    st.caption(f"Raw data: {FACTS['raw_rows']:,} rows and {FACTS['raw_columns']} columns. Split: "
               f"{FACTS['train']:,} train, {FACTS['validation']:,} validation, {FACTS['test']:,} test.")

    c1, c2 = st.columns(2)
    with c1:
        figure("cleaning_funnel")
    with c2:
        figure("target")

    st.markdown("#### Model comparison")
    overview = A["results"]["model_comparison"][["Model", "CV ROC-AUC", "Test ROC-AUC", "Accuracy", "Precision",
                                                  "Recall", "F1"]]
    st.dataframe(overview, hide_index=True, width="stretch", column_config={
        c: st.column_config.NumberColumn(format="%.3f") for c in overview.columns[1:]})
    figure("roc_pr")

    st.markdown("#### Key findings")
    st.markdown(
        "- Visual style and story tags (2D, Story Rich, Puzzle) go with better reception; massively multiplayer "
        "games do much worse.\n"
        "- No single number (price, achievements, languages) predicts reception well on its own.\n"
        "- Logistic Regression is about 0.02 ROC-AUC below the best model, but explainable with little overfitting.\n"
        "- Games close to the 80% line are the hardest to classify.")

# ------------------------------------------------ predict
with tab_predict:
    st.subheader("Describe your game concept")
    with st.form("concept"):
        left, right = st.columns(2)
        with left:
            genres = st.multiselect("Genres", info["genres"], default=["Indie"])
            tags = st.multiselect("Tags (style and gameplay)", info["tags"], default=["2D"],
                                  help="Choose the tags you would use to describe the game.")
            categories = st.multiselect("Features (categories)", info["categories"], default=["Single-player"])
        with right:
            c1, c2 = st.columns(2)
            price = c1.number_input("Price (USD, 0 = free)", min_value=0.0, max_value=500.0, value=14.99, step=0.5)
            achievements = c2.number_input("Number of achievements", min_value=0, max_value=1000, value=20)
            languages = c1.number_input("Supported languages", min_value=1, max_value=110, value=3)
            audio_languages = c2.number_input("Languages with full voice", min_value=0, max_value=110, value=0)
            age = c1.number_input("Age rating (0 = none)", min_value=0, max_value=21, value=0)
            st.write("Platforms")
            p1, p2, p3 = st.columns(3)
            windows = p1.checkbox("Windows", value=True)
            mac = p2.checkbox("Mac")
            linux = p3.checkbox("Linux")
        submitted = st.form_submit_button("Estimate reception", type="primary")

    if submitted:
        # The model returns a number for any input, so we check that the concept is a real one first
        problems = []
        if not genres:
            problems.append("Choose at least one **genre**.")
        if not tags:
            problems.append("Choose at least one **tag**.")
        if not (windows or mac or linux):
            problems.append("Choose at least one **platform**.")
        if audio_languages > languages:
            problems.append("**Languages with full voice** cannot be more than **supported languages**.")

        if problems:
            st.session_state.pop("result", None)
            st.error("Please complete the concept:\n\n" + "\n".join(f"- {p}" for p in problems))
        else:
            st.session_state["result"] = {"genres": genres, "tags": tags, "categories": categories, "price": price,
                                          "achievements": achievements, "languages": languages,
                                          "audio_languages": audio_languages, "windows": windows, "mac": mac,
                                          "linux": linux, "required_age": age}

    if "result" not in st.session_state:
        st.info("Fill in the concept above and press **Estimate reception**.")
    else:
        inputs = st.session_state["result"]
        row = concept_to_row(**inputs)
        current = score(row)
        typical, strengths, risks = explain(row)

        st.divider()
        st.subheader("Result")
        m1, m2, m3 = st.columns(3)
        m1.metric("Estimated chance of being well received", f"{current:.0%}")
        m2.metric("A typical game scores about", f"{typical:.0%}")
        m3.metric("Share of all games that are well received", f"{info['train_good_rate']:.0%}")
        st.progress(min(max(current, 0.0), 1.0))
        if current >= 0.65:
            st.success("This concept looks relatively strong compared with past games.")
        elif current >= 0.45:
            st.info("This concept is around average compared with past games.")
        else:
            st.warning("This concept looks risky compared with past games.")
        st.caption("Well received means at least 80% positive reviews, among games with at least 50 reviews. "
                   "This is an estimate from patterns in past games, not a guarantee.")

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### ✅ Strengths")
            if strengths.empty:
                st.write("No input stands out as a strength.")
            else:
                st.dataframe(strengths, hide_index=True, width="stretch",
                             column_config={"Effect (points)": st.column_config.NumberColumn(format="%+.1f")})
        with col_b:
            st.markdown("#### ⚠️ Risks")
            if risks.empty:
                st.write("No input stands out as a risk.")
            else:
                st.dataframe(risks, hide_index=True, width="stretch",
                             column_config={"Effect (points)": st.column_config.NumberColumn(format="%+.1f")})
        st.caption("Effects are approximate, in percentage points compared with a typical game. "
                   "Only the inputs you selected are listed.")

        st.markdown("#### 💡 What could be added?")
        suggestions, group_rate, kind, size = suggest(row, inputs["genres"], current)
        st.write(f"Compared with {size:,} {kind}: **{group_rate:.0%}** were well received.")
        if suggestions.empty:
            st.write("No suggestions that the data supports for this concept.")
        else:
            st.dataframe(suggestions, hide_index=True, width="stretch", column_config={
                "Score change (points)": st.column_config.NumberColumn(format="%+.1f"),
                "Observed good rate": st.column_config.NumberColumn(format="%.0f%%"),
                "Observed vs similar games (points)": st.column_config.NumberColumn(format="%+.0f"),
                "Games like this": st.column_config.NumberColumn(format="%d")})
        st.caption("Suggestions are patterns, not promises. Adding a tag will not by itself improve a real game. "
                   "Only additions that did better than average in similar games are shown.")

# ------------------------------------------------ about
with tab_about:
    st.subheader("Problem")
    st.write("Developers spend months or years building a game before they learn how players will react, yet key "
             "choices such as genre, tags, platforms and price are made during planning. About three quarters of "
             "Steam games never reach 50 reviews, and only 55% of those that do are well received.")
    st.subheader("Solution")
    st.write("A machine learning model trained on about 30,000 Steam games with at least 50 reviews. You describe a "
             "concept; the app returns (1) the estimated chance of good reception, (2) the strengths and risks of "
             "the concept, and (3) suggestions that did well in similar games. The model is logistic regression, "
             "chosen because every input has a weight, so each score can be explained.")
    st.subheader("Who it is for")
    st.write("Solo developers, small indie teams and startup studios. Secondary users: publishers and investors "
             "assessing pitches, and game design students.")
    st.subheader("How to use it")
    st.markdown("1. Open **Evaluate a concept** and describe your game.\n"
                "2. Press **Estimate reception**.\n"
                "3. Read the score, then the strengths, risks and suggestions.\n"
                "4. Change the concept and try again.")

# ------------------------------------------------ data
with tab_data:
    st.subheader("Dataset")
    st.write(f"**Source:** Kaggle, *130K+ Steam Games: Prices, Tags, Reviews, CCU* (sibamsamanta07). "
             f"{FACTS['raw_rows']:,} rows and {FACTS['raw_columns']} columns of Steam store data: numbers, "
             "true/false platform flags, dates and text lists (genres, tags, categories).")
    st.write("**Target:** a game is *well received* if at least 80% of its reviews are positive.")
    st.write(f"**EDA uses the training data only** ({FACTS['train']:,} games), so the test games do not influence "
             "any choice. The first two charts describe the raw data and the cleaning.")

    st.header("1. Data quality and cleaning")
    figure("missing_raw")
    figure("cleaning_funnel")
    st.write("Cleaning steps: repaired a joined column header, removed copied games, kept games with 50+ reviews, "
             "removed non-game software, cleaned language lists, rebuilt the original price from the sale price, "
             "and removed labels that only appear after success (trading cards, Early Access, Free To Play).")

    st.header("2. Target variable")
    figure("target")
    figure("positive_ratio")

    st.header("3. Numeric features and outliers")
    figure("numeric_distributions")
    figure("outliers_box")
    st.markdown("**Outliers by the IQR rule**")
    st.dataframe(pd.read_csv(BASE / "assets" / "outliers.csv"), hide_index=True, width="stretch")

    st.header("4. Features against the target")
    for name in ["price_groups", "achievement_groups", "language_groups", "platforms", "scatter"]:
        figure(name)

    st.header("5. Genres, tags and categories")
    for name in ["genres", "tags", "categories", "extreme_tags", "genre_tag_heatmap"]:
        figure(name)

    st.header("6. Release year and correlation")
    figure("release_year")
    c1, c2 = st.columns(2)
    with c1:
        figure("correlation")

    st.header("7. Leakage check")
    figure("leakage")
    st.caption("All charts show associations, not causes.")

# ------------------------------------------------ models
with tab_models:
    results = A["results"]
    st.subheader("Five algorithms, default and tuned")
    st.write("Each algorithm was first trained with default settings, then tuned (at least three settings each) "
             "with 5-fold cross-validation on the training data. Data split: 64% train, 16% validation, 20% test.")
    comparison = results["model_comparison"]
    scores = comparison.drop(columns="Best settings")
    st.dataframe(scores, hide_index=True, width="stretch", column_config={
        c: st.column_config.NumberColumn(format="%.3f") for c in scores.columns[1:]})
    st.markdown("**Test ROC-AUC** (0.5 is guessing, 1.0 is perfect)")
    st.bar_chart(comparison, x="Model", y="Test ROC-AUC", sort=False)
    st.markdown("**Best settings found**")
    st.dataframe(comparison[["Model", "Best settings"]], hide_index=True, width="stretch")
    st.write("Gradient Boosting scored highest, but **Logistic Regression** is only about 0.02 lower, shows almost "
             "no overfitting and gives a weight for every input, so it was chosen for this app. The choice was made "
             "with validation and cross-validation results.")

    st.subheader("Confusion matrices")
    figure("confusion_matrices")
    st.subheader("ROC and precision-recall curves")
    figure("roc_pr")
    st.subheader("Overfitting and underfitting")
    figure("fit")

    st.header("Chosen model: Logistic Regression")
    st.dataframe(results["test_metrics"], hide_index=True, width="stretch", column_config={
        c: st.column_config.NumberColumn(format="%.3f") for c in results["test_metrics"].columns[1:]})
    matrix = results["confusion_matrix"][["Predicted not good", "Predicted good"]].to_numpy()
    st.caption(f"{matrix[1, 1] / matrix[1].sum():.0%} of well-received games were found, and "
               f"{matrix[0, 0] / matrix[0].sum():.0%} of the others were identified.")
    c1, c2 = st.columns(2)
    with c1:
        figure("calibration")
    with c2:
        figure("weights")

    st.subheader("Error analysis")
    figure("errors")
    st.markdown("**The most confident mistakes**")
    st.dataframe(pd.read_csv(BASE / "assets" / "confident_mistakes.csv"), hide_index=True, width="stretch")
    st.caption("Many are close to the 80% line. Online games such as Anarchy Online were predicted low although "
               "players liked them.")

# ------------------------------------------------ limits
with tab_limits:
    st.subheader("Limitations")
    st.markdown(
        "- The score only applies to games that reach **50 reviews**.\n"
        "- It is an **estimate** from patterns in past Steam games, not a promise. Accuracy is moderate "
        "(about 68% on test games).\n"
        "- Results show **associations, not causes**. Adding a tag will not by itself make a game better received.\n"
        "- Tags, categories and descriptions show their values **at collection time**, so some may reflect how a "
        "game was received after launch. The model is not completely free of after-launch information.\n"
        "- The inputs say little about **game quality**, such as polish, marketing or timing.\n"
        "- The data was split at random, so it does not test predictions for **future releases**.\n"
        "- The test games were also looked at in earlier experiments, before the split was reorganised.\n"
        "- Suggestions come from a model that scores each input separately, so unusual combinations may not "
        "make sense for a real game.")
