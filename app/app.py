"""Steam Game Concept Evaluator: a Streamlit app for the trained model."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

from random_concepts import random_concept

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
    topics = joblib.load(BASE / "model" / "topics.joblib")
    results = {name: pd.read_csv(BASE / "results" / f"{name}.csv")
               for name in ("model_comparison", "test_metrics", "confusion_matrix", "feature_selection",
                            "feature_engineering", "first_vs_final", "boosting_check")}
    prep = model.named_steps["prep"]
    return {"model": model, "info": info, "average_z": average_z, "reference": reference,
            "topics": topics,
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
EXAMPLE = (
    "Lantern Hollow is a cozy pixel art adventure about a young lamp keeper who returns to the village where they "
    "grew up and finds that its lights have gone out one by one. Explore forests, caves and quiet streets, meet "
    "the neighbours who stayed, and learn why each of them stopped lighting their lamps. Solve gentle puzzles to "
    "restore old machines, gather ingredients to craft new lanterns, and choose which stories to follow first. "
    "Your decisions change how the villagers remember the past and which ending you reach. There is no combat and "
    "no time limit, only a warm hand-drawn world, a soft original soundtrack, and characters with something to "
    "say. Designed for players who enjoy story rich games, charming art and relaxed exploration at their own pace."
)


def word_count(text):
    return len(text.split())


def recognised_words(text):
    """Number of different words in the text that the model has learned a weight for."""
    matrix = A["prep"].named_transformers_["words"].transform([text])
    return int(matrix.nnz)


def premise_topics(text, top=3):
    """A readable summary of the description. It is not what the score is calculated from."""
    model = A["topics"]
    mix = model["nmf"].transform(model["vectorizer"].transform([text]))[0]
    if mix.sum() == 0:
        return []
    share = mix / mix.sum()
    order = share.argsort()[::-1]
    return [(model["names"][i], float(share[i]), model["top_words"][i][:5])
            for i in order if model["names"][i] and share[i] >= 0.08][:top]


def similar_rate(row):
    """Share of well-received games among the most similar training games (one of the model inputs)."""
    return float(A["prep"].named_transformers_["similar"].named_steps["rate"].transform(row)[0, 0])


def pretty(name):
    if name in NICE:
        return NICE[name]
    group, label = name.split("__", 1)
    return {"genres": "Genre: ", "tags": "Tag: ", "categories": "Category: "}[group] + label


def concept_to_row(genres, tags, categories, price, achievements, languages,
                   audio_languages, windows, mac, linux, required_age=0, description=""):
    """Turn the form inputs into the one-row table the model was trained on."""
    return pd.DataFrame([{
        "list_price": price, "Achievements": achievements, "num_languages": languages,
        "num_audio_languages": audio_languages, "Required age": required_age,
        "is_free": int(price == 0), "Windows": int(windows), "Mac": int(mac), "Linux": int(linux),
        "genres_text": "|".join(genres), "tags_text": "|".join(tags),
        "categories_text": "|".join(categories), "About the game": description,
    }])[info["feature_columns"]]


def score(row):
    return float(A["model"].predict_proba(row)[0, 1])


def explain(row, top=5):
    """Strengths and risks: each input's effect compared with a typical game.

    Description words are shown as one combined effect, with the strongest words listed separately.
    """
    weights, names, average_z = A["clf"].coef_[0], A["names"], A["average_z"]
    z = A["prep"].transform(row)[0]
    push = weights * (z - average_z)
    sigmoid = lambda x: 1 / (1 + np.exp(-x))
    base_logit = A["clf"].intercept_[0] + weights @ average_z
    to_points = lambda value: (sigmoid(base_logit + value) - sigmoid(base_logit)) * 100

    is_word = np.array([n.startswith("words__") for n in names])
    # Show the entered value next to each number input, for example "Price ($14.99)"
    shown = {"skewed__list_price": ("list_price", "${:.2f}"), "skewed__Achievements": ("Achievements", "{:.0f}"),
             "skewed__num_languages": ("num_languages", "{:.0f}"),
             "skewed__num_audio_languages": ("num_audio_languages", "{:.0f}"),
             "plain__Required age": ("Required age", "{:.0f}")}
    rows = []
    for i, name in enumerate(names):
        if is_word[i]:
            continue
        if name in shown:
            label = f"{pretty(name)} ({shown[name][1].format(row[shown[name][0]].iloc[0])})"
        elif name == "similar__good_rate":
            label = f"Similar games ({similar_rate(row):.0%} well received)"
        elif name.startswith(("skewed", "plain")) or z[i] == 1:
            label = pretty(name)
        else:
            continue
        rows.append((label, to_points(push[i])))
    rows.append(("Description words (all together)", to_points(push[is_word].sum())))

    table = pd.DataFrame(rows, columns=["Input", "Effect (points)"])
    strengths = table.sort_values("Effect (points)", ascending=False).head(top)
    risks = table.sort_values("Effect (points)").head(top)

    # strongest words that actually appear in the description
    present = is_word & (z > 0)
    effect = pd.Series((weights * z)[present], index=[n.split("__", 1)[1] for n in names[present]]).sort_values()
    up = [w for w, v in effect[::-1].items() if v > 0][:6]
    down = [w for w, v in effect.items() if v < 0][:6]
    return (sigmoid(base_logit), strengths[strengths["Effect (points)"] >= 0.5],
            risks[risks["Effect (points)"] <= -0.5], up, down)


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

TABS = ["📌 Overview", "🔮 Evaluate a concept", "ℹ️ About", "📊 Dataset and EDA", "🏆 Model results",
        "⚠️ Limitations", "📣 Project update"]
# adding ?tab=update to the app's address opens the update tab directly
start_tab = TABS[-1] if st.query_params.get("tab") == "update" else TABS[0]
tab_overview, tab_predict, tab_about, tab_data, tab_models, tab_limits, tab_update = st.tabs(TABS, default=start_tab)

# ------------------------------------------------ overview
with tab_overview:
    st.subheader("Project at a glance")
    st.write("**Question:** will a game concept be well received on Steam (at least 80% positive reviews, among "
             "games with at least 50 reviews)? A supervised **binary classification** problem.")
    best = A["results"]["test_metrics"].set_index("Model")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Games used", f"{FACTS['clean_games']:,}")
    k2.metric("Model inputs", f"{info['inputs']:,}")
    k3.metric("Algorithms compared", 5)
    k4.metric("Test ROC-AUC", f"{best.loc['Logistic Regression', 'ROC-AUC']:.3f}", help="0.5 is guessing")
    k5.metric("Test accuracy", f"{best.loc['Logistic Regression', 'Accuracy']:.1%}")
    st.markdown("**Pipeline:** raw data → cleaning → train / validation / test split → EDA → feature extraction → "
                "five algorithms (default, then tuned) → feature selection → feature engineering → final model "
                "(**Logistic Regression**) → app")
    st.caption(f"Raw data: {FACTS['raw_rows']:,} rows and {FACTS['raw_columns']} columns. Split: "
               f"{FACTS['train']:,} train, {FACTS['validation']:,} validation, {FACTS['test']:,} test.")

    c1, c2 = st.columns(2)
    with c1:
        figure("cleaning_funnel")
    with c2:
        figure("target")

    st.markdown("#### Model comparison (first round, 382 inputs)")
    overview = A["results"]["model_comparison"][["Model", "CV ROC-AUC", "Test ROC-AUC", "Accuracy", "Precision",
                                                  "Recall", "F1"]]
    st.dataframe(overview, hide_index=True, width="stretch", column_config={
        c: st.column_config.NumberColumn(format="%.3f") for c in overview.columns[1:]})
    figure("roc_pr")

    st.markdown("#### Final model against the first version")
    st.dataframe(A["results"]["first_vs_final"], hide_index=True, width="stretch")

    st.markdown("#### Key findings")
    st.markdown(
        "- Visual style and story tags (2D, Story Rich, Puzzle) go with better reception; massively multiplayer "
        "games do much worse.\n"
        "- No single number (price, achievements, languages) predicts reception well on its own.\n"
        "- Adding how similar games were received, and the description words, raised test ROC-AUC from 0.745 to "
        "0.765, at the cost of more overfitting.\n"
        "- Similar games' playtime and five extra store details added nothing, and Gradient Boosting did not "
        "clearly beat Logistic Regression on the final inputs.\n"
        "- Games close to the 80% line are the hardest to classify.")

# ------------------------------------------------ predict
with tab_predict:
    st.subheader("Describe your game concept")
    # starting values of the form (kept in session state so that the buttons can change them)
    for key, value in {"genres": ["Indie"], "tags": ["2D"], "categories": ["Single-player"], "price": 14.99,
                       "achievements": 20, "languages": 3, "audio_languages": 0, "age": 0, "windows": True,
                       "mac": False, "linux": False}.items():
        st.session_state.setdefault(key, value)

    def fill_random():
        st.session_state.update(random_concept(info))
        st.session_state.pop("result", None)     # the old result belongs to the old inputs

    b1, b2, _ = st.columns([1, 1, 2])
    b1.button("Fill in an example description",
              on_click=lambda: st.session_state.update(description=EXAMPLE))
    b2.button("🎲 Random concept", on_click=fill_random,
              help="Fills the whole form with a made-up game. Then press Estimate reception.")
    description = st.text_area(
        f"About the game (required, at least {info['min_words']} words, in English)", key="description", height=180,
        placeholder="Describe the premise, what the player does, the setting and the style, as on a store page.")
    words = word_count(description)
    st.caption(f"{words} / {info['min_words']} words. The count updates when you click outside the box. "
               "100 to 200 words is typical of the games the model learned from.")
    with st.form("concept"):
        left, right = st.columns(2)
        with left:
            genres = st.multiselect("Genres", info["genres"], key="genres")
            tags = st.multiselect(f"Tags (style and gameplay, at least {info['min_tags']})", info["tags"],
                                  key="tags", help="Choose the tags you would use to describe the game.")
            categories = st.multiselect("Features (categories)", info["categories"], key="categories")
        with right:
            c1, c2 = st.columns(2)
            price = c1.number_input("Price (USD, 0 = free)", min_value=0.0, max_value=500.0, step=0.5, key="price")
            achievements = c2.number_input("Number of achievements", min_value=0, max_value=1000, key="achievements")
            languages = c1.number_input("Supported languages", min_value=1, max_value=110, key="languages")
            audio_languages = c2.number_input("Languages with full voice", min_value=0, max_value=110, key="audio_languages")
            age = c1.number_input("Age rating (0 = none)", min_value=0, max_value=21, key="age")
            st.write("Platforms")
            p1, p2, p3 = st.columns(3)
            windows = p1.checkbox("Windows", key="windows")
            mac = p2.checkbox("Mac", key="mac")
            linux = p3.checkbox("Linux", key="linux")
        submitted = st.form_submit_button("Estimate reception", type="primary")

    if submitted:
        # The model returns a number for any input, so we check that the concept is a real one first
        problems = []
        if words < info["min_words"]:
            problems.append(f"Write a **description** of at least {info['min_words']} words "
                            f"(now {words}).")
        elif recognised_words(description) < 15:
            problems.append("The **description** has too few words the model knows. Write it in English and "
                            "describe the game itself.")
        if not genres:
            problems.append("Choose at least one **genre**.")
        if len(tags) < info["min_tags"]:
            problems.append(f"Choose at least {info['min_tags']} **tags** (now {len(tags)}).")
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
                                          "linux": linux, "required_age": age, "description": description}

    if "result" not in st.session_state:
        st.info("Fill in the concept above and press **Estimate reception**.")
    else:
        inputs = st.session_state["result"]
        row = concept_to_row(**inputs)
        current = score(row)
        typical, strengths, risks, words_up, words_down = explain(row)

        st.divider()
        st.subheader("Result")
        m1, m2, m3 = st.columns(3)
        m1.metric("Estimated chance of being well received", f"{current:.0%}")
        m2.metric("A typical game scores about", f"{typical:.0%}")
        m3.metric("Share of all games that are well received", f"{info['train_good_rate']:.0%}")
        st.progress(min(max(current, 0.0), 1.0))
        st.write(f"Of the {info['neighbours']} past games with the most similar genres, tags and features, "
                 f"**{similar_rate(row):.0%}** were well received.")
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
                   "Only the inputs you selected, the similar games and the description are listed.")

        st.markdown("#### 📝 Your description")
        found = premise_topics(inputs["description"])
        if found:
            st.write("Your premise reads mostly as: " +
                     ", ".join(f"**{name}** ({share:.0%})" for name, share, _ in found))
            st.caption("This topic summary is only a reading aid. The score is calculated from the individual words, "
                       "not from these topics.")
        else:
            st.write("No clear theme was found in the description.")
        w1, w2 = st.columns(2)
        w1.write("**Words that raised the score:** " + (", ".join(words_up) or "none"))
        w2.write("**Words that lowered the score:** " + (", ".join(words_down) or "none"))
        st.caption("These are patterns in how past store descriptions were worded. Swapping words will not change "
                   "how players receive a real game.")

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
             "concept and write a short description; the app returns (1) the estimated chance of good reception, "
             "(2) the strengths and risks of the concept, (3) a reading of the premise, and (4) suggestions that did "
             "well in similar games. The model is logistic regression, "
             "chosen because every input has a weight, so each score can be explained.")
    st.subheader("Who it is for")
    st.write("Solo developers, small indie teams and startup studios. Secondary users: publishers and investors "
             "assessing pitches, and game design students.")
    st.subheader("How to use it")
    st.markdown("1. Open **Evaluate a concept**, write at least 100 words about your game, choose at least 5 tags and fill in the form.\n"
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
    st.write("In this first round Gradient Boosting scored highest, but **Logistic Regression** was only about 0.02 "
             "lower, showed almost no overfitting and gives a weight for every input, so it was chosen. The choice "
             "was made with validation and cross-validation results.")

    st.subheader("Confusion matrices")
    figure("confusion_matrices")
    st.subheader("ROC and precision-recall curves")
    figure("roc_pr")
    st.subheader("Overfitting and underfitting")
    figure("fit")

    st.header("Feature selection")
    st.write("Three techniques, each tested on subsets of the 382 inputs with 5-fold cross-validation on the training "
             "data (CV ROC-AUC). No subset improved Logistic Regression, but L1 matched the full score with 181 "
             "inputs. The numbers in brackets are the sizes of subsets 1 to 3.")
    selection = results["feature_selection"]
    for technique, group in selection.groupby("Technique", sort=False):
        st.markdown(f"**{technique}**")
        st.dataframe(group.drop(columns="Technique"), hide_index=True, width="stretch", column_config={
            c: st.column_config.NumberColumn(format="%.3f") for c in group.columns[2:]})

    st.header("Feature engineering: before and after")
    st.write("Each new input was compared with the same model without it (CV ROC-AUC, training data). The "
             "description experiments were run with Logistic Regression only.")
    st.dataframe(results["feature_engineering"], hide_index=True, width="stretch", column_config={
        c: st.column_config.NumberColumn(format="%.4f") for c in ["Before", "After"]})
    st.caption("Playtime and player counts of the game itself exist only after launch, so only the averages of "
               "similar past games were tried. The five extra store details are description length, number of "
               "screenshots, website, support email and release month. For playtime, Gradient Boosting was run "
               "without the description words.")

    st.header("Gradient Boosting on the final inputs")
    st.write("Gradient Boosting scored highest in the first round, so it was checked again with the newer inputs "
             "(5-fold cross-validation, training data).")
    st.dataframe(results["boosting_check"], hide_index=True, width="stretch",
                 column_config={"CV ROC-AUC": st.column_config.NumberColumn(format="%.4f")})
    st.write("Description words did not help Gradient Boosting. Its best result is only 0.003 above Logistic "
             "Regression, too little to give up the explanation of each score, so the model was not changed.")

    st.header("Final model: Logistic Regression")
    st.write(f"{info['inputs']:,} inputs: the first 382, the good rate of the {info['neighbours']} most similar "
             "training games, and 5,000 description words (TF-IDF). `C = 0.3`. The test set was used once for this "
             "model, after the settings were fixed.")
    st.dataframe(results["first_vs_final"], hide_index=True, width="stretch")
    st.caption("The final model's training score of 0.831 is a little too high, because each training game can "
               "count itself among its similar games when scored again. Computed without that, it is 0.817. "
               "Validation and test scores are not affected.")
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
    st.caption("These are the cases where the model was most sure and wrong. The data does not show game quality, "
               "which may explain some of them.")

# ------------------------------------------------ limits
with tab_limits:
    st.subheader("Limitations")
    st.markdown(
        "- The score only applies to games that reach **50 reviews**.\n"
        "- It is an **estimate** from patterns in past Steam games, not a promise. Accuracy is moderate "
        "(about 70% on test games).\n"
        "- Results show **associations, not causes**. Adding a tag will not by itself make a game better received.\n"
        "- Tags, categories and descriptions show their values **at collection time**, so some may reflect how a "
        "game was received after launch. The model is not completely free of after-launch information.\n"
        "- The inputs say little about **game quality**, such as polish, marketing or timing.\n"
        "- The data was split at random, so it does not test predictions for **future releases**.\n"
        "- The test games were also looked at in earlier experiments, before the split was reorganised.\n"
        "- The final model **overfits** more than the first one (ROC-AUC 0.82 on training, 0.77 on test).\n"
        "- Games with **few tags** were well received far less often (19% with 0 to 3 tags, 62% with 16 or more). "
        "Tags are partly added by players after launch, so this carries after-launch information. A concept with "
        "very few tags can score unfairly low, so the app asks for at least 5. This reduces the problem but does "
        "not remove it.\n"
        "- It learned from published **store descriptions**, which may be edited after launch (for example to "
        "mention awards). A developer's draft may be written differently.\n"
        "- It counts **words**. It cannot judge whether a story is good, original or well written, and a "
        "description that is not in English will not be understood.\n"
        "- \"Similar games\" can include games released **later** than a comparable past launch.\n"
        "- On the final inputs only Logistic Regression and Gradient Boosting were compared, not all five "
        "algorithms.\n"
        "- Suggestions come from a model that mostly scores inputs separately, so unusual combinations may not "
        "make sense for a real game.")

# ------------------------------------------------ update
with tab_update:
    st.subheader("Project update")
    st.markdown((BASE / "update.md").read_text(encoding="utf-8"))

    results = A["results"]
    st.divider()
    st.subheader("The work in charts and tables")

    st.markdown("#### 1. Data cleaning")
    figure("cleaning_funnel")

    st.markdown("#### 2. Five algorithms (first round)")
    first = results["model_comparison"][["Model", "CV ROC-AUC", "Test ROC-AUC", "Accuracy", "F1"]]
    st.dataframe(first, hide_index=True, width="stretch", column_config={
        c: st.column_config.NumberColumn(format="%.3f") for c in first.columns[1:]})
    figure("roc_pr")

    st.markdown("#### 3. Feature selection (Logistic Regression)")
    selection = results["feature_selection"]
    selection = selection[selection["Model"] == "Logistic Regression"]
    rows = [{"Technique": "None (all inputs)", "Inputs kept": 382, "CV ROC-AUC": selection["All 382"].iloc[0]}]
    for _, line in selection.iterrows():
        name, sizes = line["Technique"].rstrip(")").split(" (")
        rows.append({"Technique": name, "Inputs kept": int(sizes.split("/")[-1]), "CV ROC-AUC": line["Subset 3"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"CV ROC-AUC": st.column_config.NumberColumn(format="%.3f")})
    st.caption("The largest subset tried for each technique. L1 kept the full score with fewer than half the inputs.")

    st.markdown("#### 4. Feature engineering (Logistic Regression)")
    engineering = results["feature_engineering"]
    engineering = engineering[engineering["Model"] == "Logistic Regression"].copy()
    engineering["Change in CV ROC-AUC"] = engineering["After"] - engineering["Before"]
    short = {"Price bands + genre and category counts": "Price bands",
             "Similar games' good rate (25 neighbours)": "Similar games",
             "Similar games' player counts": "Player counts", "Description: 20 NMF topics": "Topics",
             "Similar games' playtime": "Playtime", "Five extra store details": "Store details",
             "Description: TF-IDF 5000 words": "Words", "Description: TF-IDF words + 20 topics": "Words+topics"}
    st.bar_chart(engineering.assign(Input=engineering["Experiment"].map(short)), x="Input",
                 y="Change in CV ROC-AUC", horizontal=True, sort=False)
    st.caption("How much each new input changed the score. Only similar games and description words were worth adding.")
    st.dataframe(engineering.drop(columns="Model"), hide_index=True, width="stretch", column_config={
        c: st.column_config.NumberColumn(format="%.4f") for c in ["Before", "After", "Change in CV ROC-AUC"]})

    st.markdown("#### 5. Gradient Boosting checked again")
    st.dataframe(results["boosting_check"], hide_index=True, width="stretch",
                 column_config={"CV ROC-AUC": st.column_config.NumberColumn(format="%.4f")})
    st.caption("Cross-validation on the training data. Logistic Regression is the chosen model; no Gradient Boosting "
               "version was clearly better.")

    st.markdown("#### 6. Final model on the test set")
    st.dataframe(results["confusion_matrix"], hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        figure("calibration")
    with c2:
        figure("weights")
