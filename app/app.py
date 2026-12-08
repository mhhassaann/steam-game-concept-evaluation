"""Steam Game Concept Evaluator: a Streamlit app for the trained model."""
import json
from base64 import b64encode
from html import escape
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
            good = round(similar_rate(row) * info["neighbours"])
            label = f"Similar games ({good} of the {info['neighbours']} closest were well received)"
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
# Look: a measuring instrument. A concept goes in on the left, a reading comes out on the right.
st.markdown(f"<style>{(BASE / 'style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

PAGES = ["Evaluate", "Overview", "Data", "Models", "Limits", "Update"]
if "page" not in st.session_state:
    # adding ?tab=update to the app's address opens the update page directly
    st.session_state["page"] = "Update" if st.query_params.get("tab") == "update" else "Evaluate"


def go(page):
    st.session_state["page"] = page


def html(text):
    st.markdown(text, unsafe_allow_html=True)


def plate(number, title, note=""):
    """Heading of one block: a small stamped number, a title and one line of help."""
    stamp = f'<span class="stamp">{number}</span>' if number else ""
    html(f'<div class="plate">{stamp}<div><h3>{title}</h3><p>{note}</p></div></div>')


def meter(value=None, mark=None, segments=25):
    """A row of lamps filled up to the value, with an optional marker for a typical game."""
    lit = 0 if value is None else round(value * segments)
    lamps = "".join(f'<i class="{"on" if i < lit else ""}"></i>' for i in range(segments))
    marker = "" if mark is None else f'<b style="left:{mark * 100:.1f}%"></b>'
    return f'<div class="meter">{lamps}{marker}</div>'


def table(frame, formats=None):
    st.dataframe(frame, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format=f) for c, f in (formats or {}).items()})


def three_decimals(frame, columns):
    return {c: "%.3f" for c in columns if c in frame.columns}


logo = b64encode((BASE / "steam_logo.png").read_bytes()).decode()
html(f'<div class="masthead"><img src="data:image/png;base64,{logo}" alt="Steam logo">'
     '<div><h1>Steam Game Concept Evaluator</h1>'
     '<p>Test a game idea against patterns in about 30,000 released games.</p></div></div>')
if sklearn.__version__ != info["versions"]["scikit-learn"]:
    st.warning(f"This app uses scikit-learn {sklearn.__version__}, but the model was saved with "
               f"{info['versions']['scikit-learn']}. Results may be wrong.")

with st.container(horizontal=True, key="nav"):
    for name in PAGES:
        st.button(name, key=f"nav_{name}", on_click=go, args=(name,),
                  type="primary" if st.session_state["page"] == name else "secondary")
page = st.session_state["page"]
results = A["results"]


# the form's starting values. Re-saving them on every run keeps what was typed while another page is open
for key, value in {"description": "", "genres": ["Indie"], "tags": ["2D"], "categories": ["Single-player"],
                   "price": 14.99, "achievements": 20, "languages": 3, "audio_languages": 0, "age": 0,
                   "platforms": ["Windows"]}.items():
    st.session_state[key] = st.session_state.get(key, value)


# ------------------------------------------------ evaluate
def fill_random():
    concept = random_concept(info)
    st.session_state.update(concept)
    st.session_state["platforms"] = [n for n, k in [("Windows", "windows"), ("Mac", "mac"), ("Linux", "linux")]
                                     if concept.get(k)]
    st.session_state.pop("result", None)     # the old result belongs to the old inputs


def page_evaluate():
    left, right = st.columns([1.7, 1], gap="large")
    with left:
        plate(1, "The pitch", "Write it as you would on a store page: premise, what the player does, setting, style.")
        with st.container(horizontal=True, key="fillers"):
            st.button("Use example text", on_click=lambda: st.session_state.update(description=EXAMPLE))
            st.button("Surprise me", on_click=fill_random,
                      help="Fills the whole form with a made-up game. Then press Estimate reception.")
        description = st.text_area("About the game", key="description", height=170, label_visibility="collapsed",
                                   placeholder=f"At least {info['min_words']} words, in English.")
        words = word_count(description)
        html(f'<div class="counter">{meter(min(words / info["min_words"], 1.0), segments=20)}'
             f'<span>{words} / {info["min_words"]} words</span></div>')

        with st.form("concept", border=False):
            plate(2, "The game", f"Pick the genres, at least {info['min_tags']} tags and the features.")
            genres = st.pills("Genres", info["genres"], selection_mode="multi", key="genres")
            tags = st.multiselect(f"Tags: style and gameplay (at least {info['min_tags']})", info["tags"], key="tags")
            categories = st.multiselect("Features", info["categories"], key="categories")

            plate(3, "The release", "What you plan to ship.")
            c1, c2 = st.columns(2)
            price = c1.number_input("Price in USD (0 = free)", min_value=0.0, max_value=500.0, step=0.5, key="price")
            achievements = c2.number_input("Achievements", min_value=0, max_value=1000, key="achievements")
            languages = c1.number_input("Supported languages", min_value=1, max_value=110, key="languages")
            audio_languages = c2.number_input("Languages with full voice", min_value=0, max_value=110,
                                              key="audio_languages")
            age = c1.number_input("Age rating (0 = none)", min_value=0, max_value=21, key="age")
            with c2:
                platforms = st.pills("Platforms", ["Windows", "Mac", "Linux"], selection_mode="multi",
                                     key="platforms")
            submitted = st.form_submit_button("Estimate reception", type="primary", width="stretch")

        windows, mac, linux = ("Windows" in platforms), ("Mac" in platforms), ("Linux" in platforms)
        if submitted:
            # The model returns a number for any input, so we check that the concept is a real one first
            problems = []
            if words < info["min_words"]:
                problems.append(f"Write a **description** of at least {info['min_words']} words (now {words}).")
            elif recognised_words(description) < 15:
                problems.append("The **description** has too few words the model knows. Write it in English and "
                                "describe the game itself.")
            if not genres:
                problems.append("Choose at least one **genre**.")
            if len(tags) < info["min_tags"]:
                problems.append(f"Choose at least {info['min_tags']} **tags** (now {len(tags)}).")
            if not platforms:
                problems.append("Choose at least one **platform**.")
            if audio_languages > languages:
                problems.append("**Languages with full voice** cannot be more than **supported languages**.")
            if problems:
                st.session_state.pop("result", None)
                st.error("Please complete the concept:\n\n" + "\n".join(f"- {p}" for p in problems))
            else:
                st.session_state["result"] = {
                    "genres": genres, "tags": tags, "categories": categories, "price": price,
                    "achievements": achievements, "languages": languages, "audio_languages": audio_languages,
                    "windows": windows, "mac": mac, "linux": linux, "required_age": age, "description": description}

    inputs = st.session_state.get("result")
    if inputs:
        row = concept_to_row(**inputs)
        current = score(row)
        typical, strengths, risks, words_up, words_down = explain(row)

    with right:
        with st.container(key="reading"):
            if not inputs:
                html('<div class="dial idle"><span class="label">Reading</span><strong>--<small>%</small></strong>'
                     f'{meter()}<p>Fill in the three parts and press <em>Estimate reception</em>.</p></div>')
            else:
                tone, verdict = (("good", "Relatively strong") if current >= 0.65 else
                                 ("mid", "Around average") if current >= 0.45 else ("bad", "Risky"))
                html(f'<div class="dial {tone}"><span class="label">Chance of being well received</span>'
                     f'<strong>{current * 100:.0f}<small>%</small></strong>{meter(current, typical)}'
                     f'<span class="scale">▲ marks a typical game, {typical:.0%}</span>'
                     f'<span class="verdict">{verdict}</span>'
                     f'<dl><div><dt>{round(similar_rate(row) * info["neighbours"])}/{info["neighbours"]}</dt>'
                     f'<dd>of the most similar past games were well received</dd></div>'
                     f'<div><dt>{info["train_good_rate"]:.0%}</dt><dd>of all games are well received</dd></div></dl></div>')
            st.caption("Well received means at least 80% positive reviews, among games with at least 50 reviews. "
                       "An estimate from past patterns, not a guarantee.")

    if not inputs:
        return

    plate("", "What moved the score", "Compared with a typical game, in percentage points. Approximate.")
    effects = pd.concat([strengths, risks]).sort_values("Effect (points)", ascending=False)
    if effects.empty:
        st.write("No input stands out.")
    else:
        largest = effects["Effect (points)"].abs().max()
        lines = ""
        for label, value in effects.itertuples(index=False):
            side = "up" if value > 0 else "down"
            lines += (f'<div class="line {side}"><span>{escape(label)}</span>'
                      f'<span class="track"><i style="width:{abs(value) / largest * 50:.1f}%"></i></span>'
                      f'<em>{value:+.1f}</em></div>')
        html(f'<div class="ledger">{lines}</div>')

    plate("", "How your description reads", "")
    found = premise_topics(inputs["description"])
    if found:
        st.write("Your premise reads mostly as: " + ", ".join(f"**{n}** ({s:.0%})" for n, s, _ in found))
        st.caption("This topic summary is only a reading aid. The score is calculated from the individual words.")
    else:
        st.write("No clear theme was found in the description.")
    chips = lambda words_, side: "".join(f'<span class="chip {side}">{escape(w)}</span>' for w in words_) or "none"
    html(f'<div class="words"><div><h4>Words that raised the score</h4>{chips(words_up, "up")}</div>'
         f'<div><h4>Words that lowered it</h4>{chips(words_down, "down")}</div></div>')
    st.caption("Patterns in how past store descriptions were worded. Swapping words will not change how players "
               "receive a real game.")

    suggestions, group_rate, kind, size = suggest(row, inputs["genres"], current)
    plate("", "What could be added", f"Compared with {size:,} {kind}: {group_rate:.0%} were well received.")
    if suggestions.empty:
        st.write("No suggestions that the data supports for this concept.")
    else:
        cards = ""
        for add, group, change, rate, versus, games in suggestions.itertuples(index=False):
            cards += (f'<div class="card"><span class="kind">{group}</span><h4>{escape(add)}</h4>'
                      f'<strong>{change:+.1f}</strong><span> points on your score</span>'
                      f'<p>{rate:.0f}% of {games:,} similar games with it were well received</p></div>')
        html(f'<div class="cards">{cards}</div>')
        st.caption("Patterns, not promises. Adding a tag will not by itself improve a real game.")


# ------------------------------------------------ overview
def page_overview():
    plate("", "The question",
          "Will a game concept be well received on Steam: at least 80% positive reviews, among games with 50 or more?")
    best = results["test_metrics"].set_index("Model").loc["Logistic Regression"]
    with st.container(horizontal=True, key="readouts"):
        st.metric("Games used", f"{FACTS['clean_games']:,}")
        st.metric("Model inputs", f"{info['inputs']:,}")
        st.metric("Algorithms", 5)
        st.metric("Test ROC-AUC", f"{best['ROC-AUC']:.3f}", help="0.5 is guessing")
        st.metric("Test accuracy", f"{best['Accuracy']:.1%}")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        plate("", "Problem", "")
        st.write("Developers spend months or years building a game before they learn how players will react, yet "
                 "genre, tags, platforms and price are chosen during planning. About three quarters of Steam games "
                 "never reach 50 reviews, and only 55% of those that do are well received.")
        plate("", "Who it is for", "")
        st.write("Solo developers, small indie teams and startup studios. Also publishers and investors assessing "
                 "pitches, and game design students.")
    with c2:
        plate("", "Solution", "")
        st.write("A model trained on about 30,000 Steam games. You describe a concept; the app returns the estimated "
                 "chance of good reception, the strengths and risks, a reading of the premise, and suggestions. The "
                 "model is logistic regression, chosen because every input has a weight, so scores can be explained.")
        plate("", "How to use it", "")
        st.markdown("1. Open **Evaluate** and write at least 100 words about your game.\n"
                    "2. Choose genres, at least 5 tags and the release details.\n"
                    "3. Press **Estimate reception**, read the result, change the concept and try again.")

    plate("", "Pipeline", "")
    steps = ["Raw data", "Cleaning", "Split", "EDA", "Feature extraction", "Five algorithms", "Feature selection",
             "Feature engineering", "Final model", "App"]
    html('<ol class="pipeline">' + "".join(f"<li>{s}</li>" for s in steps) + "</ol>")
    st.caption(f"Raw data: {FACTS['raw_rows']:,} rows and {FACTS['raw_columns']} columns. Split: "
               f"{FACTS['train']:,} train, {FACTS['validation']:,} validation, {FACTS['test']:,} test.")

    plate("", "Key findings", "")
    st.markdown(
        "- Visual style and story tags (2D, Story Rich, Puzzle) go with better reception; massively multiplayer "
        "games do much worse.\n"
        "- No single number (price, achievements, languages) predicts reception well on its own.\n"
        "- Adding how similar games were received, and the description words, raised test ROC-AUC from 0.745 to "
        "0.765, at the cost of more overfitting.\n"
        "- Similar games' playtime and five extra store details added nothing, and neither Gradient Boosting nor "
        "Random Forest clearly beat Logistic Regression.\n"
        "- Games close to the 80% line are the hardest to classify.")


# ------------------------------------------------ data
def page_data():
    st.write(f"**Source:** Kaggle, *130K+ Steam Games: Prices, Tags, Reviews, CCU* (sibamsamanta07). "
             f"{FACTS['raw_rows']:,} rows and {FACTS['raw_columns']} columns of Steam store data. "
             "**Target:** a game is *well received* if at least 80% of its reviews are positive. "
             f"Charts use the training data only ({FACTS['train']:,} games), except the first two on cleaning.")
    sections = ["Cleaning", "Target", "Numbers", "Against target", "Genres and tags", "Time and correlation",
                "Leakage"]
    section = st.pills("Section", sections, default="Cleaning", key="data_section",
                       label_visibility="collapsed") or "Cleaning"
    if section == "Cleaning":
        figure("missing_raw")
        figure("cleaning_funnel")
        st.write("Repaired a joined column header, removed copied games, kept games with 50+ reviews, removed "
                 "non-game software, cleaned language lists, rebuilt the original price from the sale price, and "
                 "removed labels that only appear after success (trading cards, Early Access, Free To Play).")
    elif section == "Target":
        figure("target")
        figure("positive_ratio")
    elif section == "Numbers":
        figure("numeric_distributions")
        figure("outliers_box")
        st.markdown("**Outliers by the IQR rule**")
        table(pd.read_csv(BASE / "assets" / "outliers.csv"))
    elif section == "Against target":
        for name in ["price_groups", "achievement_groups", "language_groups", "platforms", "scatter"]:
            figure(name)
    elif section == "Genres and tags":
        for name in ["genres", "tags", "categories", "extreme_tags", "genre_tag_heatmap"]:
            figure(name)
    elif section == "Time and correlation":
        figure("release_year")
        figure("correlation")
    else:
        figure("leakage")
    st.caption("All charts show associations, not causes.")


# ------------------------------------------------ models
def page_models():
    sections = ["First round", "Selection", "Engineering", "Final model", "Errors"]
    section = st.pills("Section", sections, default="First round", key="model_section",
                       label_visibility="collapsed") or "First round"
    if section == "First round":
        plate("", "Five algorithms, default and tuned",
              "Tuned with 5-fold cross-validation on the training data. Split: 64% train, 16% validation, 20% test.")
        comparison = results["model_comparison"]
        scores = comparison.drop(columns="Best settings")
        table(scores, three_decimals(scores, scores.columns[1:]))
        st.markdown("**Test ROC-AUC** (0.5 is guessing, 1.0 is perfect)")
        st.bar_chart(comparison, x="Model", y="Test ROC-AUC", sort=False, color="#2f5d8a", horizontal=True)
        st.write("Gradient Boosting scored highest, but **Logistic Regression** was only about 0.02 lower, showed "
                 "almost no overfitting and gives a weight for every input, so it was chosen, using validation and "
                 "cross-validation results.")
        st.markdown("**Best settings found**")
        table(comparison[["Model", "Best settings"]])
        for name in ["confusion_matrices", "roc_pr", "fit"]:
            figure(name)
    elif section == "Selection":
        plate("", "Feature selection", "Three techniques on subsets of the 382 inputs (CV ROC-AUC, training data).")
        st.write("No subset improved Logistic Regression, but L1 matched the full score with 181 inputs. The numbers "
                 "in brackets are the sizes of subsets 1 to 3.")
        for technique, group in results["feature_selection"].groupby("Technique", sort=False):
            st.markdown(f"**{technique}**")
            table(group.drop(columns="Technique"), three_decimals(group, group.columns[2:]))
    elif section == "Engineering":
        plate("", "Feature engineering: before and after",
              "Each new input against the same model without it (CV ROC-AUC, training data).")
        engineering = results["feature_engineering"]
        table(engineering, {"Before": "%.4f", "After": "%.4f"})
        st.caption("Description experiments used Logistic Regression only. Playtime and player counts are averages "
                   "over similar past games, because a game's own values exist only after launch. The five extra "
                   "store details are description length, screenshots, website, support email and release month. For "
                   "playtime, Gradient Boosting was run without the description words.")
        plate("", "Tree models checked again", "They scored highest in the first round, so they were tried again.")
        table(results["boosting_check"], {"CV ROC-AUC": "%.4f"})
        st.write("Description words did not help Gradient Boosting or Random Forest, and both overfitted far more than "
                 "Logistic Regression with them. The best tree result is only 0.003 above Logistic Regression, too "
                 "little to give up the explanation of each score, so the model was not changed.")
    elif section == "Final model":
        plate("", "Final model: Logistic Regression",
              f"{info['inputs']:,} inputs: the first 382, the good rate of the {info['neighbours']} most similar "
              "training games, and 5,000 description words (TF-IDF). C = 0.3.")
        st.write("The test set was used once for this model, after the settings were fixed.")
        table(results["first_vs_final"])
        st.caption("The final model's training score of 0.831 is a little too high, because each training game can "
                   "count itself among its similar games when scored again. Computed without that, it is 0.817. "
                   "Validation and test scores are not affected.")
        metrics = results["test_metrics"]
        table(metrics, three_decimals(metrics, metrics.columns[1:]))
        matrix = results["confusion_matrix"]
        table(matrix)
        values = matrix[["Predicted not good", "Predicted good"]].to_numpy()
        st.caption(f"{values[1, 1] / values[1].sum():.0%} of well-received games were found, and "
                   f"{values[0, 0] / values[0].sum():.0%} of the others were identified.")
        c1, c2 = st.columns(2)
        with c1:
            figure("calibration")
        with c2:
            figure("weights")
    else:
        figure("errors")
        st.markdown("**The most confident mistakes**")
        table(pd.read_csv(BASE / "assets" / "confident_mistakes.csv"))
        st.caption("The cases where the model was most sure and wrong. The data does not show game quality, which "
                   "may explain some of them.")


# ------------------------------------------------ limits
def page_limits():
    plate("", "Limitations", "Read these before trusting a score.")
    limits = {
        "What the score means": [
            "It only applies to games that reach **50 reviews**.",
            "It is an **estimate** from past Steam games, not a promise. Accuracy is moderate (about 70% on test games).",
            "Results show **associations, not causes**. Adding a tag will not by itself make a game better received.",
            "The inputs say little about **game quality**, such as polish, marketing or timing.",
            "Suggestions come from a model that mostly scores inputs separately, so unusual combinations may not make "
            "sense for a real game."],
        "Information from after launch": [
            "Tags, categories and descriptions show their values **at collection time**, so the model is not "
            "completely free of after-launch information.",
            "Games with **few tags** were well received far less often (19% with 0 to 3 tags, 62% with 16 or more). "
            "A concept with very few tags can score unfairly low, so the app asks for at least 5. This reduces the "
            "problem but does not remove it.",
            "Published **store descriptions** may be edited after launch. A developer's draft may be written "
            "differently.",
            "It counts **words**. It cannot judge whether a story is good, and a description that is not in English "
            "will not be understood."],
        "How it was tested": [
            "The data was split at random, so it does not test predictions for **future releases**.",
            "\"Similar games\" can include games released **later** than a comparable past launch.",
            "The test games were also looked at in earlier experiments, before the split was reorganised.",
            "The final model **overfits** more than the first one (ROC-AUC 0.82 on training, 0.77 on test).",
            "On the final inputs only Logistic Regression, Gradient Boosting and Random Forest were compared."],
    }
    for title, items in limits.items():
        st.markdown(f"#### {title}")
        st.markdown("\n".join(f"- {item}" for item in items))


# ------------------------------------------------ update
def page_update():
    plate("", "Project update", "")
    st.markdown((BASE / "update.md").read_text(encoding="utf-8"))
    plate("", "Data cleaning", "")
    figure("cleaning_funnel")
    plate("", "Five algorithms, first round", "")
    first = results["model_comparison"][["Model", "CV ROC-AUC", "Test ROC-AUC", "Accuracy", "F1"]]
    table(first, three_decimals(first, first.columns[1:]))
    figure("roc_pr")
    plate("", "Feature selection", "Logistic Regression, largest subset tried for each technique.")
    selection = results["feature_selection"]
    selection = selection[selection["Model"] == "Logistic Regression"]
    rows = [{"Technique": "None (all inputs)", "Inputs kept": 382, "CV ROC-AUC": selection["All 382"].iloc[0]}]
    for _, line in selection.iterrows():
        name, sizes = line["Technique"].rstrip(")").split(" (")
        rows.append({"Technique": name, "Inputs kept": int(sizes.split("/")[-1]), "CV ROC-AUC": line["Subset 3"]})
    table(pd.DataFrame(rows), {"CV ROC-AUC": "%.3f"})
    plate("", "Feature engineering", "Change in CV ROC-AUC for Logistic Regression.")
    engineering = results["feature_engineering"]
    engineering = engineering[engineering["Model"] == "Logistic Regression"].copy()
    engineering["Change"] = engineering["After"] - engineering["Before"]
    short = {"Price bands + genre and category counts": "Price bands",
             "Similar games' good rate (25 neighbours)": "Similar games",
             "Similar games' player counts": "Player counts", "Description: 20 NMF topics": "Topics",
             "Description: TF-IDF 5000 words": "Words", "Description: TF-IDF words + 20 topics": "Words+topics",
             "Similar games' playtime": "Playtime", "Five extra store details": "Store details"}
    st.bar_chart(engineering.assign(Input=engineering["Experiment"].map(short)), x="Input", y="Change",
                 horizontal=True, sort=False, color="#2f5d8a")
    st.caption("Only similar games and description words were worth adding.")
    plate("", "Tree models checked again", "")
    table(results["boosting_check"], {"CV ROC-AUC": "%.4f"})
    plate("", "Final model on the test set", "")
    table(results["confusion_matrix"])
    c1, c2 = st.columns(2)
    with c1:
        figure("calibration")
    with c2:
        figure("weights")


{"Evaluate": page_evaluate, "Overview": page_overview, "Data": page_data, "Models": page_models,
 "Limits": page_limits, "Update": page_update}[page]()
