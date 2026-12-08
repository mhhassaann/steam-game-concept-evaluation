::: title
Steam Game Concept Evaluator
Predicting before launch whether a game concept will be well received
Technical Project Report
Data Science and Machine Learning Internship
[Your name]
Supervisor: [Supervisor name]
[Organisation]
December 2026
:::

[TOC]

# Chapter 1. Introduction

Making a video game takes months or years, and the main decisions (genre, features, art style, price) are taken long before any player sees the result. Steam, the largest store for PC games, publishes the details and review counts of its games. This makes it possible to ask what past releases can tell a developer about a new idea.

This project builds a complete machine learning solution for that question: data collection, cleaning, exploration, feature work, five algorithms, tuning, evaluation, a web application and its public deployment.

| Item | Link |
|---|---|
| Live application | https://steam-game-concept-evaluation.streamlit.app/ |
| Source code (GitHub) | https://github.com/mhhassaann/steam-game-concept-evaluation |
| Dataset (Kaggle) | https://www.kaggle.com/datasets/sibamsamanta07/130k-steam-games-prices-tags-reviews-ccu |

![Project workflow](images/workflow.png)

# Chapter 2. Problem Statement and Objectives

## 2.1 Problem statement

Independent developers and publishers frequently commit years of production before knowing how a game concept's genre mix, feature set, aesthetic direction and price point will resonate with players at launch. Using historical Steam store data, this project builds an interpretable classical machine learning pipeline that takes a pre-launch game concept and predicts its likelihood of strong positive reception: at least 80% positive reviews among games with at least 50 reviews. It also shows which parts of the concept strengthen or weaken the estimate and which additions are associated with a higher one.

## 2.2 Why it matters and who it is for

- **Why:** a poor reception is expensive to discover after release, while a design is cheap to change early.
- **Users:** independent developers, small studios, publishers screening pitches and game design students.
- **Solution:** a web application where the user describes a concept and receives a score with reasons.
- **Expected outcomes:** an estimated chance of good reception, the strengths and risks behind it, and possible additions.
- **Type of problem:** supervised binary classification, with text processing of the description.
- **Real-world use:** an early second opinion that supports a decision. It does not replace playtesting or market research.

## 2.3 Objectives

1. Build a clean dataset that uses only information available before launch as inputs.
2. Compare at least five classification algorithms, before and after tuning.
3. Test feature extraction, selection and engineering and keep only what helps.
4. Choose a model that is accurate and whose scores can be explained.
5. Deploy the model in a public web application.

# Chapter 3. Literature Review and Existing Solutions

## 3.1 Related studies

A recent preprint, *Adaptive Explainable Ensemble with Uncertainty Based Routing for Pre-Launch Steam Game Reception Prediction*, studies a closely related question. As summarised in its listing, it predicts from store-page information whether a game reaches 75% positive reviews, uses CatBoost classifiers, reports a macro F1 of about 0.67 and applies to games that later receive at least 100 reviews [1]. A preprint has not been peer reviewed. Other public work, including a bachelor's thesis that applies a Random Forest to Steam design features [2], reports similarly moderate scores when after-launch signals are excluded.

Scores from these studies cannot be compared directly with this project, because the target, the review threshold and the data differ.

## 3.2 Existing tools

| Tool | What it offers | Difference from this project |
|---|---|---|
| SteamDB | Player counts, price and update history of released games | Describes released games; no concept evaluation |
| VG Insights (Sensor Tower) | Estimates of sales and revenue | Focuses on sales, not review reception |
| GameDiscoverCo | Newsletter and methods for estimating performance, often from wishlists | Needs a public store page and wishlists |

## 3.3 Methods used

The project relies on established methods: logistic regression [3], decision trees [4], random forests [5], gradient boosting [6], Naive Bayes for text and binary data [7], L1 regularisation [8], TF-IDF weighting [9] and non-negative matrix factorisation [10], implemented with scikit-learn [11]. Kaufman and others describe data leakage, the main risk in this project [12].

# Chapter 4. Dataset Collection and Description

## 4.1 Source and size

The data is the Kaggle dataset *130K+ Steam Games: Prices, Tags, Reviews, CCU* [13]: 130,100 rows and 40 columns, about 414 MB. One row is one entry on the Steam store.

It suits the problem because it is large, describes real games, contains the details a developer decides before launch and includes the review counts needed to build the target. Its limit is that it was collected after release.

## 4.2 Important attributes

| Attribute | Meaning | Type | Role |
|---|---|---|---|
| AppID | Store page identifier | Identifier | Finding copies |
| Name, Developers, Release date | Title, maker, date | Text and date | Finding copies and exploration |
| Price, Discount | Price and sale percentage when collected | Numerical | Input (original price rebuilt) |
| Required age | Minimum age rating | Numerical | Input |
| Achievements | Number of achievements | Numerical | Input |
| Supported languages, Full audio languages | Text and voiced languages | List stored as text | Input (counted) |
| Windows, Mac, Linux | Supported platforms | True or false | Input |
| Genres, Categories, Tags | Store labels | Categorical lists | Input |
| About the game | Store description | Text | Input |
| Positive, Negative | Review counts | Numerical | Build the target only |
| Estimated owners, Peak CCU, playtime, Recommendations, Metacritic score | Results after release | Mixed | Excluded |

The data is numerical, categorical and textual. It contains no images that were used and no time series.

## 4.3 Target

`good = 1` when positive reviews are at least 80% of all reviews, otherwise 0. Only games with at least 50 reviews are included, because a ratio from very few reviews is unreliable.

# Chapter 5. Exploratory Data Analysis

Exploration of the raw file came first. After the split, all analysis of relationships used the **training set only** (19,295 games), so the test set did not influence decisions. The charts show associations, not causes.

## 5.1 Structure, missing values and cleaning

![Missing values in the raw data](../app/assets/missing_raw.png)

Links, notes and review text are mostly empty. The columns used as inputs are complete for most games. Tags are empty for 34% of raw entries, mostly games with few or no reviews.

![Number of rows left after each cleaning step](../app/assets/cleaning_funnel.png)

From 130,100 rows, 4,354 copies were removed, then games with fewer than 50 reviews and non-game software, leaving 30,149 games.

## 5.2 Target and class balance

![Target distribution (bar and pie chart)](../app/assets/target.png)

55.2% of training games are well received, a ratio of 1.23 to 1. The classes are fairly balanced, so no resampling or class weighting was used.

![Distribution of the positive review percentage](../app/assets/positive_ratio.png)

Most games have a high positive share. 24.6% lie between 75% and 85%, close to the 80% line, and these are hard to classify.

## 5.3 Distributions and outliers

![Histograms of the numerical inputs](../app/assets/numeric_distributions.png)

All four distributions are strongly right-skewed: many small values and a few very large ones. This led to a log transform.

![Box plots used for outlier detection](../app/assets/outliers_box.png)

| Column | Upper limit (IQR rule) | Outliers | Share of games | Largest value |
|---|---|---|---|---|
| Price (USD) | 34.5 | 749 | 3.9% | 266.6 |
| Achievements | 85 | 886 | 4.6% | 9,821 |
| Supported languages | 18.5 | 614 | 3.2% | 103 |
| Audio languages | 5 | 999 | 5.2% | 103 |
| Age rating | 0 | 579 | 3.0% | 18 |

The flagged values belong to real games, so they were kept. The log transform reduces their influence.

## 5.4 Inputs against the target

![Share of well-received games by price group](../app/assets/price_groups.png)

Free games do worse (47%) than games priced 10 to 20 dollars (61%). The group above 60 dollars is very small, so its rate is unreliable.

![Share of well-received games by number of achievements](../app/assets/achievement_groups.png)

Games without achievements do worst (46%). Above zero the rate does not rise steadily.

![Share of well-received games by number of languages](../app/assets/language_groups.png)

Games with 20 or more languages do better (64%) than single-language games (53%). This may reflect budget as much as language support.

![Share of well-received games by platform](../app/assets/platforms.png)

Games that also support Mac (61% against 53%) or Linux (62% against 54%) are well received more often. Nearly all games run on Windows.

![Most common genres and their reception](../app/assets/genres.png)

Indie, Adventure and Action are the most common genres. Massively Multiplayer games are well received far less often (21%).

![Most common tags and their reception](../app/assets/tags.png)

2D (69%), Story Rich (68%) and Puzzle (65%) are well above average.

![Most common categories and their reception](../app/assets/categories.png)

Online features such as Online PvP (42%) are below average.

![Tags with the highest and lowest reception](../app/assets/extreme_tags.png)

Cozy is highest (84%) and Massively Multiplayer lowest (21%). Some tags may describe how players felt about a game, which is a leakage risk.

![Tags within each genre (heatmap)](../app/assets/genre_tag_heatmap.png)

The same tag can matter differently by genre. Multiplayer is much further below average in RPGs than in Strategy games. Blank cells have fewer than 50 games.

## 5.5 Time, correlation and relationships

![Reception by release year](../app/assets/release_year.png)

Reception is lowest around 2014 and 2015 and has risen since. Release year is not an input, and the random split does not test future releases.

![Correlation heatmap (Spearman)](../app/assets/correlation.png)

No numerical input is strongly related to the target (between -0.07 and 0.10), so only moderate accuracy can be expected.

![Scatter plots of inputs against positive review percentage](../app/assets/scatter.png)

Each dot is a game from a sample of 5,000. Every group has games above and below the 80% line, so no single input predicts reception.

## 5.6 Leakage check

![Features that grow with the number of reviews](../app/assets/leakage.png)

The share of games with Steam Trading Cards rises from 16% to 47%, and the mean number of tags from 13.7 to 18.3, as review counts grow. Both partly result from success. Trading cards were removed and the tag count is not used as an input.

# Chapter 6. Data Cleaning and Preprocessing

## 6.1 Cleaning steps

| Step | Detail and reason |
|---|---|
| Header repair | Two column names were joined (39 names for 40 values), so values sat under the wrong names |
| Exact copies | Rows sharing a store page were reduced to one (4,352 removed) |
| Near copies | Same name, developer and release date (2 removed) |
| Review threshold | Fewer than 50 reviews removed: 56.2% of games with 1 to 9 reviews were entirely positive or negative, against 1.7% with 50 to 99 |
| Non-games | Software genres such as Utilities and Video Production removed |
| Labels removed | Free To Play, Early Access and Steam Trading Cards |
| Languages | Markup and broken lists cleaned, then languages counted |
| Price | Original price rebuilt from the sale price and discount |
| Missing text | Filled with empty text, then lists created |

## 6.2 Preventing leakage

The model must only see what is known before launch. Review counts, estimated owners, peak players, playtime, recommendations, Metacritic and user scores, review text and DLC count are excluded.

## 6.3 Splitting

| Part | Games | Share | Use |
|---|---|---|---|
| Training | 19,295 | 64% | Learning, exploration, cross-validation |
| Validation | 4,824 | 16% | Comparing choices |
| Test | 6,030 | 20% | Final report |

The split is stratified (55% well received in each part) with `random_state=42`. Some test games had been looked at in earlier experiments before the split was reorganised, which should be kept in mind.

## 6.4 Transformations

All transformations sit inside a scikit-learn pipeline and are fitted on training data only.

| Input type | Transformation |
|---|---|
| Price, achievements, language counts | Median for missing values, log(1+x), standardisation |
| Age rating | Median for missing values, standardisation |
| Free and platform flags | Used as 0 or 1 |
| Genres, tags, categories | One 0/1 column per label (genres in at least 20 games, tags and categories in at least 100) |

# Chapter 7. Feature Extraction

Models need numbers, so the raw columns were turned into numerical features.

| Raw columns | Method | Features | Why it matters |
|---|---|---|---|
| Genres | Multi-hot encoding | 13 | The type of game |
| Tags | Multi-hot encoding | 314 | Style, theme and gameplay |
| Categories | Multi-hot encoding | 46 | Features such as single-player or controller support |
| Price, achievements, languages | Counting, log and scaling | 4 | Scope of the release |
| Age rating, free and platform flags | Direct values | 5 | Audience and platforms |
| **Total (first round)** | | **382** | |

## 7.1 Text features

The description was converted with **TF-IDF**: one column per word, high when the word is frequent in this description and rare in others. English stop words were removed, a word had to appear in at least 20 games, and the 5,000 most frequent were kept. **NMF topic modelling** grouped words into readable topics. Both were tested as engineered inputs in Chapter 9.

# Chapter 8. Feature Selection

Three techniques were applied inside the pipeline, so each cross-validation fold chose features from its own training games.

- **Chi-square:** scores each input on its own against the target.
- **L1 regularisation:** pushes weak weights to exactly zero.
- **Random forest importance:** ranks inputs by how much they help the trees.

## 8.1 Most important features

| Rank | Forest importance | Chi-square (good rate of games with it) | L1 weight (direction) |
|---|---|---|---|
| 1 | Price | Cute tag (75.6%) | Cute (+) |
| 2 | Achievements | 2D tag (68.7%) | Pixel Graphics (+) |
| 3 | Number of languages | Pixel Graphics tag (71.3%) | Visual Novel (+) |
| 4 | 2D tag | Massively Multiplayer tag (21.3%) | Steam Cloud (+) |
| 5 | Cute tag | Massively Multiplayer genre (20.9%) | 2D (+) |
| 6 | Steam Cloud | Story Rich tag (67.9%) | Funny (+) |
| 7 | Singleplayer tag | Visual Novel tag (74.6%) | In-App Purchases (-) |

## 8.2 Results with different subsets (cross-validation ROC-AUC)

**Chi-square**

| Model | 50 | 100 | 200 | All 382 |
|---|---|---|---|---|
| Logistic Regression | 0.718 | 0.725 | 0.736 | 0.740 |
| Decision Tree | 0.690 | 0.685 | 0.682 | 0.679 |
| Random Forest | 0.722 | 0.736 | 0.748 | 0.755 |
| Gradient Boosting | 0.721 | 0.737 | 0.752 | 0.760 |
| Naive Bayes | 0.708 | 0.707 | 0.711 | 0.709 |

**L1 regularisation**

| Model | 36 | 80 | 181 | All 382 |
|---|---|---|---|---|
| Logistic Regression | 0.713 | 0.736 | 0.740 | 0.740 |
| Decision Tree | 0.687 | 0.685 | 0.684 | 0.679 |
| Random Forest | 0.730 | 0.750 | 0.753 | 0.755 |
| Gradient Boosting | 0.731 | 0.756 | 0.759 | 0.760 |
| Naive Bayes | 0.705 | 0.719 | 0.715 | 0.709 |

**Forest importance**

| Model | 50 | 100 | 200 | All 382 |
|---|---|---|---|---|
| Logistic Regression | 0.717 | 0.732 | 0.738 | 0.740 |
| Decision Tree | 0.683 | 0.682 | 0.679 | 0.679 |
| Random Forest | 0.739 | 0.749 | 0.755 | 0.755 |
| Gradient Boosting | 0.739 | 0.754 | 0.759 | 0.760 |
| Naive Bayes | 0.702 | 0.704 | 0.707 | 0.709 |

## 8.3 Effect and decision

No subset improved Logistic Regression. L1 matched its full score with 181 of 382 inputs. Very small subsets lowered every model. Naive Bayes and the Decision Tree gained a little from fewer inputs, because they suffer more from noisy or repeated features. All inputs were kept for the final model.

# Chapter 9. Feature Engineering

New features were created from existing data and compared before and after.

| Engineered feature | Purpose |
|---|---|
| Price bands, genre and category counts | Let a linear model treat price ranges separately and measure scope |
| Similar games' good rate | How games with the closest genres, tags and categories were received |
| Similar games' player counts and playtime | Whether the market around the concept is active |
| TF-IDF words | Information in the wording of the pitch |
| NMF topics | A compact, readable view of the premise |
| Five extra store details | Details seen in a public notebook on the same data |

| Experiment | Model | Before | After | Adopted |
|---|---|---|---|---|
| Price bands and counts | Logistic Regression | 0.7403 | 0.7406 | No |
| Similar games' good rate | Logistic Regression | 0.7403 | 0.7492 | Yes |
| Similar games' good rate | Decision Tree | 0.6785 | 0.7072 | Not used |
| Similar games' good rate | Gradient Boosting | 0.7600 | 0.7581 | No |
| Similar games' player counts | Logistic Regression | 0.7492 | 0.7493 | No |
| TF-IDF, 5,000 words | Logistic Regression | 0.7492 | 0.7547 | Yes |
| NMF, 20 topics | Logistic Regression | 0.7492 | 0.7506 | Display only |
| Words and topics together | Logistic Regression | 0.7492 | 0.7548 | No |
| Similar games' playtime | Logistic Regression | 0.7547 | 0.7549 | No |
| Five extra store details | Logistic Regression | 0.7547 | 0.7548 | No |

## 9.1 The similar-games feature

For each game, the 25 most similar training games are found by cosine similarity of their labels, and the share of them that were well received becomes one input. During training each game looks only at games outside its own fold. Without this rule a game counts its own answer: the training score rose to 0.769 against 0.736 on validation, compared with 0.722 for the safe version.

The two adopted features improve Logistic Regression because they add information a weighted sum cannot form by itself: combinations of labels, and wording. The tree ensembles already learn combinations, which explains why the similar-games feature did not help them.

# Chapter 10. Machine Learning Algorithms

All five receive the same input table and return a probability of good reception. A game is predicted well received at 0.5 or higher. They were chosen because they learn in different ways and suit a table with many 0/1 columns.

| Algorithm | How it works | Strengths | Limitations |
|---|---|---|---|
| Logistic Regression | Adds weighted inputs and passes the total through a sigmoid curve | Fast; every weight can be read; little overfitting | Adds effects separately and misses combinations |
| Decision Tree | Asks a chain of yes/no questions and uses the share of good games in the final leaf | Easy to follow; needs no scaling | Memorises easily; unstable |
| Random Forest | Many trees on random samples and features, averaged | Stable; learns combinations | Larger; hard to explain; overfits here |
| Gradient Boosting (histogram) | Small trees built in sequence, each correcting the previous errors | Usually the most accurate | Slower to tune; can overfit; hard to explain |
| Naive Bayes (Bernoulli) | Combines how common each yes/no feature is in each class, assuming independence | Very fast; works with little data | Related tags are counted as separate evidence |

## 10.1 Baseline results (default settings)

| Model | Validation ROC-AUC |
|---|---|
| Gradient Boosting | 0.770 |
| Random Forest | 0.769 |
| Logistic Regression | 0.749 |
| Naive Bayes | 0.727 |
| Decision Tree | 0.595 |

The default Decision Tree reached 1.000 on training data and 0.595 on validation, a clear case of memorising.

# Chapter 11. Hyperparameter Tuning

Tuning used `GridSearchCV` or `RandomizedSearchCV` with stratified 5-fold cross-validation on the training data, scored by ROC-AUC. Preprocessing was refitted inside every fold.

| Model | Settings tuned | Combinations | Best settings |
|---|---|---|---|
| Logistic Regression | C, penalty, solver | 15 | C=0.03, L2, liblinear |
| Decision Tree | max_depth, min_samples_split, criterion | 24 | depth 12, split 100, entropy |
| Random Forest | n_estimators, max_depth, min_samples_split, min_samples_leaf | 8 | 100 trees, no depth limit, split 10, leaf 5 |
| Gradient Boosting | learning_rate, max_iter, max_leaf_nodes, l2_regularization | 8 | 0.03, 200, 63, 0 |
| Naive Bayes | alpha, binarize, fit_prior | 20 | alpha 0.1, binarize 0.0, True |

| Model | Default validation | Tuned validation | Best CV | Change |
|---|---|---|---|---|
| Logistic Regression | 0.749 | 0.752 | 0.740 | +0.004 |
| Decision Tree | 0.595 | 0.695 | 0.679 | +0.100 |
| Random Forest | 0.769 | 0.771 | 0.755 | +0.002 |
| Gradient Boosting | 0.770 | 0.776 | 0.760 | +0.005 |
| Naive Bayes | 0.727 | 0.727 | 0.709 | +0.000 |

## 11.1 Impact of the settings

- **Logistic Regression:** the penalty strength C mattered. A very strong L1 penalty (C=0.01) underfitted at 0.703.
- **Decision Tree:** depth mattered most. Depth 3 was too shallow (0.644), unlimited depth memorised; 12 was best.
- **Random Forest:** limiting depth to 8 lowered the score to about 0.727.
- **Gradient Boosting:** a slower learning rate with more trees and leaves was best, but the top settings were almost equal.
- **Naive Bayes:** the settings made almost no difference.

# Chapter 12. Model Evaluation and Comparison

## 12.1 Metrics

**Accuracy** is the share of correct predictions. **Precision** is how often a "good" prediction is right. **Recall** is the share of good games found. **F1** balances the two. **ROC-AUC** is the chance that a random good game is scored above a random other game; 0.5 is guessing. **PR-AUC** summarises precision across recall levels [14, 15]. ROC-AUC was the main measure because it does not depend on the 0.5 cut-off. Always answering "good" would give about 55% accuracy.

## 12.2 Comparison of the tuned models (first round, 382 inputs)

| Model | Baseline val. | Tuned val. | CV | Test ROC-AUC | Test PR-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|---|
| Gradient Boosting | 0.770 | 0.776 | 0.760 | 0.764 | 0.790 | 0.703 | 0.719 | 0.761 | 0.739 |
| Random Forest | 0.769 | 0.771 | 0.755 | 0.759 | 0.788 | 0.690 | 0.693 | 0.786 | 0.737 |
| Logistic Regression | 0.749 | 0.752 | 0.740 | 0.745 | 0.775 | 0.681 | 0.702 | 0.733 | 0.717 |
| Naive Bayes | 0.727 | 0.727 | 0.709 | 0.712 | 0.746 | 0.660 | 0.703 | 0.666 | 0.684 |
| Decision Tree | 0.595 | 0.695 | 0.679 | 0.684 | 0.703 | 0.645 | 0.694 | 0.640 | 0.666 |

![Confusion matrices of the five models (test set)](../app/assets/confusion_matrices.png)

Every model gets both diagonal cells well above chance. For the first-round Logistic Regression, false positives (1,035) are more common than false negatives (890).

![ROC and precision-recall curves](../app/assets/roc_pr.png)

All models beat guessing. Gradient Boosting and Random Forest are highest, Logistic Regression is close behind and the Decision Tree is weakest.

## 12.3 Overfitting and underfitting

![Training, validation and test scores](../app/assets/fit.png)

| Model | Train | Validation | Test | Train minus test |
|---|---|---|---|---|
| Random Forest | 0.914 | 0.771 | 0.759 | 0.154 |
| Gradient Boosting | 0.871 | 0.776 | 0.764 | 0.107 |
| Decision Tree | 0.761 | 0.695 | 0.684 | 0.077 |
| Logistic Regression | 0.757 | 0.752 | 0.745 | 0.012 |
| Naive Bayes | 0.714 | 0.727 | 0.712 | 0.002 |

Random Forest overfits most. Naive Bayes hardly overfits but scores low on all parts, which suggests underfitting.

## 12.4 Error analysis

In the first round, Logistic Regression was wrong on 31.9% of test games: 44.6% for games within five points of the 80% line and 27.8% for the others. Error rates by genre were close (about 29% to 36%), except Massively Multiplayer (20.5%), where most games are not well received and are easy to call.

# Chapter 13. Final Model Selection

## 13.1 Choice

**Logistic Regression** was chosen. Gradient Boosting scored about 0.02 higher in the first round, but Logistic Regression barely overfitted and gives a weight for every input, which the application needs to explain a score. After feature engineering the gap closed: on the newer inputs Gradient Boosting scored 0.751 with the description words and 0.758 without, against 0.755 for Logistic Regression. Random Forest was also tested with the description words: its cross-validation score was 0.7493, against 0.7546 without them, while its training score reached 0.9815, a sign of heavy overfitting. Its settings were not retuned for the new inputs.

The final model uses 5,383 inputs (382 original features, the similar-games rate and 5,000 words) with C=0.3. The settings were fixed before the final test evaluation.

## 13.2 Final test performance

| Version | Train ROC-AUC | Test ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 | Brier |
|---|---|---|---|---|---|---|---|---|
| First model | 0.757 | 0.745 | 0.775 | 0.681 | 0.702 | 0.733 | 0.717 | 0.203 |
| Final model | 0.817 | 0.765 | 0.789 | 0.698 | 0.719 | 0.744 | 0.731 | 0.195 |

| | Predicted not good | Predicted good |
|---|---|---|
| Actually not good | 1,730 | 969 |
| Actually good | 853 | 2,478 |

The final model is better on every test measure but overfits more. The training score of 0.817 is computed so that no game counts itself among its similar games.

![Calibration of the predicted probabilities](../app/assets/calibration.png)

The points lie close to the diagonal, so the percentages can be read as probabilities: of games scored near 70%, about 70% are well received.

![Errors of the final model](../app/assets/errors.png)

The error rate is 30.2%. Games close to the 80% line are wrong much more often (43.5% against 25.9%).

| Mistake | Game | Predicted chance | Real positive reviews | Reviews |
|---|---|---|---|---|
| False positive | Rain City | 98% | 61.1% | 131 |
| False positive | My Lovely Daughter | 97% | 69.9% | 1,261 |
| False positive | Party Hard 2 | 96% | 78.7% | 3,008 |
| False negative | Anarchy Online | 3% | 82.8% | 268 |
| False negative | CHEMISTS: Area of infection | 4% | 81.2% | 69 |

These games look, from their labels and description, like the opposite group. The inputs cannot show the quality of the finished game.

![Largest weights of the final model](../app/assets/weights.png)

Green labels raise the predicted chance and red labels lower it. These are associations, and some categories are set by Steam instead of the developer.

## 13.3 Saving and testing the model

The preprocessing and the model are saved together as one pipeline with joblib. The reloaded file gave the same test predictions as the original. The application loads this file with the same scikit-learn version (1.6.1), and the deployment instructions include an example concept with its expected score (87%) as a check.

# Chapter 14. Application Development

The application is written in Python with Streamlit, using pandas, NumPy, scikit-learn and joblib.

![Application architecture](images/architecture.png)

| File | Role |
|---|---|
| `app/app.py` | Pages, input checks, scoring, explanations and suggestions |
| `app/features.py` | The similar-games feature used by the saved model |
| `app/build_model.py` | Trains and saves the final model |
| `app/make_assets.py` | Creates the charts shown in the app |
| `app/model/` | Saved pipeline, similar-games reference and topic model |

| Page | Content |
|---|---|
| Evaluate | Concept form, score, reasons, description reading and suggestions |
| Overview | Title, problem, solution, users and pipeline |
| Data | Dataset information and charts with explanations |
| Models | Comparison, selection, engineering, final model and errors |
| Limits | What the score does and does not mean |
| Update | Progress log of the project |

Input checks require a description of at least 100 words that the model can read, at least one genre, five tags and one platform, and no more voiced languages than supported ones, so the model is not asked to judge an empty or impossible concept.

![Evaluate page](images/01_evaluate.png)

![Score for an example concept](images/02_score.png)

![What moved the score](images/04_what_moved.png)

![Suggested additions](images/05_suggestions.png)

![Models page](images/08_models.png)

![Data page](images/07_data.png)

# Chapter 15. Deployment and Hosting

The application is hosted on **Streamlit Community Cloud**, deployed from the GitHub repository with `app/app.py` as the entry file and Python 3.12. Dependencies come from `app/requirements.txt`. Pushing to the `main` branch updates the application.

**Public URL:** https://steam-game-concept-evaluation.streamlit.app/

Hugging Face Spaces was the first plan, but the Docker option needed payment.

## 15.1 Free-tier limits

According to Streamlit's documentation at the time of writing [16], an app has up to 2 CPU cores and 2.7 GB of memory, sleeps after 12 hours without visitors and has no guaranteed local file storage. These limits can change. The application's model files are about 2 MB and it stores nothing, so it fits within them. A sleeping app takes a short while to wake.

## 15.2 Repository

The repository holds the notebooks, application source, preprocessing and model scripts, results, saved model, requirements, README, deployment instructions and dataset download instructions. The raw dataset is not uploaded because of its size.

# Chapter 16. Results and Discussion

The final model ranks a good game above another game about 76 times in 100 and is right about 70% of the time, against 55% for always answering "good".

- **Concept details carry real but limited information.** Style and genre tags, price and scope matter, but no single input predicts reception.
- **Most gain came from the first features.** Engineering added about 0.014 to cross-validation ROC-AUC; many ideas added nothing.
- **Simple and complex models ended close.** This suggests the limit is the information in the data more than the algorithm.
- **Leakage control matters.** Including after-launch signals or letting games count their own result would give higher and misleading scores.

# Chapter 17. Limitations and Future Improvements

## 17.1 Limitations

- Accuracy is moderate, and the score only applies to games that reach 50 reviews.
- The inputs do not measure game quality, marketing or timing.
- The data was collected after release: tags can be added by players and descriptions edited. Games with 0 to 3 tags were well received 19% of the time, games with 16 or more 62%.
- The split is random and does not test future releases.
- Some test games had been seen in earlier experiments.
- The text features count words and do not understand the story.
- Suggestions are associations. Adding a tag does not improve a game.

## 17.2 Future improvements

1. Test on games released after the data was collected.
2. Collect store information as it was before launch.
3. Try sentence embeddings for the description.
4. Predict the review percentage with a range instead of a yes or no.
5. Add pre-launch signals such as wishlist counts, if available.

# Chapter 18. Conclusion and References

## 18.1 Conclusion

The project delivers a complete pipeline from raw data to a public application. After cleaning 130,100 rows to 30,149 games and excluding after-launch information, five algorithms were compared and tuned, three selection techniques and several engineered features were tested, and an explainable Logistic Regression was deployed with a test ROC-AUC of 0.765. The result is useful as an early, honest second opinion on a concept, with clear limits.

## 18.2 References

[1] Adaptive Explainable Ensemble with Uncertainty Based Routing for Pre-Launch Steam Game Reception Prediction. Research Square preprint. https://www.researchsquare.com/article/rs-11965210/v1

[2] Steam Game Success Predictor, bachelor's thesis repository. https://github.com/yemre345561/Steam-Game-Success-Predictor

[3] Cox, D. R. (1958). The regression analysis of binary sequences. Journal of the Royal Statistical Society, Series B, 20(2), 215-242.

[4] Quinlan, J. R. (1986). Induction of decision trees. Machine Learning, 1, 81-106.

[5] Breiman, L. (2001). Random forests. Machine Learning, 45, 5-32.

[6] Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. Annals of Statistics, 29(5), 1189-1232.

[7] McCallum, A. and Nigam, K. (1998). A comparison of event models for Naive Bayes text classification. AAAI Workshop on Learning for Text Categorization.

[8] Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. Journal of the Royal Statistical Society, Series B, 58(1), 267-288.

[9] Salton, G. and Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. Information Processing and Management, 24(5), 513-523.

[10] Lee, D. D. and Seung, H. S. (1999). Learning the parts of objects by non-negative matrix factorization. Nature, 401, 788-791.

[11] Pedregosa, F. and others (2011). Scikit-learn: machine learning in Python. Journal of Machine Learning Research, 12, 2825-2830.

[12] Kaufman, S., Rosset, S., Perlich, C. and Stitelman, O. (2012). Leakage in data mining: formulation, detection, and avoidance. ACM Transactions on Knowledge Discovery from Data, 6(4).

[13] 130K+ Steam Games: Prices, Tags, Reviews, CCU. Kaggle. https://www.kaggle.com/datasets/sibamsamanta07/130k-steam-games-prices-tags-reviews-ccu

[14] Fawcett, T. (2006). An introduction to ROC analysis. Pattern Recognition Letters, 27(8), 861-874.

[15] Davis, J. and Goadrich, M. (2006). The relationship between Precision-Recall and ROC curves. Proceedings of the 23rd International Conference on Machine Learning.

[16] Streamlit documentation: Manage your app. https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app
