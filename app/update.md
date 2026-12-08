**Goal:** estimate, before launch, whether a game concept is likely to be well received on Steam (at least 80% positive reviews, among games with 50 or more reviews).

**Latest: 8 December 2026**

Random Forest was also tested with the description words. Cross-validation ROC-AUC was **0.7493**, against 0.7546 without them and 0.7547 for Logistic Regression. Its training score reached 0.9815, so it overfits heavily. Its settings were not retuned for the words. **The model is unchanged.**

**7 December 2026**

We tried to improve the model further. All scores below are cross-validation ROC-AUC on the training data; the test set was not used.

| What we tried | Without | With | Kept? |
|---|---|---|---|
| Similar games' playtime (Logistic Regression) | 0.7547 | 0.7549 | No |
| Similar games' playtime (Gradient Boosting) | 0.7581 | 0.7581 | No |
| Five extra store details (Logistic Regression) | 0.7547 | 0.7548 | No |

- **Gradient Boosting on the newer inputs:** 0.751 with the description words and 0.758 without, against 0.755 for Logistic Regression. Not enough of a gain to give up explainable scores, so **the model is unchanged**.
- **A public notebook on the same dataset** reports ROC-AUC up to 0.907, but it predicts a different thing (whether a game gets 100 or more reviews), and that best score uses tags added after launch. It cannot be compared with ours.
- **Correction:** the final model's training score is 0.817, not 0.831. The higher figure let a training game count itself among its similar games. Validation and test scores are unaffected.

**The project so far**

- **Data:** cleaned 130,100 raw rows down to 30,149 games and explored them.
- **Models:** compared five algorithms, with default and tuned settings. Logistic Regression was chosen because its scores can be explained.
- **Feature selection:** tried chi-square, L1 and random forest importance. No smaller set improved Logistic Regression.
- **Feature engineering:** added how similar games were received and words from the game description. Price bands, counts and similar games' player numbers did not help.
- **App:** now takes a short description, shows strengths, risks and suggestions, and has a random concept button for testing.

**Result (test set, Logistic Regression)**

| Measure | First version | Final |
|---|---|---|
| ROC-AUC | 0.745 | 0.765 |
| Accuracy | 68.1% | 69.8% |
| F1 | 0.717 | 0.731 |

**Limitations:** accuracy is moderate; the final model overfits more than the first; some inputs (such as tags) can change after launch; results show patterns, not causes.

**Next:** finish running the notebooks, then the technical report, user manual and presentation.
