**Goal:** estimate, before launch, whether a game concept is likely to be well received on Steam (at least 80% positive reviews, among games with 50 or more reviews).

**Work done**
- **Data:** cleaned 130,100 raw rows down to 30,149 games and explored them.
- **Models:** compared five algorithms, with default and tuned settings. Logistic Regression was chosen because its scores can be explained.
- **Feature selection:** tried chi-square, L1 and random forest importance. No smaller set improved Logistic Regression.
- **Feature engineering:** added how similar games were received and words from the game description. Price bands, counts, similar games' player numbers and playtime, and five extra store details did not help.
- **Second check:** Gradient Boosting was tried again on the newer inputs. It did not clearly beat Logistic Regression, so the model is unchanged.
- **App:** now takes a short description, shows strengths, risks and suggestions, and has a random concept button for testing.

**Result (test set, Logistic Regression)**

| Measure | First version | Final |
|---|---|---|
| ROC-AUC | 0.745 | 0.765 |
| Accuracy | 68.1% | 69.8% |
| F1 | 0.717 | 0.731 |

**Limitations:** accuracy is moderate; the final model overfits more than the first; some inputs (such as tags) can change after launch; results show patterns, not causes.

**Next:** update the notebooks, then the technical report, user manual and presentation.
