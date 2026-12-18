# Predicting NBA Home Wins Before Tip-Off

**Final project: predictive modeling** · Author: _[your name]_ · Course: Data Bootcamp, Fall 2026

> **Question:** Using only information available before a game starts, can we predict whether the home team wins an NBA regular-season game, and how much do complex models add over a simple team-strength rating?
>
> **Short answer:** Yes, about **64.7%** of the time on six unseen seasons (versus 56.6% for always picking the home team). But almost all of the signal comes from a single Elo rating; flexible models and extra box-score features add little.

---

## Repository structure

```
├── README.md                  <- this write-up (the paper)
├── requirements.txt
├── data/
│   ├── raw/                   <- game.csv, line_score.csv, other_stats.csv, team.csv
│   └── processed/             <- (optional) output of `python -m src.features`
├── notebooks/
│   ├── 01_eda.ipynb           <- exploratory data analysis
│   └── 02_modeling.ipynb      <- features, models, evaluation, error analysis
├── src/
│   ├── features.py            <- loading, data fixes, Elo, rolling pre-game features
│   └── modeling.py            <- time split, pipelines, metrics, lift/gain, bootstrap
└── figures/                   <- all figures used below
```

Code lives in `src/`; the analysis and narrative live in the notebooks, which import from `src/`.

**To reproduce:** `pip install -r requirements.txt`, then open the notebooks in order and choose *Restart & Run All* (about 1 minute for the EDA, a few minutes for modeling). Run them from the `notebooks/` folder.

---

## 1. Introduction

Two teams play in an NBA game, around 59% of games are won by the home team. The task of this project is to predict whether or not the home team will win `home_win` for every game in the regular season from 2000-01 to 2022-23, featuring 26,335 games, using information only prior to tip-off.

Two design decisions matter more than the choice of algorithm:

1. **No future information**- All features are based on past team information: rolling averages are shifted by one game and Elo scores are stored prior to being updated. Therefore, a game’s box score does not influence predictions for that game.

2. **Sequential division**- Models are trained on 2000-01 to 2013-14 seasons, then optimised from 2014-15 to 2016/-7 seasons with one set of models being assessed for 2017/18 to 2022/23 seasons. With a random division models could use information from games occurring after those on which they are assessed, which is not allowed here.


**Summary of findings**

| | Test accuracy | ROC-AUC | Log loss |
|---|---|---|---|
| Always predict home win | 56.6% | 0.500 | n/a |
| Elo rating only (1 feature) | 64.1% | 0.687 | 0.633 |
| **Logistic regression (20 features)** | **64.7%** | **0.690** | **0.630** |
| Gradient boosting | 64.6% | 0.690 | 0.631 |
| KNN (weakest) | 63.4% | 0.679 | 0.637 |

- A single Elo score comes close to achieving good results, the best model only improves on this by up to around 1 point (95% bootstrapped interval for improvement: +0.04 to +1.1).
- More complex models (bagging, random forest, AdaBoost and gradient boosting) did not outperform logistic regression.
- Additional variables from `other_stats.csv` (shots from the paint, fast breaks and second chance points) made no contribution.
There was a genuine issue in the data: home and away were labelled incorrectly in `line_score.csv`, which was corrected and fixed.


## 2. Data description

**Source:** Kaggle dataset **"NBA Database"** (official NBA statistics compiled into CSV/SQLite files). _[Add the dataset URL and author here before submitting.]_ Four files are used:

| File | One row = | Used for |
|---|---|---|
| `game.csv` | one game, home and away stats side by side | outcome and box-score features |
| `line_score.csv` | one game | points per quarter / overtime (EDA only) |
| `other_stats.csv` | one game | paint, fast-break, second-chance points |
| `team.csv` | one franchise | team names and IDs |

**Unit of observation:** one regular-season game.

**Preparation decisions**

- **Regular season only, 1996-97 onward.** Box-score detail is empty before 1980, about 29% missing from 1980 to 1995, and complete from 1996-97 on. The first four seasons only warm up Elo and rolling averages; modeling starts in 2000-01.
- **Missing season:** 2012-13 is absent from the data. Rolling features continue across the gap.
- **Data-quality issue found:** in about **47% of games**, `line_score.csv` lists the home and away teams opposite to `game.csv` (scores are identical once sides are matched). We match on `team_id` and treat `game.csv` as the source of truth. 40 duplicated game IDs in `line_score.csv` are dropped.
- **Coverage:** `other_stats.csv` covers about 84% of games; missing values are median-imputed inside each model pipeline.

**Key EDA findings** (full detail in `notebooks/01_eda.ipynb`)

![Home win rate by season](figures/fig1_home_win_rate_by_season.png)

1. Home teams win **59.0%** of games, but the edge fell from 59.6% (before 2019-20) to **55.5%** afterward, with a low of 54.4% in 2020-21 and 2021-22.
2. Team strength is the dominant signal: home win rate rises from **31.6%** (home Elo 150+ points below) to **83.7%** (150+ above).

![Elo and form vs win rate](figures/fig2_elo_and_form_vs_win_rate.png)

3. Back-to-back games matter: home teams win 52.6% when they are on one, versus 63.5% when the visitor is (57.9% when neither is). Visitors play on consecutive nights about twice as often as hosts.
4. Elo, season record, last-10 record and last-10 scoring margin overlap heavily (correlations 0.71 to 0.89).

## 3. Models and methods

**Features** (all *home minus away* unless noted): pre-game Elo difference (margin-of-victory adjusted, 100-point home bonus, 75% carry-over between seasons); season-to-date win percentage; last-10-game win percentage, scoring margin, points for and against, FG%, 3P%, FT%, rebounds, assists, turnovers, steals, blocks; rest days and back-to-back flags for each team; games played this season. That is 20 core features, plus 3 extended features from `other_stats.csv` tested separately.

**Models** (all from the course): majority-class baseline, Elo-only logistic regression, logistic regression, K-nearest neighbors, decision tree, bagging, random forest, AdaBoost, gradient boosting. Each is wrapped in a scikit-learn `Pipeline` (median imputation, scaling where relevant).

**Tuning:** one or two hyper-parameters per family, chosen by **validation log loss** (a proper scoring rule suited to probability forecasts of a roughly 58/42 outcome). Selected models were refit on train + validation and scored **once** on the test seasons.

**Metrics:** accuracy, ROC-AUC, log loss, Brier score, and cumulative gain / lift at 20% (as in the churn lab), plus calibration curves, a paired bootstrap for model differences, permutation importance, and error analysis by season and by confidence.

| Split | Seasons | Games | Home win rate |
|---|---|---|---|
| Train | 2000-01 to 2013-14 | 15,586 | 60.0% |
| Validation | 2014-15 to 2016-17 | 3,690 | 58.2% |
| Test | 2017-18 to 2022-23 | 7,059 | 56.6% |

## 4. Results and interpretation

**Test-set performance (2017-18 to 2022-23)**

| Model | Accuracy | ROC-AUC | Log loss | Lift @20% |
|---|---|---|---|---|
| Logistic regression | **0.647** | **0.690** | **0.630** | 1.39 |
| Gradient boosting | 0.646 | 0.690 | 0.631 | 1.39 |
| AdaBoost | 0.643 | 0.688 | 0.632 | 1.38 |
| Elo only | 0.641 | 0.687 | 0.633 | 1.38 |
| Random forest | 0.641 | 0.686 | 0.633 | 1.40 |
| Bagging | 0.642 | 0.688 | 0.634 | 1.38 |
| Decision tree | 0.642 | 0.681 | 0.636 | 1.37 |
| KNN | 0.634 | 0.679 | 0.637 | 1.38 |
| *Always predict home* | *0.566* | | | |

![ROC and gain](figures/fig6_roc_and_gain.png)

**Interpretation**

- **Every model clearly beats the baseline** (by 7 to 8 points), but the models are nearly indistinguishable from each other. A single test accuracy has a standard error of about 0.56 points, so most gaps in the table are within noise. Logistic regression's edge over Elo alone is borderline (accuracy +0.04 to +1.1 points, AUC +0.0001 to +0.006).
- **Complexity did not help, and sometimes hurt.** On validation, a KNN with k=15 and depth-10 trees and bagging overfit by 6 or more accuracy points; well-regularized versions fell back to the same ~67% as logistic regression. Elo alone beat six of the seven tuned families on validation log loss.
- **One feature dominates.** In logistic regression, `elo_diff` has a standardized coefficient of 0.72, about five times the next largest. In gradient boosting, shuffling `elo_diff` raises test log loss by 0.076 versus about 0.001 for anything else. A depth-3 decision tree splits only on `elo_diff` (predicting a home win when the home team's Elo is within about 70 points of the visitor's). The negative coefficient on last-10 win percentage reflects multicollinearity with Elo and margin, not a harmful effect.
- **Rest effects match the EDA but are small:** away team on a back-to-back raises the home win probability, home team on a back-to-back lowers it.
- **Extra `other_stats` features added nothing** (accuracy 64.68% to 64.67%).
- **Probabilities are reasonably calibrated but slightly overconfident about home wins** (for example, predictions near 0.63 came true 56% of the time), consistent with the shrinking home advantage.
- **Confidence is informative:** predictions with 80%+ confidence are right 81.6% of the time (n=1,014); those under 60% are right 55.6% (n=2,265).

![Error analysis](figures/fig9_error_analysis.png)

- **Why test accuracy (64.7%) is below validation (about 67%):** this is a harder period, not overfitting. The Elo-only model drops by the same amount, the home win rate fell, and accuracy was lowest (62.7%) in 2020-21 when the home edge nearly vanished (54.4%) while the model still expected about 59%.
- **Away wins are mostly missed:** recall is 80.3% for home wins but only 44.4% for away wins.

## 5. Conclusion and next steps

**Conclusion.** Pre-game information supports a modest but real prediction advantage in the NBA: about 64% to 65% accuracy against 56.6% for the naive rule. The ceiling appears to be set by the information in the features (and the inherent randomness of single games), not by the algorithm; a well-built Elo rating captures nearly everything the more elaborate models find.

**Limitations**

- Elo parameters (K=20, 100-point home bonus, 75% carry-over) were set by convention and not tuned.
- No player-level data (injuries, lineups, rest of stars).
- A single chronological split; 2012-13 is missing and `other_stats` is incomplete.
- Home advantage drifts over time, so older training data is imperfect for recent games.
- Results are associations, not causal claims.

**Next steps**

1. Add injury and lineup availability, the most likely source of real improvement.
2. Tune Elo parameters on the validation seasons and add a time-varying home-advantage term.
3. Use rolling-origin (season-by-season) cross-validation to confirm results do not depend on one split.
4. Predict the **margin of victory** with regression and convert it to a win probability.
5. Compare against an external benchmark such as published betting lines to see how much room remains.

---

### Notes on rigor

- Hyper-parameters were chosen on validation seasons only; the test seasons were used for final scoring and analysis, and models were not re-tuned after viewing test results.
- Random seeds are fixed (`SEED = 42`), so rerunning the notebooks reproduces the reported numbers.
- Raw data are included for reproducibility (about 33 MB). Check the Kaggle dataset's license before making a repository public.
