# Clash Royale Matchup Predictor

Can you predict who wins a Clash Royale battle from the two decks alone? This team project for a machine learning course (CIS4930) builds features from about 56,600 scraped ladder battles stored in SQLite, then trains and tunes a range of classifiers to predict whether Player 1 wins. The honest answer: decks carry a real but small signal. Most classical models land a little above the majority-class rate, and the best ensembles reach about 61% accuracy.

[Open the notebook in Colab](https://colab.research.google.com/github/jordanprice040/CRmatchupPredictor/blob/main/CIS4930_Project.ipynb)

## What it does

1. **Data.** Loads `players`, `battles` and `cards` tables from a SQLite database (56,586 battles; each deck has exactly 8 cards). Draws (0.3%) are dropped.
2. **Exploration.** Winner distribution, most-played cards, deck elixir averages, elixir difference versus outcome, archetype mix.
3. **Features (270 columns).** One-hot card presence for each player, plus average elixir and elixir difference, rarity counts, spell and building counts, spell advantage, card overlap between decks, and evolution counts.
4. **Models.** Logistic regression (plain and polynomial), linear and RBF SVM, decision tree, random forest, KNN, AdaBoost, gradient boosting, XGBoost, Keras neural networks, and a stacked NN + XGBoost ensemble.
5. **Tuning.** Grid search (logistic regression, KNN on a subset), a manual 24-config random forest sweep scored on validation F1, a random forest depth complexity curve, and an XGBoost grid search.

## Results (from the saved notebook outputs)

Classical models use a stratified 80/20 split (11,279 test battles). Player 1 wins 54.7% of that test set, so a model that always predicts "Player 1" gets 54.7% accuracy and an F1 of about 0.71 for the Player 1 class. Read the numbers against that baseline.

| Model | Test accuracy | Test F1 | ROC-AUC |
|---|---|---|---|
| Logistic regression (grid-searched) | 0.545 | 0.691 | 0.519 |
| Decision tree | 0.541 | 0.611 | 0.538 |
| Random forest (tuned) | 0.562 | 0.623 | 0.573 |
| KNN (tuned, k=15, Manhattan) | 0.559 | 0.625 | 0.572 |
| RBF SVM | 0.562 | 0.589 | n/a |

The neural network, XGBoost and stacking experiments use a separate pipeline that doubles the data by swapping player positions, which balances the classes (baseline about 50%). They are not directly comparable to the table above.

| Model | Test accuracy | ROC-AUC |
|---|---|---|
| Keras NN (3 layers, dropout 0.3, early stopping) | 0.591 | 0.627 |
| XGBoost (grid-searched) | 0.612 | 0.656 |
| Stacking (NN + XGBoost, logistic regression meta-model) | 0.613 | 0.659 |

Takeaways recorded in the notebook: deeper random forests generalize best (validation F1 rises from 0.55 at depth 3 to about 0.62 with unlimited depth), F1 alone overstates the logistic regression model because it mostly predicts Player 1, and average elixir features rank among XGBoost's most important.

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, TensorFlow/Keras, matplotlib, seaborn, SQLite, Google Colab.

## How to run

The notebook was written for Google Colab. It expects the battle database at `/content/clash_royale.db` and mounts Google Drive. **The database is not included in this repo**, so you need your own copy with `players`, `battles` and `cards` tables in the same schema.

1. Open the notebook in Colab with the link above.
2. Upload `clash_royale.db` to `/content/` (or change `path` in the connection cell).
3. Run all cells. The full random forest grid search and the neural network grid are slow (the notebook notes 15 to 40+ minutes); smaller tuning subsets are used where noted.

## My role

Team project. I built and tuned the random forest, KNN, decision tree and AdaBoost models and compared them on validation F1.
