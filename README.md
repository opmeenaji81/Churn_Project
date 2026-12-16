# Customer Churn Prediction

End-to-end machine-learning project that predicts whether a bank customer will leave (`Exited = 1`), from exploratory analysis through model selection to a Streamlit application.

# Live Link: https://deployedchurn.streamlit.app/

## Results

The champion model is a **Stacking Ensemble**, selected on cross-validated ROC-AUC. Metrics below are on a held-out test set of 2,000 customers, using the tuned decision threshold of 0.347.

| Metric | Value |
|---|---|
| ROC-AUC | 0.869 |
| PR-AUC | 0.717 |
| Recall | 0.629 |
| Precision | 0.653 |
| F1 | 0.641 |
| Accuracy | 0.857 |

Top of the leaderboard (full table in `model_comparison.csv`):

| Rank | Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|---|
| 1 | Stacking Ensemble | 0.8641 | 0.8694 | 0.7169 |
| 2 | Gradient Boosting | 0.8640 | 0.8702 | 0.7186 |
| 3 | Gradient Boosting (tuned) | 0.8633 | 0.8698 | 0.7173 |
| 4 | HistGradientBoosting (tuned) | 0.8615 | 0.8677 | 0.7119 |
| 5 | Random Forest (tuned) | 0.8599 | 0.8645 | 0.6962 |
| 6 | Soft Voting Ensemble | 0.8587 | 0.8673 | 0.7031 |

Differences between the top models are smaller than the cross-validation standard deviation (about 0.01) and should not be over-interpreted.

## Project Structure

| File | Purpose |
|---|---|
| `Churn_Modelling.csv` | Raw dataset (10,000 customers, 20% churn) |
| `churn_eda.ipynb` | Exploratory data analysis |
| `Churn_Model.ipynb` | Model development: benchmarking, tuning, ensembles, evaluation, export |
| `Prediction.ipynb` | Inference on single customers and batches |
| `app.py` | Streamlit application |
| `train_model.py` | Rebuilds the selected model from the raw data; used by the app as a fallback |
| `requirements.txt` | Dependencies needed to run the app |
| `requirements-dev.txt` | Additional dependencies for the notebooks |
| `churn_pipeline.pkl` | Fitted preprocessing and model pipeline (generated) |
| `model_metadata.json` | Selected model, decision threshold, metrics, library version (generated) |
| `model_comparison.csv` | Leaderboard of all evaluated models (generated) |
| `feature_importance.csv` | Permutation importance of the input features (generated) |

The four generated files are produced by `Churn_Model.ipynb`; the app and `Prediction.ipynb` only read them.

## Quick Start

```bash
pip install -r requirements.txt          # app only
pip install -r requirements-dev.txt      # app and notebooks
streamlit run app.py
```

Run the commands from the project folder so that the app can find the generated files.

## Retraining

Run all cells of `Churn_Model.ipynb`. This regenerates every generated file listed above. A full run takes roughly 8 minutes on a single CPU core and much less on several cores; lower `TUNING_ITERATIONS` in the configuration cell for a faster run.

Pickled models are not guaranteed to load across scikit-learn versions. If `churn_pipeline.pkl` cannot be loaded, the app automatically re-fits the selected model from `Churn_Modelling.csv` using `train_model.py` (about 20 seconds on first start) and tells the user. To regenerate the file for your own environment, run `python train_model.py`.

## Methodology

- **Data.** All 10,000 records are used. Identifier columns (`RowNumber`, `CustomerId`, `Surname`) are dropped. Customers with four products are retained, since all 60 of them churned.
- **Validation.** Stratified 80/20 split; model comparison uses 5-fold stratified cross-validation on the training set. The test set is used once for reporting.
- **Preprocessing.** `StandardScaler` for numeric features and `OneHotEncoder` for `Geography` and `Gender`, fitted inside each fold through a single scikit-learn `Pipeline` to prevent leakage.
- **Imbalance.** Class weighting where supported, ROC-AUC and PR-AUC for model selection, and an F1-optimised decision threshold derived from out-of-fold predictions.
- **Reproducibility.** A fixed random seed (42) is used for the split, cross-validation folds, models and search.

### Algorithms Compared

| Family | Models |
|---|---|
| Linear / probabilistic / instance-based | Logistic Regression, Gaussian Naive Bayes, K-Nearest Neighbors, Support Vector Machine |
| Trees | Decision Tree (unpruned and pruned) |
| Bagging | Bagging, Random Forest, Extra Trees |
| Boosting | AdaBoost, Gradient Boosting, HistGradientBoosting |
| Neural network | MLP |
| Tuned (randomised search) | Random Forest, Gradient Boosting, HistGradientBoosting |
| Ensembles | Soft Voting, Stacking |
| Optional | XGBoost and LightGBM (baseline and tuned) |

XGBoost and LightGBM are included in the notebook but are optional: they are used automatically when installed and skipped otherwise. The saved leaderboard was produced without them.

## Application

The Streamlit app loads the saved pipeline once, applies the tuned decision threshold, and reports the churn probability and a risk tier (High at or above the threshold, Medium at or above half of it, Low otherwise). A *Model Insights* tab shows the algorithm leaderboard and feature importance.

## Deployment (Streamlit Community Cloud)

Commit these files to the repository root: `app.py`, `train_model.py`, `requirements.txt`, `Churn_Modelling.csv`, `model_metadata.json`, `model_comparison.csv`, `feature_importance.csv` and `churn_pipeline.pkl`. Set `app.py` as the main file.

## Troubleshooting

| Symptom | Fix |
|---|---|
| "Required file not found" | Place `model_metadata.json` and either `churn_pipeline.pkl` or `Churn_Modelling.csv` next to `app.py`. |
| Notice that the model was re-fitted | Expected when the scikit-learn version differs; no action needed. Run `python train_model.py` to remove the notice. |
| `ModuleNotFoundError` for `xgboost` or `lightgbm` | Optional packages: ignore, or `pip install xgboost lightgbm`. |
