# Titanic Survival Prediction

End-to-end Kaggle Titanic survival prediction pipeline built with `scikit-learn` and `XGBoost`, covering exploratory data analysis (EDA), custom feature engineering, 5-fold cross-validation, hyperparameter tuning, model comparison, and Kaggle submission generation.

## Final Results

- **Final selected model:** Logistic Regression (`C=2.0`, L2 regularization) with feature engineering and `StandardScaler`
- **5-fold CV accuracy:** `0.8238` (up from `0.7901` baseline 5-fold CV and `0.8045` validation accuracy)
- **Kaggle Public Leaderboard score:** `0.77272`

## Model Comparison

| Model / Stage | Validation / 5-Fold CV | Kaggle Public LB | Notes |
| --- | --- | --- | --- |
| Baseline Logistic Regression | `0.8045` val / `0.7901` CV | — | Median `Age`, most-frequent `Embarked`, `OneHotEncoder`, `StandardScaler` |
| Feature-Engineered Logistic Regression | `0.8227` CV | — | Adds `TitanicFeatureEngineer` + `ColumnTransformer` |
| Feature-Engineered Random Forest | `0.8249` CV | — | `n_estimators=300`, `max_depth=6`, `min_samples_leaf=2` |
| Tuned Logistic Regression (`C=2.0`) | `0.8238` CV | `0.77272` | Selected for final `submission.csv` |
| XGBoost | `0.8272` CV | `0.75598` | Higher CV, lower LB generalization on 891 training rows |

## Feature Engineering & Pipeline

`TitanicFeatureEngineer` (inside a `scikit-learn` `Pipeline` + `ColumnTransformer`) performs:
- Extracts `Title` from `Name` and normalizes honorifics (`Mlle`/`Ms` -> `Miss`, `Mme` -> `Mrs`, rare titles -> `Rare`)
- Imputes missing `Age` using the median age grouped by `Title`
- Creates `FamilySize` (`SibSp + Parch + 1`) and `IsAlone`
- Applies median imputation + `StandardScaler` to numeric features (`Age`, `SibSp`, `Parch`, `Fare`, `FamilySize`, `IsAlone`) and most-frequent imputation + `OneHotEncoder` to categorical features (`Sex`, `Embarked`, `Pclass`, `Title`)

## Repository Structure

- `titanic_bb.ipynb` — Main Colab/Jupyter notebook with EDA, pipeline, tuning, XGBoost comparison, and conclusions
- `submission.csv` — Final tuned Logistic Regression predictions (418 rows, 0 nulls)
- `README.md` — Project overview and results

## Setup & Usage

1. Place Kaggle's `train.csv` (891 rows, 12 columns) and `test.csv` (418 rows, 11 columns) in the working directory.
2. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn xgboost
