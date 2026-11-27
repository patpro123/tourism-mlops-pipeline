"""Model training: tune XGBoost with GridSearchCV, track with MLflow, save best model."""
import json
import os

import joblib
import mlflow
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, classification_report, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

MODEL_PATH = "tourism_project/deployment/best_model.joblib"
METRICS_PATH = "tourism_project/deployment/metrics.json"

# --- load the splits (workflow artifact) -------------------------------------
Xtrain, Xtest = pd.read_csv("Xtrain.csv"), pd.read_csv("Xtest.csv")
ytrain, ytest = pd.read_csv("ytrain.csv").squeeze("columns"), pd.read_csv("ytest.csv").squeeze("columns")

numeric = ["Age", "CityTier", "DurationOfPitch", "NumberOfPersonVisiting", "NumberOfFollowups", "PreferredPropertyStar",
           "NumberOfTrips", "Passport", "PitchSatisfactionScore", "OwnCar", "NumberOfChildrenVisiting", "MonthlyIncome"]
categorical = ["TypeofContact", "Occupation", "Gender", "ProductPitched", "MaritalStatus", "Designation"]

preprocess = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), numeric),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore"))]), categorical),
])

# class imbalance: weight positives by (negatives / positives)
spw = float((ytrain == 0).sum() / (ytrain == 1).sum())
model = Pipeline([
    ("prep", preprocess),
    ("clf", XGBClassifier(scale_pos_weight=spw, eval_metric="logloss", random_state=42, n_jobs=-1)),
])

param_grid = {
    "clf__n_estimators": [150, 300],
    "clf__max_depth": [3, 5, 7],
    "clf__learning_rate": [0.05, 0.1],
    "clf__subsample": [0.8, 1.0],
    "clf__colsample_bytree": [0.8, 1.0],
}

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("tourism-wellness-package")

with mlflow.start_run(run_name="xgboost-gridsearch") as parent:
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    grid = GridSearchCV(model, param_grid, scoring="f1", cv=cv, n_jobs=-1, verbose=1)
    grid.fit(Xtrain, ytrain)

    # log every tuned parameter combination as a nested run
    res = grid.cv_results_
    for i, params in enumerate(res["params"]):
        with mlflow.start_run(run_name=f"trial-{i}", nested=True):
            mlflow.log_params({k.replace("clf__", ""): v for k, v in params.items()})
            mlflow.log_metric("cv_mean_f1", res["mean_test_score"][i])
            mlflow.log_metric("cv_std_f1", res["std_test_score"][i])

    best = grid.best_estimator_
    mlflow.log_params({"best_" + k.replace("clf__", ""): v for k, v in grid.best_params_.items()})
    mlflow.log_param("scale_pos_weight", round(spw, 3))
    mlflow.log_metric("best_cv_f1", grid.best_score_)

    # --- evaluate -------------------------------------------------------------
    metrics = {}
    for name, X, y in [("train", Xtrain, ytrain), ("test", Xtest, ytest)]:
        pred, proba = best.predict(X), best.predict_proba(X)[:, 1]
        metrics.update({
            f"{name}_accuracy": accuracy_score(y, pred), f"{name}_precision": precision_score(y, pred),
            f"{name}_recall": recall_score(y, pred), f"{name}_f1": f1_score(y, pred),
            f"{name}_roc_auc": roc_auc_score(y, proba),
        })
    mlflow.log_metrics(metrics)

    print("Best params:", grid.best_params_)
    print("Best CV F1 :", round(grid.best_score_, 4))
    print("\nMetrics:\n" + json.dumps({k: round(v, 4) for k, v in metrics.items()}, indent=2))
    print("\nTest classification report:\n", classification_report(ytest, best.predict(Xtest)))

    # --- save the best model --------------------------------------------------
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(best, MODEL_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump({**{k: round(v, 4) for k, v in metrics.items()}, "best_params": grid.best_params_}, f, indent=2)
    mlflow.log_artifact(MODEL_PATH)
    mlflow.log_artifact(METRICS_PATH)
    print(f"Model saved to {MODEL_PATH} | MLflow run id: {parent.info.run_id}")
