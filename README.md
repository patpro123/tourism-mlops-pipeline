# Visit with Us - Wellness Tourism Package MLOps Pipeline

Predicts whether a customer will purchase the Wellness Tourism Package.

```
tourism_project/
  data/tourism.csv                  # dataset (registered + validated by the pipeline)
  model_building/data_register.py   # schema validation + summary
  model_building/prep.py            # cleaning + train/test split
  model_building/train.py           # XGBoost tuning, MLflow tracking, saves best model
  deployment/app.py                 # Streamlit app
  deployment/best_model.joblib      # committed by the pipeline
  deployment/requirements.txt       # Streamlit Community Cloud dependencies
  requirements.txt                  # pipeline dependencies
.github/workflows/pipeline.yml      # GitHub Actions: register -> prep -> train -> commit model
```
