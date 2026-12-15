# NYC Taxi Trip Duration – from notebook to ML pipeline

Course project (MLOps): an experimental notebook is turned into a modular,
configuration-driven pipeline that trains a **Ridge regression** model to predict
the duration of a New York taxi trip, saves it to disk and reloads it for inference.

> Scope: this repository covers the *productionalisation* of one model
> (structure, configuration, feature engineering, serialisation, inference check).
> No evaluation metrics are reported here, and there is no deployment or monitoring.

## Pipeline

| Step | File | What it does |
|------|------|--------------|
| Configuration | `config/config.yaml` | Data path, target, categorical / numerical features, Ridge `alpha`, model output path |
| Preprocessing | `src/data_preprocessing.py` | Parses pickup datetime, builds `weekday`, `month`, `hour` and `log_distance_haversine`; builds a `ColumnTransformer` (one-hot encoding + standard scaling) |
| Training | `src/train.py` | Fits a scikit-learn `Pipeline` (preprocessing + Ridge) and saves it with `joblib` |
| Inference | `src/predict.py` | Loads the saved model and predicts the duration of one example trip |
| Reference | `nyc_taxi_step_5_6.ipynb` | Original exploratory notebook |

## Repository structure

```
nyc-taxi-mlops/
├── config/config.yaml
├── src/
│   ├── data_preprocessing.py
│   ├── train.py
│   └── predict.py
├── nyc_taxi_step_5_6.ipynb
├── requirements.txt
└── README.md
```

`data/` and `models/` are created locally and are not versioned (see `.gitignore`).

## Getting started

```bash
conda create -n nyc-mlops python=3.11 -y
conda activate nyc-mlops
pip install -r requirements.txt
```

1. Put the training file at `data/train.csv` (path set in `config/config.yaml`).
   It must contain the columns listed in the config, plus `pickup_datetime` and the
   target `trip_duration`. The dataset is not included in this repository.
2. Train and save the model (run from the project root):
   ```bash
   python src/train.py     # writes models/ridge_model.pkl
   ```
3. Check inference on an example trip:
   ```bash
   python src/predict.py
   ```

## What this project demonstrates

- Moving from notebook code to importable, reusable modules
- Configuration-driven pipelines (no hard-coded paths or parameters)
- Feature engineering that is identical at training and inference time
- Model persistence and reload with `joblib`

## Possible next steps

- Hold-out evaluation (MAE / RMSE) logged at training time
- Unit tests for the preprocessing functions
- Experiment tracking (e.g. MLflow) and a prediction API

## Author

Djamila Touré – project developed as part of an MLOps course.
