# NYC Taxi Trip Duration – MLOps Project

##  Project Overview

This project focuses on the **productionalization of a machine learning model**
for predicting **NYC taxi trip duration**.  
It is part of a **MLOps hands-on project**, where an experimental notebook is
converted into a **modular, reproducible, and production-ready ML pipeline**.

The model is based on **Ridge Regression** and follows best practices in:
- environment management
- configuration handling
- feature engineering
- model serialization
- inference validation

---

## 🧱 Project Structure

nyc-taxi-mlops/
│
├── config/
│ └── config.yaml # Configuration file (paths, features, model params)
│
├── data/
│ └── train.csv # Training dataset
│
├── models/
│ └── ridge_model.pkl # Serialized trained model
│
├── src/
│ ├── data_preprocessing.py # Feature engineering & preprocessing
│ ├── train.py # Training pipeline
│ └── predict.py # Inference script
│
├── nyc_taxi_step_5_6.ipynb # Original notebook (reference)
├── requirements.txt
└── README.md



---

## ⚙️ Environment Setup

This project uses **Anaconda** for environment management.

```bash
conda create -n nyc-mlops python=3.11 -y
conda activate nyc-mlops
pip install -r requirements.txt


📊 Data

The dataset is exported from the original notebook (step 5.6)

Stored locally as a CSV file

Loaded using a configurable path from config.yaml

Target variable:

trip_duration

🧠 Feature Engineering

Feature engineering is implemented in data_preprocessing.py, including:

Datetime parsing

Extraction of:

weekday

month

hour

Computation of:

log_distance_haversine

This ensures full reproducibility outside the notebook environment.

🚀 Model Training

To train and serialize the model:

python src/train.py


Output:

A trained Ridge Regression model saved as:

models/ridge_model.pkl

🔮 Inference

To validate inference using the serialized model:

python src/predict.py


Example output:

⏱️ Predicted trip duration: [1012.25]


This confirms that:

the model is correctly loaded from disk

preprocessing and inference work end-to-end

🎯 MLOps Concepts Covered

From notebook to modular ML code

Configuration-driven pipelines

Feature engineering in production

Model persistence

Reproducible training & inference

👤 Author

Project developed as part of an MLOps course
by Djamila TOURE

✅ Status

✔️ Training pipeline implemented
✔️ Model serialized
✔️ Inference validated
✔️ Step #1 completed