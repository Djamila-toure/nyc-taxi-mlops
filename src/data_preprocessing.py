import os
import pandas as pd
import numpy as np
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_config():
    # Chemin absolu vers la racine du projet
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_path = os.path.join(root_dir, "config", "config.yaml")

    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def haversine_distance(lat1, lon1, lat2, lon2):
    R = 6371  # Rayon de la Terre en km
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def load_data(path):
    df = pd.read_csv(path)

    # Datetime parsing
    df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"])

    # Feature engineering (comme dans le notebook)
    df["weekday"] = df["pickup_datetime"].dt.weekday
    df["month"] = df["pickup_datetime"].dt.month
    df["hour"] = df["pickup_datetime"].dt.hour

    # Distance feature
    df["log_distance_haversine"] = np.log1p(
        haversine_distance(
            df["pickup_latitude"],
            df["pickup_longitude"],
            df["dropoff_latitude"],
            df["dropoff_longitude"],
        )
    )

    return df


def build_preprocessor(config):
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"),
             config["features"]["categorical"]),
            ("num", StandardScaler(),
             config["features"]["numerical"]),
        ]
    )
