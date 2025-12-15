import joblib
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from data_preprocessing import load_data, load_config, build_preprocessor

def train():
    config = load_config()

    df = load_data(config["data"]["path"])
    X = df.drop(columns=[config["data"]["target"]])
    y = df[config["data"]["target"]]

    preprocessor = build_preprocessor(config)

    model = Pipeline(
        steps=[
            ("preprocessing", preprocessor),
            ("regressor", Ridge(alpha=config["model"]["alpha"]))
        ]
    )

    model.fit(X, y)

    joblib.dump(model, config["model"]["output_path"])
    print(" Model trained and saved")

if __name__ == "__main__":
    train()
