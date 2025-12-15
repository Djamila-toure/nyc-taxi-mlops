import joblib
import pandas as pd

def predict():
    model = joblib.load("models/ridge_model.pkl")

    sample = pd.DataFrame([{
        "vendor_id": 1,
        "store_and_fwd_flag": "N",
        "weekday": 2,
        "month": 5,
        "hour": 14,
        "passenger_count": 1,
        "pickup_longitude": -73.98,
        "pickup_latitude": 40.75,
        "dropoff_longitude": -73.99,
        "dropoff_latitude": 40.76,
        "log_distance_haversine": 1.2
    }])

    prediction = model.predict(sample)
    print("⏱️ Predicted trip duration:", prediction)

if __name__ == "__main__":
    predict()
