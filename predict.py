from pathlib import Path

import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "kmeans_model.pkl"

DEFAULT_FEATURES = [
    "BALANCE",
    "PURCHASES",
    "CASH_ADVANCE",
    "CREDIT_LIMIT",
    "PAYMENTS",
    "MINIMUM_PAYMENTS",
    "PURCHASES_FREQUENCY",
    "PRC_FULL_PAYMENT",
    "TENURE",
]


def load_artifacts():
    if not MODEL_PATH.exists():
        print("Сначала запустите train_model.py")
        return None

    try:
        model_data = joblib.load(MODEL_PATH)
    except Exception:
        print("Сначала запустите train_model.py")
        return None

    required_keys = {"model", "scaler", "features", "segment_names"}
    if not required_keys.issubset(model_data):
        print("Ошибка: файл модели поврежден или имеет неверный формат.")
        return None

    return model_data


def get_numeric_input(feature_name):
    while True:
        user_input = input(f"{feature_name}: ").strip()
        try:
            return float(user_input)
        except ValueError:
            print("Введите числовое значение.")


def collect_user_data(features):
    values = []
    for feature in features:
        values.append(get_numeric_input(feature))

    return pd.DataFrame([values], columns=features)


def main():
    try:
        model_data = load_artifacts()
        if model_data is None:
            return

        model = model_data["model"]
        scaler = model_data["scaler"]
        features = model_data.get("features", DEFAULT_FEATURES)
        segment_names = model_data["segment_names"]

        data = collect_user_data(features)
        x_scaled = scaler.transform(data)
        cluster = int(model.predict(x_scaled)[0])

        if 0 <= cluster < len(segment_names):
            segment = segment_names[cluster]
        else:
            segment = "Unknown"

        print("------------------------")
        print(f"Cluster: {cluster}")
        print(f"Segment: {segment}")
        print("------------------------")
    except KeyboardInterrupt:
        print("\nПрограмма остановлена пользователем.")
    except EOFError:
        print("\nВвод был прерван.")
    except Exception as error:
        print(f"Ошибка: {error}")


if __name__ == "__main__":
    main()
