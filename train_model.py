from pathlib import Path

import joblib
import matplotlib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "CC GENERAL.csv"
MODEL_PATH = BASE_DIR / "model" / "kmeans_model.pkl"
PLOT_PATH = BASE_DIR / "static" / "clusters.png"

features = [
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

segment_names = [
    "Low Activity",
    "Regular Customer",
    "Cash User",
    "Active Spender",
    "VIP Client",
]


def load_and_prepare_data():
    df = pd.read_csv(DATA_PATH)

    if "CUST_ID" in df.columns:
        df = df.drop(columns=["CUST_ID"])

    missing_features = [column for column in features if column not in df.columns]
    if missing_features:
        raise ValueError(f"Missing required columns: {missing_features}")

    selected_data = df[features].copy()
    selected_data = selected_data.apply(pd.to_numeric, errors="coerce")
    selected_data = selected_data.fillna(selected_data.median())

    return selected_data


def train_kmeans(dataframe):
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(dataframe)

    model = KMeans(n_clusters=5, random_state=42, n_init=10)
    clusters = model.fit_predict(scaled_data)

    return model, scaler, clusters


def save_model(model, scaler):
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    model_data = {
        "model": model,
        "scaler": scaler,
        "features": features,
        "segment_names": segment_names,
    }

    joblib.dump(model_data, MODEL_PATH)


def save_cluster_plot(dataframe, clusters):
    PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(
        dataframe["BALANCE"],
        dataframe["PURCHASES"],
        c=clusters,
        cmap="viridis",
        s=60,
        alpha=0.8,
    )
    plt.xlabel("BALANCE")
    plt.ylabel("PURCHASES")
    plt.title("Credit Card Customer Clusters")
    plt.colorbar(scatter, label="Cluster")
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=300)
    plt.close()


def main():
    data = load_and_prepare_data()
    model, scaler, clusters = train_kmeans(data)
    save_model(model, scaler)
    save_cluster_plot(data, clusters)
    print("Model trained successfully")


if __name__ == "__main__":
    main()
