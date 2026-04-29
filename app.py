import os

import joblib
import pandas as pd
from flask import Flask, render_template, request


app = Flask(__name__)

model = None
scaler = None
features = None
segment_names = None

base_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(base_dir, "model", "kmeans_model.pkl")

if os.path.exists(model_path):
    data = joblib.load(model_path)
    model = data["model"]
    scaler = data["scaler"]
    features = data["features"]
    segment_names = data["segment_names"]


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template("index.html")

    if model is None:
        return render_template("index.html", error="Сначала запустите train_model.py")

    try:
        input_data = [
            float(request.form["BALANCE"]),
            float(request.form["PURCHASES"]),
            float(request.form["CASH_ADVANCE"]),
            float(request.form["CREDIT_LIMIT"]),
            float(request.form["PAYMENTS"]),
            float(request.form["MINIMUM_PAYMENTS"]),
            float(request.form["PURCHASES_FREQUENCY"]),
            float(request.form["PRC_FULL_PAYMENT"]),
            float(request.form["TENURE"]),
        ]
    except (KeyError, TypeError, ValueError):
        return render_template(
            "index.html",
            error="Введите корректные числовые значения",
        )

    try:
        data = pd.DataFrame([input_data], columns=features)
        x_scaled = scaler.transform(data)
        cluster = int(model.predict(x_scaled)[0])
        segment = segment_names[cluster]
        return render_template("index.html", cluster=cluster, segment=segment)
    except Exception:
        return render_template(
            "index.html",
            error="Произошла ошибка при предсказании",
        )


if __name__ == "__main__":
    app.run(debug=True)
