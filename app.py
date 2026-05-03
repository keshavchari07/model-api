from flask import Flask, request, jsonify
import pickle
import numpy as np
import os  # ✅ added

app = Flask(__name__)

# Load model
with open("model.pkl", "rb") as f:
    data = pickle.load(f)

model = data["model"]

@app.route("/")
def home():
    return "API is running"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        input_data = request.json

        gas_weight = input_data["gas_weight"]
        gas_percentage = input_data["gas_percentage"]

        features = np.array([[gas_weight, gas_percentage]])

        prediction = model.predict(features)[0]

        return jsonify({
            "prediction_days": float(prediction)
        })

    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    # ✅ Railway-compatible run
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)