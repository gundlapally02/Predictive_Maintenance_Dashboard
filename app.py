from flask import Flask, request, jsonify, render_template
import pandas as pd
import joblib
import os
import ollama  # Updated Ollama import
import subprocess

# Import compute_features from utils/helpers.py
from utils.helpers import compute_features  

app = Flask(__name__, template_folder='templates')

# Load data and trained model
sensor_data = pd.read_csv("data/raw/sensor_data.csv")
model = joblib.load("models/random_forest_model.pkl")

# Save feature names from training
TRAIN_FEATURES = list(model.feature_names_in_)

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    temperature = float(data['temperature'])
    vibration = float(data['vibration'])
    pressure = float(data['pressure'])

    # Raw input
    input_df = pd.DataFrame([[temperature, vibration, pressure]],
                            columns=["temperature", "vibration", "pressure"])

    # Feature engineering
    features = compute_features(input_df)

    # Ensure same columns & order as training
    features = features.reindex(columns=TRAIN_FEATURES, fill_value=0)

    # Predict
    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0].tolist()

    return jsonify({"prediction": int(prediction), "probability": probability})


@app.route('/explain', methods=['POST'])
def explain():
    data = request.get_json()
    temperature = data.get('temperature')
    vibration = data.get('vibration')
    pressure = data.get('pressure')

    # Run ML prediction
    input_df = pd.DataFrame([[temperature, vibration, pressure]],
                            columns=["temperature", "vibration", "pressure"])
    features = compute_features(input_df).reindex(columns=TRAIN_FEATURES, fill_value=0)
    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0].tolist()

    # Build the prompt
    prompt = (
        f"Sensor readings:\n"
        f"- Temperature: {temperature}°C\n"
        f"- Vibration: {vibration} mm/s\n"
        f"- Pressure: {pressure} bar\n\n"
        f"ML model prediction: {prediction} "
        f"(Probabilities: Healthy={probability[0]:.2f}, Failure={probability[1]:.2f})\n\n"
        f"Explain in simple words why the machine is predicted as "
        f"{'healthy' if prediction == 0 else 'failing'}."
    )

    try:
        # Call Ollama locally
        result = subprocess.run(
            ["ollama", "run", "llama3"],
            input=prompt,
            text=True,
            capture_output=True
        )
        explanation = result.stdout.strip()
    except Exception as e:
        explanation = f"Error fetching explanation from Ollama: {str(e)}"

    return jsonify({
        "explanation": explanation,
        "prediction": int(prediction),
        "probability": probability
    })

@app.route("/sensor_history", methods=["GET"])
def sensor_history():
    machine_id = int(request.args.get("machine_id", 1))
    machine_data = sensor_data[sensor_data["machine_id"] == machine_id]
    history = machine_data.to_dict(orient="list")
    return jsonify(history)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001)  # use 5001 or any free port

