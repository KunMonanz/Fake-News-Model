from flask import Flask, request, jsonify
from text_utils import clean_text
import pickle
import pandas as pd

app = Flask(__name__)

# Load the trained pipeline
with open("Backend/model/log_reg_pipeline.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if not data or "title" not in data or "text" not in data:
        return jsonify({"error": "Missing 'title' or 'text' in request"}), 400

    input_df = pd.DataFrame([data])
    prediction = model.predict(input_df)[0]
    confidence = model.predict_proba(input_df)[0][1]  # probability of class 1

    threshold = 0.6
    if confidence >= threshold:
        label = "Real News"
    elif confidence <= 0.5:
        label = "Fake News"
    else:
        label = "Uncertain"

    return jsonify({
        "label": label,
        "confidence": round(confidence * 100, 2)
    })



if __name__ == "__main__":
    app.run(debug=True)
