from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle

app = Flask(__name__)
CORS(app)

# load vectorizer and model
with open("../models/vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

with open("../models/model.pkl", "rb") as f:
    model = pickle.load(f)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    news_text = data.get("news", "")

    # transform text using vectorizer
    vector = vectorizer.transform([news_text])

    # predict
    prediction = model.predict(vector)[0]

    if prediction == 0:
        result = "Fake News"
    else:
        result = "Real News"

    return jsonify({"prediction": result})


if __name__ == "__main__":
    app.run(debug=True)