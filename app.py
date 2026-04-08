from flask import Flask, request, jsonify
import pickle
import numpy as np

# Load model
model = pickle.load(open("model.pkl", "rb"))

app = Flask(__name__)

@app.route("/")
def home():
    return "Iris Prediction API is running!"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    # extract features
    features = np.array([[
        data["sepal_length"],
        data["sepal_width"],
        data["petal_length"],
        data["petal_width"]
    ]])

    prediction = model.predict(features)[0]

    return jsonify({"prediction": prediction})


if __name__ == "__main__":
    app.run(debug=True)