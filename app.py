import os
import pickle
from flask import Flask, render_template, request

# -----------------------------
# Fix paths (IMPORTANT for Render)
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_DIR = os.path.join(BASE_DIR, "templates")

app = Flask(__name__, template_folder=TEMPLATE_DIR)

# -----------------------------
# Load trained model
# -----------------------------
# Load models
with open(os.path.join(BASE_DIR, "nb_model.pkl"), "rb") as f:
    nb_model = pickle.load(f)

with open(os.path.join(BASE_DIR, "knn_model.pkl"), "rb") as f:
    knn_model = pickle.load(f)

with open(os.path.join(BASE_DIR, "dt_model.pkl"), "rb") as f:
    dt_model = pickle.load(f)


# -----------------------------
# Load vectorizer
# -----------------------------
with open(os.path.join(BASE_DIR, "vectorizer.pkl"), "rb") as f:
    vectorizer = pickle.load(f)


# -----------------------------
# Home route
# -----------------------------
@app.route("/")
def home():
    return render_template("index.html")

# -----------------------------
# Prediction route
# -----------------------------
@app.route("/predict", methods=["POST"])
def predict():
    user_input = request.form.get("user_input", "").strip()

    if user_input == "":
        return render_template(
            "index.html",
            prediction="Please enter some text"
        )

    # Convert text to vector
    input_vector = vectorizer.transform([user_input])

    # Make prediction
    prediction = nb_model.predict(input_vector)[0]

    return render_template(
        "index.html",
        prediction=prediction,
        user_input=user_input
    )

# -----------------------------
# Run app (Render compatible)
# -----------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
