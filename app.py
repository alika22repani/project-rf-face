from flask import Flask, render_template, request, session, redirect
import os
import cv2
import numpy as np
import pickle
from skimage.feature import hog
import uuid

app = Flask(__name__)
app.secret_key = "ai-face-detector-secret"

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Buat folder uploads jika belum ada
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load model
with open("model/rf_model.pkl", "rb") as f:
    model = pickle.load(f)

IMG_SIZE = 64

def extract_features(img):
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    hog_features = hog(
        gray,
        orientations=8,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        visualize=False
    )

    pixel_flat = cv2.resize(gray, (32, 32)).flatten() / 255.0

    return np.concatenate([hog_features, pixel_flat])

def predict_image(filepath):
    img = cv2.imread(filepath)
    features = extract_features(img).reshape(1, -1)

    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0]

    return prediction, probability

@app.route("/", methods=["GET"])
def index():
    if "history" not in session:
        session["history"] = []

    return render_template("index.html", history=session["history"])

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return render_template(
            "index.html",
            error="Tidak ada file yang diupload!"
        )

    file = request.files["file"]

    if file.filename == "":
        return render_template(
            "index.html",
            error="Pilih gambar dulu ya!"
        )

    ext = file.filename.rsplit(".", 1)[-1]
    unique_filename = f"{uuid.uuid4().hex}.{ext}"

    filepath = os.path.join(
        app.config["UPLOAD_FOLDER"],
        unique_filename
    )

    file.save(filepath)

    prediction, probability = predict_image(filepath)

    label = "AI Generated" if prediction == 0 else "Real Human Face"

    ai_confidence = round(probability[0] * 100, 2)
    real_confidence = round(probability[1] * 100, 2)
    confidence = round(max(probability) * 100, 2)

    img_path = f"uploads/{unique_filename}"

    if "history" not in session:
        session["history"] = []

    history = session["history"]

    history.insert(0, {
        "img_path": img_path,
        "label": label,
        "confidence": confidence
    })

    session["history"] = history[:5]

    return render_template(
        "result.html",
        label=label,
        confidence=confidence,
        ai_confidence=ai_confidence,
        real_confidence=real_confidence,
        img_path=img_path
    )

@app.route("/clear-history", methods=["POST"])
def clear_history():
    session["history"] = []
    return redirect("/")

if __name__ == "__main__":
    app.run(debug=True)