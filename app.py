import sys
import os
import uuid
from pathlib import Path

# Local Windows package support
if Path(r"D:\PythonPackages").exists():
    sys.path.insert(0, r"D:\PythonPackages")

import tensorflow as tf
import numpy as np

from flask import (
    Flask, render_template, request,
    redirect, url_for, session, send_from_directory
)

from database import (
    init_db, register_user, login_user,
    save_prediction, get_history
)

BASE_DIR = Path(__file__).resolve().parent

app = Flask(__name__)
app.secret_key = os.environ.get(
    "SECRET_KEY", "Local_Development_Key_2026"
)

UPLOAD_FOLDER = BASE_DIR / "uploads"
MODEL_PATH = BASE_DIR / "models" / "crop_disease_model.keras"
CLASS_PATH = BASE_DIR / "models" / "class_names.txt"

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

init_db()

model = tf.keras.models.load_model(str(MODEL_PATH))

with open(CLASS_PATH, "r", encoding="utf-8") as file:
    class_names = file.read().splitlines()

print("CNN Model Loaded Successfully!")


@app.route("/")
def home():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/register", methods=["GET", "POST"])
def register():
    message = None

    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not name or not email or len(password) < 6:
            message = "Enter valid details. Password must have 6 characters."
        else:
            if register_user(name, email, password):
                return redirect(url_for("login"))
            message = "This email is already registered."

    return render_template("register.html", message=message)


@app.route("/login", methods=["GET", "POST"])
def login():
    message = None

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        user = login_user(email, password)

        if user:
            session["user_id"] = user[0]
            session["user_name"] = user[1]
            return redirect(url_for("dashboard"))

        message = "Incorrect email or password."

    return render_template("login.html", message=message)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/dashboard")
def dashboard():
    if "user_id" not in session:
        return redirect(url_for("login"))

    return render_template(
        "dashboard.html",
        user_name=session["user_name"]
    )


def get_advisory(disease):
    if "Bacterial_spot" in disease:
        return {
            "symptoms": "Small brown or dark spots on leaves.",
            "treatment": "Remove severely affected leaves. Consult an agricultural officer.",
            "prevention": "Use healthy seeds and avoid overhead watering."
        }

    elif "Early_blight" in disease:
        return {
            "symptoms": "Brown circular spots on leaves.",
            "treatment": "Remove affected leaves and seek crop-specific advice.",
            "prevention": "Maintain proper spacing."
        }

    elif "Late_blight" in disease:
        return {
            "symptoms": "Dark patches on leaves.",
            "treatment": "Remove affected plant parts and consult an agricultural expert.",
            "prevention": "Avoid excess moisture."
        }

    elif "healthy" in disease.lower():
        return {
            "symptoms": "No disease symptoms detected by the model.",
            "treatment": "Continue regular crop monitoring.",
            "prevention": "Maintain proper watering and field hygiene."
        }

    return {
        "symptoms": "Possible disease detected.",
        "treatment": "Consult a local agricultural officer.",
        "prevention": "Maintain field hygiene."
    }


@app.route("/disease", methods=["GET", "POST"])
def disease():
    if "user_id" not in session:
        return redirect(url_for("login"))

    prediction = None
    confidence = None
    image_url = None
    message = None
    advisory = None

    if request.method == "POST":
        file = request.files.get("leaf_image")

        if not file or file.filename == "":
            message = "Please select a leaf image."

        elif not file.filename.lower().endswith((".jpg", ".jpeg", ".png")):
            message = "Upload JPG or PNG images only."

        else:
            filename = str(uuid.uuid4()) + Path(file.filename).suffix.lower()
            filepath = UPLOAD_FOLDER / filename

            try:
                file.save(str(filepath))

                image = tf.keras.utils.load_img(
                    str(filepath),
                    target_size=(128, 128),
                    color_mode="rgb"
                )

                image_array = tf.keras.utils.img_to_array(image)
                image_array = np.expand_dims(image_array, axis=0)

                result = model.predict(image_array, verbose=0)

                predicted_index = int(np.argmax(result[0]))
                confidence_score = float(np.max(result[0]))
                confidence = round(confidence_score * 100, 2)

                if confidence_score < 0.70:
                    prediction = "Unable to Identify - Upload a Clear Crop Leaf Image"
                else:
                    original_name = class_names[predicted_index]
                    prediction = original_name.replace("___", " - ").replace("_", " ")

                    advisory = get_advisory(original_name)

                    crop_name = original_name.split("___")[0]

                    save_prediction(
                        session["user_id"],
                        crop_name,
                        prediction,
                        confidence
                    )

                image_url = url_for("uploaded_file", filename=filename)

            except Exception as error:
                message = "Image analysis failed: " + str(error)

    return render_template(
        "disease.html",
        prediction=prediction,
        confidence=confidence,
        image_url=image_url,
        message=message,
        advisory=advisory
    )


@app.route("/fertilizer", methods=["GET", "POST"])
def fertilizer():
    if "user_id" not in session:
        return redirect(url_for("login"))

    recommendation = None

    if request.method == "POST":
        try:
            crop = request.form.get("crop")
            nitrogen = float(request.form.get("nitrogen"))
            phosphorus = float(request.form.get("phosphorus"))
            potassium = float(request.form.get("potassium"))
            ph = float(request.form.get("ph"))

            if min(nitrogen, phosphorus, potassium) < 0 or not 0 <= ph <= 14:
                raise ValueError()

            recommendation = (
                f"Selected Crop: {crop}\n"
                f"Nitrogen: {nitrogen}\n"
                f"Phosphorus: {phosphorus}\n"
                f"Potassium: {potassium}\n"
                f"Soil pH: {ph}\n\n"
            )

            if ph < 5.5:
                recommendation += "The soil is acidic."
            elif ph > 7.5:
                recommendation += "The soil is alkaline."
            else:
                recommendation += "The pH is within a broadly common agricultural range."

            recommendation += (
                "\n\nExact fertilizer requirements depend on crop, "
                "soil test units, location and growth stage. "
                "Consult an agricultural officer before applying fertilizer."
            )

        except (ValueError, TypeError):
            recommendation = "Please enter valid soil values."

    return render_template("fertilizer.html", recommendation=recommendation)


@app.route("/soil", methods=["GET", "POST"])
def soil():
    if "user_id" not in session:
        return redirect(url_for("login"))

    result = None

    if request.method == "POST":
        try:
            ph = float(request.form.get("ph"))
            nitrogen = float(request.form.get("nitrogen"))
            phosphorus = float(request.form.get("phosphorus"))
            potassium = float(request.form.get("potassium"))

            if not 0 <= ph <= 14 or min(nitrogen, phosphorus, potassium) < 0:
                raise ValueError()

            if ph < 5.5:
                soil_status = "Acidic Soil"
            elif ph > 7.5:
                soil_status = "Alkaline Soil"
            else:
                soil_status = "pH is within a commonly suitable range for many crops"

            result = (
                f"Soil Status: {soil_status}\n\n"
                f"Nitrogen: {nitrogen}\n"
                f"Phosphorus: {phosphorus}\n"
                f"Potassium: {potassium}\n\n"
                "Use a verified soil test report for crop-specific recommendations."
            )

        except (ValueError, TypeError):
            result = "Please enter valid soil values."

    return render_template("soil.html", result=result)


@app.route("/history")
def history():
    if "user_id" not in session:
        return redirect(url_for("login"))

    user_history = get_history(session["user_id"])
    return render_template("history.html", history=user_history)


@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(str(UPLOAD_FOLDER), filename)


@app.route("/weather")
def weather():
    if "user_id" not in session:
        return redirect(url_for("login"))
    return render_template("weather.html")


@app.route("/profile")
def profile():
    if "user_id" not in session:
        return redirect(url_for("login"))

    return render_template(
        "profile.html",
        user_name=session["user_name"]
    )


@app.route("/about")
def about():
    if "user_id" not in session:
        return redirect(url_for("login"))
    return render_template("about.html")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
