from flask import Flask, render_template, request
import os
import numpy as np
import tensorflow as tf
import cv2
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

app = Flask(__name__)

model = tf.keras.models.load_model("../models/pothole_classifier_v1.h5")

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# 🔥 Grad-CAM Function
def make_gradcam_heatmap(img_array, model, last_conv_layer_name="Conv_1"):
    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    img_path = None
    heatmap_path = None

    if request.method == "POST":
        file = request.files["file"]
        if file:
            img_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(img_path)

            img = image.load_img(img_path, target_size=(224, 224))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = preprocess_input(img_array)

            pred = model.predict(img_array)

            if pred[0][0] > 0.5:
                prediction = "Pothole"
                confidence = round(float(pred[0][0]) * 100, 2)
            else:
                prediction = "Normal Road"
                confidence = round((1 - float(pred[0][0])) * 100, 2)

            # 🔥 Generate Grad-CAM Heatmap
            heatmap = make_gradcam_heatmap(img_array, model)

            img_original = cv2.imread(img_path)
            img_original = cv2.resize(img_original, (224, 224))

            heatmap = cv2.resize(heatmap, (224, 224))
            heatmap = np.uint8(255 * heatmap)
            heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

            superimposed_img = heatmap * 0.4 + img_original
            heatmap_path = os.path.join(app.config["UPLOAD_FOLDER"], "heatmap_" + file.filename)
            cv2.imwrite(heatmap_path, superimposed_img)

    return render_template("index.html",
                           prediction=prediction,
                           confidence=confidence,
                           img_path=img_path,
                           heatmap_path=heatmap_path)


if __name__ == "__main__":
    app.run(debug=True)
@app.route("/predict", methods=["POST"])
def predict():

    file = request.files['file']

    if file:
        # 1️⃣ Save uploaded image
        filepath = os.path.join("static/uploads", file.filename)
        file.save(filepath)

        # 2️⃣ Preprocess image
        img = preprocess_image(filepath)

        # 3️⃣ Predict
        prediction = model.predict(img)[0][0]

        # 4️⃣ Convert to label + confidence
        if prediction > 0.5:
            prediction_label = "Pothole Detected"
            confidence_value = round(prediction * 100, 2)
        else:
            prediction_label = "No Pothole"
            confidence_value = round((1 - prediction) * 100, 2)

        # 5️⃣ Generate Grad-CAM heatmap
        heatmap_path = generate_gradcam(filepath)

        uploaded_image_path = filepath

        # ✅ PASTE IT HERE (LAST LINE OF FUNCTION)
        return render_template(
            "index.html",
            prediction=prediction_label,
            confidence=confidence_value,
            uploaded_image=uploaded_image_path,
            heatmap_image=heatmap_path
        )
