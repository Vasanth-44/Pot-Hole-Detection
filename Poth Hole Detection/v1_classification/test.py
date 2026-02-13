import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import os

# Load trained model
model = tf.keras.models.load_model("../models/pothole_classifier_v1.h5")

# Ask user for image path
img_path = input("Enter image path: ")

if not os.path.exists(img_path):
    print("Image path not found!")
    exit()

# Load image
img = image.load_img(img_path, target_size=(224, 224))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)

# Preprocess image for MobileNetV2
img_array = preprocess_input(img_array)

# Predict
prediction = model.predict(img_array)

# Output result
if prediction[0][0] > 0.5:
    print("Prediction: Pothole")
    print(f"Confidence: {prediction[0][0] * 100:.2f}%")
else:
    print("Prediction: Normal Road")
    print(f"Confidence: {(1 - prediction[0][0]) * 100:.2f}%")
