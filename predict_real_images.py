# predict_real_images.py
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os
import matplotlib.pyplot as plt
import cv2
from angle_predictor import detect_joint_angle  # ✅ Importing reusable module

# Load the trained model
model = tf.keras.models.load_model('D:/Major project/Project/project/models/densenet201_osteoarthritis.h5')

# Path to real X-ray images
real_images_path = 'D:/Major project/Project/project/real_xrays'

# Class names
class_names = ['0', '1', '2', '3', '4']

def predict_and_display(img_path):
    print(f"\n📂 Processing: {os.path.basename(img_path)}")
    
    # Preprocess image
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict grade
    predictions = model.predict(img_array)
    class_id = np.argmax(predictions)
    class_name = class_names[class_id]

    # Measure angle
    angle = detect_joint_angle(img_path)

    # Display result
    img_display = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img_display, cv2.COLOR_BGR2RGB)
    plt.imshow(img_rgb)
    plt.title(f"Predicted Grade: {class_name} | Angle: {angle:.2f}°" if angle else f"Predicted Grade: {class_name}")
    plt.axis('off')
    plt.show()

    print(f"🦵 Predicted Grade: {class_name}")
    angle = detect_joint_angle(img_path, show_visual=True)
    if angle:
        print(f"📐 Joint Angle: {angle:.2f}°")
    else:
        print("⚠️ Could not detect joint angle.")
    print(f"📊 Prediction Probabilities: {predictions}")

# Loop over images
real_images = os.listdir(real_images_path)
for image_file in real_images:
    image_path = os.path.join(real_images_path, image_file)
    predict_and_display(image_path)
