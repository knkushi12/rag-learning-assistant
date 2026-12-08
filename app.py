import streamlit as st
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Load trained model
model = tf.keras.models.load_model(
    "models/fashion_model.keras"
)

# Fashion-MNIST class names
class_names = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]

# Load test dataset
(x_train, y_train), (x_test, y_test) = (
    tf.keras.datasets.fashion_mnist.load_data()
)

# Application title
st.title("Fashion Image Classification")

st.write(
    "This application uses a Convolutional Neural Network "
    "to classify clothing images."
)

st.write("Select a test image to see the model prediction.")

# Select image number
image_number = st.slider(
    "Select an image number",
    0,
    9999,
    0
)

# Display selected image
image = x_test[image_number]

st.image(
    image,
    caption="Selected Fashion-MNIST image",
    width=200
)

# Prepare image for prediction
input_image = image.reshape(1, 28, 28, 1)
input_image = input_image / 255.0

# Predict button
if st.button("Classify Image"):

    prediction = model.predict(input_image)

    predicted_class = np.argmax(prediction)

    confidence = np.max(prediction) * 100

    st.success(
        "Predicted Category: "
        + class_names[predicted_class]
    )

    st.write(
        "Actual Category: "
        + class_names[y_test[image_number]]
    )

    st.write(
        "Prediction Confidence: "
        + str(round(confidence, 2))
        + "%"
    )
