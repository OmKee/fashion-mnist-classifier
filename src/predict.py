import tensorflow as tf
import numpy as np

model = tf.keras.models.load_model("../saved_models/fashion_model.h5")

classes = [
    "T-shirt", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Boot"
]

(_, _), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()

x_test = x_test / 255.0
x_test = x_test.reshape(-1, 28, 28, 1)

image_index = 0

image = x_test[image_index]

prediction = model.predict(np.expand_dims(image, axis=0))
predicted_class = np.argmax(prediction)

print("Actual Label:", classes[y_test[image_index]])
print("Predicted Label:", classes[predicted_class])