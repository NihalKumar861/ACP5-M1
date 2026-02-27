import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
from PIL import Image

# Load MNIST dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Normalize the data
x_train, x_test = x_train / 255.0, x_test / 255.0

# Build the model
model = models.Sequential([
    layers.Flatten(input_shape=(28, 28)),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])

# Compile the model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train the model
model.fit(x_train, y_train, epochs=5)

# Evaluate the model
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"Test accuracy: {test_acc}")

# Predict MNIST sample
predictions = model.predict(x_test)

plt.imshow(x_test[0], cmap=plt.cm.binary)
plt.title(f"My Predicted (MNIST): {tf.argmax(predictions[0])}")
plt.show()

img = Image.open("digit.png").convert("L")
img = img.resize((28, 28))

img_tensor = tf.keras.preprocessing.image.img_to_array(img)

img_tensor = img_tensor / 255.0

img_tensor = 1 - img_tensor

# Add batch dimension
img_tensor = tf.expand_dims(img_tensor, axis=0)

prediction = model.predict(img_tensor)

print("Predicted digit (example.jpg):", tf.argmax(prediction[0]))

plt.imshow(tf.squeeze(img_tensor), cmap=plt.cm.binary)
plt.title(f"Myy Predicted (Custom): {tf.argmax(prediction[0])}")
plt.show()