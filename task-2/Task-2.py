
# ---------- Import Libraries ----------

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import MaxPooling2D
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Dropout

# ---------- Load Dataset ----------

(X_train, y_train), (X_test, y_test) = mnist.load_data()

print("Training Images :", X_train.shape)
print("Training Labels :", y_train.shape)

print("Testing Images :", X_test.shape)
print("Testing Labels :", y_test.shape)

# ---------- Display First Image ----------

plt.imshow(X_train[0], cmap="gray")
plt.title("Sample Image")
plt.show()

print("Actual Label :", y_train[0])

# ---------- Preprocessing ----------

# Normalize Images

X_train = X_train / 255.0
X_test = X_test / 255.0

# Reshape Images

X_train = X_train.reshape(60000, 28, 28, 1)
X_test = X_test.reshape(10000, 28, 28, 1)

print("\nAfter Reshaping")
print("Training Shape :", X_train.shape)
print("Testing Shape :", X_test.shape)

# ---------- Build CNN Model ----------

model = Sequential()

# First Convolution Layer

model.add(Conv2D(
    filters=32,
    kernel_size=(3,3),
    activation='relu',
    input_shape=(28,28,1)
))

# First Pooling Layer

model.add(MaxPooling2D(pool_size=(2,2)))

# Second Convolution Layer

model.add(Conv2D(
    filters=64,
    kernel_size=(3,3),
    activation='relu'
))

# Second Pooling Layer

model.add(MaxPooling2D(pool_size=(2,2)))

# Flatten Layer

model.add(Flatten())

# Dense Layer

model.add(Dense(
    units=128,
    activation='relu'
))

# Dropout

model.add(Dropout(0.3))

# Output Layer

model.add(Dense(
    units=10,
    activation='softmax'
))

# ---------- Model Summary ----------

print("\nModel Summary\n")

model.summary()

# ---------- Compile Model ----------

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ---------- Train Model ----------

print("\nTraining Started...\n")

history = model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=32,
    validation_data=(X_test, y_test)
)

print("\nTraining Completed")

# ---------- Evaluate Model ----------

loss, accuracy = model.evaluate(X_test, y_test)

print("\nTest Loss :", loss)
print("Test Accuracy :", accuracy)

# ---------- Save Model ----------

model.save("model.h5")

print("\nModel Saved Successfully")

# ---------- Prediction ----------

prediction = model.predict(X_test)

predicted_digit = np.argmax(prediction[0])

print("\nPredicted Digit :", predicted_digit)
print("Actual Digit    :", y_test[0])

# ---------- Show Predicted Image ----------

plt.imshow(X_test[0].reshape(28,28), cmap="gray")
plt.title("Prediction : " + str(predicted_digit))
plt.axis("off")
plt.show()

print("\nProject Completed Successfully")