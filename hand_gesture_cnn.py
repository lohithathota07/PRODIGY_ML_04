import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

# Dataset path
dataset_path = "dataset/leapGestRecog"

IMG_SIZE = 64
IMAGES_PER_CLASS = 300

data = []
labels = []

gesture_names = {
    "01_palm": "Palm",
    "02_l": "L",
    "03_fist": "Fist",
    "04_fist_moved": "Fist Moved",
    "05_thumb": "Thumb",
    "06_index": "Index",
    "07_ok": "OK",
    "08_palm_moved": "Palm Moved",
    "09_c": "C",
    "10_down": "Down"
}

gesture_folders = list(gesture_names.keys())

print("Loading images...")

for label, gesture in enumerate(gesture_folders):

    count = 0

    for subject in os.listdir(dataset_path):

        gesture_path = os.path.join(dataset_path, subject, gesture)

        if not os.path.exists(gesture_path):
            continue

        for img_name in os.listdir(gesture_path):

            if count >= IMAGES_PER_CLASS:
                break

            try:
                img_path = os.path.join(gesture_path, img_name)

                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

                if img is None:
                    continue

                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

                data.append(img)
                labels.append(label)

                count += 1

            except:
                continue

        if count >= IMAGES_PER_CLASS:
            break

    print(f"{gesture}: {count} images loaded")

X = np.array(data, dtype="float32") / 255.0
y = np.array(labels)

X = X.reshape(-1, IMG_SIZE, IMG_SIZE, 1)

y = to_categorical(y, num_classes=10)

print("Total images loaded:", len(X))

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = Sequential([
    Conv2D(32, (3, 3), activation="relu", input_shape=(IMG_SIZE, IMG_SIZE, 1)),
    MaxPooling2D((2, 2)),

    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D((2, 2)),

    Flatten(),

    Dense(128, activation="relu"),
    Dropout(0.5),

    Dense(10, activation="softmax")
])

model.compile(
    optimizer=Adam(),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("Training started...")

history = model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2
)

loss, accuracy = model.evaluate(X_test, y_test)

print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training vs Validation Accuracy")
plt.legend()

plt.show()