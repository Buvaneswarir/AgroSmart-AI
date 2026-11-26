import sys
sys.path.insert(0, r"D:\PythonPackages")

import tensorflow as tf
import os

DATASET_PATH = r"D:\agro\dataset\PlantVillage"
MODEL_PATH = r"D:\agro\models"

os.makedirs(MODEL_PATH, exist_ok=True)

# Load Dataset
train_data = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(128, 128),
    batch_size=32
)

validation_data = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(128, 128),
    batch_size=32
)

class_names = train_data.class_names
number_of_classes = len(class_names)

print("Number of Classes:", number_of_classes)
print("Disease Categories:", class_names)

# CNN Model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(128, 128, 3)),
    tf.keras.layers.Rescaling(1./255),

    tf.keras.layers.Conv2D(32, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(64, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(128, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(number_of_classes, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Train Model
history = model.fit(
    train_data,
    validation_data=validation_data,
    epochs=10
)

# Display Accuracy
print("\nTraining Accuracy:",
      round(history.history["accuracy"][-1] * 100, 2), "%")

print("Validation Accuracy:",
      round(history.history["val_accuracy"][-1] * 100, 2), "%")

# Save Model
model.save(os.path.join(MODEL_PATH, "crop_disease_model.keras"))

with open(os.path.join(MODEL_PATH, "class_names.txt"), "w") as file:
    file.write("\n".join(class_names))

print("\nCNN MODEL TRAINING COMPLETED!")