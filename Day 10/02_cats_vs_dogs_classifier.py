import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import tensorflow_datasets as tfds
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from tensorflow import keras
from tensorflow.keras import layers

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
keras.utils.set_random_seed(42)

IMG_SIZE = 160
BATCH_SIZE = 32
FEATURE_EPOCHS = 5
FINE_TUNE_EPOCHS = 5
BASE_LR = 1e-3
FINE_TUNE_LR = 1e-5
FINE_TUNE_AT = 100
USE_AUGMENTATION = True

print("=" * 60)
print("CATS VS DOGS CLASSIFIER - TRANSFER LEARNING (MobileNetV2)")
print("=" * 60)

(train_raw, val_raw), info = tfds.load(
    "cats_vs_dogs",
    split=["train[:80%]", "train[80%:]"],
    with_info=True,
    as_supervised=True,
)
class_names = info.features["label"].names
total = info.splits["train"].num_examples
print("\nClasses         :", class_names)
print("Total images    :", total)
print("Training (80%)  :", int(total * 0.8))
print("Validation (20%):", total - int(total * 0.8))


def preprocess(image, label):
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    return image, tf.cast(label, tf.float32)


train_ds = (
    train_raw.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    .shuffle(1000, seed=42)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)
val_ds = val_raw.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

augmentation = keras.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ],
    name="data_augmentation",
)

base_model = keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet",
)
base_model.trainable = False

inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = augmentation(inputs) if USE_AUGMENTATION else inputs
x = layers.Rescaling(1 / 127.5, offset=-1)(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(1, activation="sigmoid")(x)
model = keras.Model(inputs, outputs, name="cats_vs_dogs_mobilenetv2")

print("\nMODEL SUMMARY (base frozen)")
model.summary()

model.compile(
    optimizer=keras.optimizers.Adam(BASE_LR),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

print("\n" + "=" * 60)
print(f"PHASE 1: FEATURE EXTRACTION ({FEATURE_EPOCHS} epochs, lr={BASE_LR})")
print("=" * 60)
history1 = model.fit(train_ds, validation_data=val_ds, epochs=FEATURE_EPOCHS, shuffle=False, verbose=2)
val_loss1, val_acc1 = model.evaluate(val_ds, verbose=0)
print("Validation accuracy after phase 1:", round(val_acc1, 4))

base_model.trainable = True
for layer in base_model.layers[:FINE_TUNE_AT]:
    layer.trainable = False
print("\nLayers in base model:", len(base_model.layers))
print("Frozen layers       :", FINE_TUNE_AT)
print("Fine-tuned layers   :", len(base_model.layers) - FINE_TUNE_AT)

model.compile(
    optimizer=keras.optimizers.Adam(FINE_TUNE_LR),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

print("\n" + "=" * 60)
print(f"PHASE 2: FINE-TUNING ({FINE_TUNE_EPOCHS} epochs, lr={FINE_TUNE_LR})")
print("=" * 60)
history2 = model.fit(
    train_ds,
    validation_data=val_ds,
    initial_epoch=FEATURE_EPOCHS,
    epochs=FEATURE_EPOCHS + FINE_TUNE_EPOCHS,
    shuffle=False,
    verbose=2,
)
val_loss2, val_acc2 = model.evaluate(val_ds, verbose=0)

print("\n" + "=" * 60)
print("EXPERIMENT RESULTS")
print("=" * 60)
experiments = pd.DataFrame(
    [
        {
            "Experiment": "1. Feature extraction (base frozen)",
            "Epochs": FEATURE_EPOCHS,
            "Learning rate": BASE_LR,
            "Train accuracy": history1.history["accuracy"][-1],
            "Validation accuracy": val_acc1,
            "Validation loss": val_loss1,
        },
        {
            "Experiment": f"2. Fine-tuning (from layer {FINE_TUNE_AT})",
            "Epochs": FINE_TUNE_EPOCHS,
            "Learning rate": FINE_TUNE_LR,
            "Train accuracy": history2.history["accuracy"][-1],
            "Validation accuracy": val_acc2,
            "Validation loss": val_loss2,
        },
    ]
)
for column in ["Train accuracy", "Validation accuracy", "Validation loss"]:
    experiments[column] = experiments[column].round(4)
print(experiments.to_string(index=False))
experiments.to_csv(os.path.join(OUT_DIR, "experiment_results.csv"), index=False)

print("\nFinal validation accuracy:", round(val_acc2, 4))
print("Minimum target (90%) reached:", "Yes" if val_acc2 >= 0.90 else "No")
print("Target (93%) reached        :", "Yes" if val_acc2 >= 0.93 else "No")

acc = history1.history["accuracy"] + history2.history["accuracy"]
val_acc = history1.history["val_accuracy"] + history2.history["val_accuracy"]
loss = history1.history["loss"] + history2.history["loss"]
val_loss = history1.history["val_loss"] + history2.history["val_loss"]
epochs_range = range(1, len(acc) + 1)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
axes[0].plot(epochs_range, acc, marker="o", label="Training", color="#4C78A8")
axes[0].plot(epochs_range, val_acc, marker="o", label="Validation", color="#F58518")
axes[0].set_title("Training and Validation Accuracy")
axes[0].set_ylabel("Accuracy")
axes[1].plot(epochs_range, loss, marker="o", label="Training", color="#4C78A8")
axes[1].plot(epochs_range, val_loss, marker="o", label="Validation", color="#F58518")
axes[1].set_title("Training and Validation Loss")
axes[1].set_ylabel("Loss")
for ax in axes:
    ax.axvline(FEATURE_EPOCHS + 0.5, linestyle="--", color="gray", label="Fine-tuning starts")
    ax.set_xlabel("Epoch")
    ax.legend()
    ax.grid(alpha=0.3)
plt.tight_layout()
curves_path = os.path.join(OUT_DIR, "training_curves.png")
plt.savefig(curves_path, dpi=150)

print("\nEVALUATION ON THE VALIDATION SET")
val_probs = model.predict(val_ds, verbose=0).ravel()
val_pred = (val_probs > 0.5).astype(int)
val_true = np.concatenate([y.numpy() for _, y in val_ds]).astype(int)
print("Validation accuracy:", round(float((val_pred == val_true).mean()), 4))
print("\nClassification report:")
print(classification_report(val_true, val_pred, target_names=class_names, digits=4, zero_division=0))

cm = confusion_matrix(val_true, val_pred)
print("Confusion matrix:")
print(cm)

fig, ax = plt.subplots(figsize=(6, 5.5))
ConfusionMatrixDisplay(cm, display_labels=class_names).plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
ax.set_title("Cats vs Dogs - Confusion Matrix")
plt.tight_layout()
cm_path = os.path.join(OUT_DIR, "confusion_matrix.png")
plt.savefig(cm_path, dpi=150)


def collect_images(indices):
    wanted = set(int(i) for i in indices)
    found = {}
    offset = 0
    for batch_images, _ in val_ds:
        for j in range(batch_images.shape[0]):
            if offset + j in wanted:
                found[offset + j] = batch_images[j].numpy().astype("uint8")
        offset += batch_images.shape[0]
        if len(found) == len(wanted):
            break
    return found


def show_grid(indices, title, filename, good):
    images = collect_images(indices)
    fig, axes = plt.subplots(2, 5, figsize=(14, 7))
    for ax, idx in zip(axes.flat, indices):
        p_dog = val_probs[idx]
        pred = int(p_dog > 0.5)
        conf = p_dog if pred == 1 else 1 - p_dog
        ax.imshow(images[int(idx)])
        ax.set_title(
            f"Pred: {class_names[pred]} ({conf:.0%})\nActual: {class_names[val_true[idx]]}",
            color="green" if good else "red",
            fontsize=10,
        )
        ax.axis("off")
    fig.suptitle(title)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, filename)
    plt.savefig(path, dpi=150)
    return path


correct_idx = np.where(val_pred == val_true)[0]
wrong_idx = np.where(val_pred != val_true)[0]
print(f"\nCorrect predictions  : {len(correct_idx)} of {len(val_true)}")
print(f"Incorrect predictions: {len(wrong_idx)} of {len(val_true)}")

print("\nSAMPLE PREDICTIONS (first 10 validation images)")
print(f"{'#':<4}{'Actual':<8}{'Predicted':<10}{'Confidence':<12}{'Correct'}")
for i in range(10):
    pred = int(val_probs[i] > 0.5)
    conf = val_probs[i] if pred == 1 else 1 - val_probs[i]
    print(f"{i:<4}{class_names[val_true[i]]:<8}{class_names[pred]:<10}{conf:<12.2%}{'Yes' if pred == val_true[i] else 'No'}")

show_grid(np.arange(10), "Sample Predictions (first 10 validation images)", "sample_predictions.png", True)
if len(correct_idx) >= 10:
    show_grid(correct_idx[:10], "10 Correctly Classified Images", "correct_predictions.png", True)
if len(wrong_idx) > 0:
    show_grid(wrong_idx[:10], f"{min(10, len(wrong_idx))} Incorrectly Classified Images", "incorrect_predictions.png", False)

print("\nCharts saved in:", OUT_DIR)
plt.show()
