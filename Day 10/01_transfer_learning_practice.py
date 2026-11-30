import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import collections
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import tensorflow_datasets as tfds
from tensorflow import keras
from tensorflow.keras import layers

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
keras.utils.set_random_seed(42)

IMG_SIZE = 160
BATCH_SIZE = 32

print("=" * 60)
print("PRACTICE 1: PRE-TRAINED MobileNetV2")
print("=" * 60)

base_model = keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet",
)

print("\nEXPLORE THE ARCHITECTURE")
print("Input shape        :", base_model.input_shape)
print("Output shape       :", base_model.output_shape)
print("Number of layers   :", len(base_model.layers))
print("Total parameters   :", f"{base_model.count_params():,}")
print("Trainable (default):", base_model.trainable)

print("\nLayer types:")
for layer_type, count in collections.Counter(type(l).__name__ for l in base_model.layers).most_common():
    print(f"  {layer_type:<22}{count}")

print("\nFirst 5 layers:")
for layer in base_model.layers[:5]:
    print(f"  {layer.name:<25}{type(layer).__name__}")
print("Last 5 layers:")
for layer in base_model.layers[-5:]:
    print(f"  {layer.name:<25}{type(layer).__name__}")

print("\nFREEZE THE BASE MODEL")
base_model.trainable = False
print("Trainable after freezing:", base_model.trainable)
print("Trainable weights in base:", len(base_model.trainable_weights))

print("\nADD A CLASSIFICATION HEAD")
inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image_input")
x = layers.Rescaling(1 / 127.5, offset=-1, name="rescale_to_minus1_1")(inputs)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
x = layers.Dropout(0.2, name="dropout")(x)
outputs = layers.Dense(1, activation="sigmoid", name="cat_or_dog")(x)
model = keras.Model(inputs, outputs, name="mobilenetv2_transfer_model")
model.summary()

trainable = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
non_trainable = sum(int(np.prod(w.shape)) for w in model.non_trainable_weights)
print("\nTrainable parameters    :", f"{trainable:,}", "(only the new head)")
print("Non-trainable parameters:", f"{non_trainable:,}", "(frozen MobileNetV2)")

print("\n" + "=" * 60)
print("PRACTICE 2: CATS VS DOGS DATASET (TFDS)")
print("=" * 60)

(train_raw, val_raw), info = tfds.load(
    "cats_vs_dogs",
    split=["train[:80%]", "train[80%:]"],
    with_info=True,
    as_supervised=True,
)
class_names = info.features["label"].names
total = info.splits["train"].num_examples
print("Classes             :", class_names)
print("Total images        :", total)
print("Training (80%)      :", int(total * 0.8))
print("Validation (20%)    :", total - int(total * 0.8))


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

images, labels = next(iter(train_ds))
print("\nOne training batch:")
print("Images shape:", images.shape)
print("Labels shape:", labels.shape)
print("Pixel range :", float(tf.reduce_min(images)), "to", float(tf.reduce_max(images)), "(rescaled inside the model)")

fig, axes = plt.subplots(2, 5, figsize=(13, 6))
for i, ax in enumerate(axes.flat):
    ax.imshow(images[i].numpy().astype("uint8"))
    ax.set_title(class_names[int(labels[i])])
    ax.axis("off")
fig.suptitle("Cats vs Dogs - Resized to 160 x 160")
plt.tight_layout()
path = os.path.join(OUT_DIR, "dataset_samples.png")
plt.savefig(path, dpi=150)

print("\nSaved:", path)
plt.show()
