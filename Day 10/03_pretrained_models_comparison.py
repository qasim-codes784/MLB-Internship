import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import pandas as pd
import matplotlib.pyplot as plt
from tensorflow import keras

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

models = {
    "VGG16": keras.applications.VGG16,
    "ResNet50": keras.applications.ResNet50,
    "MobileNetV2": keras.applications.MobileNetV2,
    "EfficientNetB0": keras.applications.EfficientNetB0,
}

rows = []
for name, builder in models.items():
    print("Building", name, "...")
    full = builder(weights=None)
    features = builder(weights=None, include_top=False, pooling="avg")
    rows.append(
        {
            "Model": name,
            "Layers": len(full.layers),
            "Parameters (M)": round(full.count_params() / 1e6, 2),
            "Size (MB, float32)": round(full.count_params() * 4 / 1024 / 1024, 1),
            "Input size": f"{full.input_shape[1]}x{full.input_shape[2]}",
            "Feature vector": features.output_shape[1],
        }
    )
    del full, features

table = pd.DataFrame(rows)
print("\nPRE-TRAINED MODEL COMPARISON (architecture only, ImageNet versions)")
print(table.to_string(index=False))

print("\nWHEN TO USE EACH MODEL")
print("VGG16         : simple and easy to understand, but very large and slow. Good for learning.")
print("ResNet50      : strong accuracy with skip connections. Good for servers and general use.")
print("MobileNetV2   : small and fast. Best for phones, edge devices and quick experiments.")
print("EfficientNetB0: best accuracy for its size. Good balance of speed and accuracy.")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756"]
axes[0].bar(table["Model"], table["Parameters (M)"], color=colors)
axes[0].set_title("Parameters (millions)")
axes[1].bar(table["Model"], table["Size (MB, float32)"], color=colors)
axes[1].set_title("Model size (MB)")
for ax in axes:
    ax.tick_params(axis="x", rotation=20)
plt.tight_layout()
path = os.path.join(OUT_DIR, "pretrained_models_comparison.png")
plt.savefig(path, dpi=150)

print("\nChart saved to:", path)
plt.show()
