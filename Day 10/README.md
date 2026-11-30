# Day 10 – Transfer Learning (Cats vs Dogs with MobileNetV2)

## Status of this folder

The scripts are complete, but the training results are **not filled in yet**. The accuracy table, graphs and sample prediction images (`training_curves.png`, `confusion_matrix.png`, `sample_predictions.png`, `correct_predictions.png`, `incorrect_predictions.png`, `experiment_results.csv`) are created when you run `02_cats_vs_dogs_classifier.py` on your own PC, because it downloads the Cats vs Dogs dataset (about 800 MB) and the ImageNet weights. After running it, fill in the sections marked **FILL IN** below with your own numbers.

## Files

| File | Purpose |
|---|---|
| `01_transfer_learning_practice.py` | Practice 1 and 2: load MobileNetV2, explore it, freeze it, add a head, load Cats vs Dogs with TFDS, preprocess and split |
| `02_cats_vs_dogs_classifier.py` | Mini project: feature extraction, fine-tuning, evaluation, curves, confusion matrix, sample predictions |
| `03_pretrained_models_comparison.py` | Compares VGG16, ResNet50, MobileNetV2 and EfficientNetB0 |
| `pretrained_models_comparison.png` | Chart from script 03 |

## How to Run

```
pip install tensorflow tensorflow-datasets scikit-learn pandas matplotlib
python 01_transfer_learning_practice.py
python 02_cats_vs_dogs_classifier.py
python 03_pretrained_models_comparison.py
```

The first run of script 01 or 02 downloads the dataset and the ImageNet weights. Training on a CPU is slow (see the settings at the top of script 02 to reduce `FEATURE_EPOCHS` and `FINE_TUNE_EPOCHS`).

## What is Transfer Learning?

Transfer learning means reusing a model that was already trained on a large dataset (here, MobileNetV2 trained on ImageNet's 1.2 million images) as the starting point for a new task. The early layers have already learned general features such as edges, textures and shapes, which are useful for almost any image problem. Instead of training from scratch, we keep those layers and train only a small new classifier on top.

- **Feature extraction:** freeze the pre-trained base and train only the new head.
- **Fine-tuning:** after that, unfreeze the top layers of the base and train them with a very small learning rate so they adapt to the new task.

**Advantages:** needs far less data and training time, and usually gives higher accuracy than a small CNN trained from scratch.
**Limitations:** the pre-trained features may not fit very different images (such as X-rays), the model has a fixed input size and architecture, and fine-tuning with a high learning rate can destroy the learned features.

## Pre-trained Models Compared

Parameter counts and sizes come from running `03_pretrained_models_comparison.py` (ImageNet versions of the architectures, with the original classifier included).

| Model | Layers | Parameters | Size (float32) | Approx. ImageNet top-1 | Best for |
|---|---|---|---|---|---|
| VGG16 | 23 | 138.36 M | 527.8 MB | 71.3% | Learning and simple baselines, too heavy for most real use |
| ResNet50 | 177 | 25.64 M | 97.8 MB | 74.9% | Servers and high-performance systems, strong general-purpose backbone |
| MobileNetV2 | 156 | 3.54 M | 13.5 MB | 71.3% | Phones, edge devices, fast experiments |
| EfficientNetB0 | 240 | 5.33 M | 20.3 MB | 77.1% | Best accuracy for its small size |

The top-1 accuracy column is approximate and taken from the Keras documentation.

## Why MobileNetV2?

- It is small (3.5 M parameters) and fast, so it trains reasonably on a CPU.
- It is accurate enough for a two-class problem like cats vs dogs.
- It is suitable for deployment on mobile and edge devices.
- Its feature extractor produces a compact 1,280-value vector per image, which keeps the new head tiny (1,281 trainable parameters).

## Model Architecture

| Layer | Details |
|---|---|
| Input | 160 x 160 x 3 image |
| Data augmentation | Random horizontal flip, rotation (10%), zoom (10%), active only during training |
| Rescaling | Pixels from 0–255 to −1…1, as MobileNetV2 expects |
| MobileNetV2 base | ImageNet weights, no top, output 5 x 5 x 1280 (154 layers) |
| GlobalAveragePooling2D | 1280 values |
| Dropout | 0.2 |
| Dense | 1 unit, sigmoid (probability of "dog") |

Data: 80% of the images for training and 20% for validation, resized to 160 x 160, batch size 32.

## Experiments to Improve Accuracy

The script runs the first two experiments automatically and writes them to `experiment_results.csv`. **FILL IN** the last column from your own run, and add any extra experiments you try.

| # | Experiment | Settings | Validation accuracy |
|---|---|---|---|
| 1 | Feature extraction (base frozen) | 5 epochs, lr 1e-3, augmentation on | FILL IN |
| 2 | Fine-tuning from layer 100 | 5 more epochs, lr 1e-5 | FILL IN |
| 3 | Without data augmentation | `USE_AUGMENTATION = False` | FILL IN (optional) |
| 4 | Different learning rate or batch size | e.g. lr 1e-4, batch size 64 | FILL IN (optional) |
| 5 | Fine-tune more layers | `FINE_TUNE_AT = 50` | FILL IN (optional) |

## Final Validation Accuracy

**FILL IN:** final validation accuracy = ______ (target: at least 90%, goal 93% or higher). Also paste the confusion matrix numbers and the figure `training_curves.png`.

## Key Challenges and Lessons Learned

Edit this section to match your own experience.

- **Matching the preprocessing:** MobileNetV2 expects pixels in the range −1 to 1, so the model includes a `Rescaling` layer. Using the wrong scale lowers accuracy.
- **Batch Normalization:** the base model is called with `training=False`, so its normalization statistics stay fixed, including during fine-tuning.
- **Small learning rate for fine-tuning:** fine-tuning at 1e-5 instead of 1e-3 keeps the pre-trained features from being destroyed.
- **Variable image sizes:** the dataset images have different sizes, so every image is resized to 160 x 160 inside the data pipeline.
- **Training time:** the dataset has about 23,000 images, so training on a CPU takes a long time. Reducing the epochs, or using a GPU, helps.
- **Lesson:** a frozen pre-trained model with a small new head already performs strongly, and fine-tuning gives smaller extra gains.
