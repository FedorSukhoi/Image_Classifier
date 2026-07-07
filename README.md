# Hand Gesture Classification with Lightweight TIMM Models

## Overview

This project explores lightweight hand gesture classification using **PyTorch** and **timm**. It is based on the excellent tutorial by Christian Mills:

> https://christianjmills.com/posts/pytorch-train-image-classifier-timm-hf-tutorial/

The original tutorial trains a classifier on the complete HaGRID dataset. Since training the full dataset requires significantly more computational resources than were available to me, this project takes a different approach:

* Train **small binary or three-class classifiers**
* Focus on a single gesture (or a small set of gestures)
* Use **no_gesture** as the negative class
* Fine-tune pretrained **ResNet18D** models from `timm`

This approach dramatically reduces training time while still producing practical gesture recognition models.

---

## Models

Currently implemented experiments include:

| Notebook         | Classes                                 |
| ---------------- | --------------------------------------- |
| `2_mute.ipynb`   | `mute`, `no_gesture`                    |
| `3_call.ipynb`   | `call`, `no_gesture`                    |
| `4_dislike.ipynb` | `dislike`, `no_gesture` |
| `5_fist.ipynb`   | `fist`, `no_gesture`                    |
| `6_peaces.ipynb` | `peace`, `peace_inverted`, `no_gesture` |

As well as some additional notebooks with different parameter experiments. Additional gesture-specific models can be created following the same pipeline. The plan for myself is to return to the project to practice parameter-tuning.

---

## Dataset

The project uses images derived from the **HaGRID** dataset.

Rather than training on every gesture simultaneously, only the required gesture folders are loaded together with the `no_gesture` class.

Example datasets:

* `fist` vs `no_gesture`
* `peace` vs `peace_inverted` vs `no_gesture`

The data is split into:

* **90% training**
* **10% validation**

---

## Model Architecture

The models use:

* PyTorch
* timm
* pretrained **ResNet18D**
* ImageNet pretrained weights

Transfer learning allows the models to converge quickly even with relatively small datasets.

---

## Image Preprocessing

Each image undergoes several preprocessing steps:

* Resize while preserving aspect ratio
* Pad to a square image
* Resize to **288 × 288**
* ImageNet normalization
* Data augmentation using `TrivialAugmentWide`

These transformations improve robustness while keeping the preprocessing pipeline simple.

---

## Training Pipeline

The notebooks follow the standard deep learning workflow:

1. Load images
2. Build class labels
3. Create training/validation splits
4. Construct PyTorch datasets
5. Apply augmentations
6. Fine-tune a pretrained TIMM model
7. Evaluate validation performance
8. Export the trained model

---

## Project Structure

```text
.
├── 1_Start_Updated.ipynb      # Initial setup and dataset preparation
├── 5_fist.ipynb               # One of binary classifiers: fist vs no_gesture
├── 6_peaces.ipynb             # Three-class classifier with two variations of peace gesture
├── dataset_utils.py           # Dataset utilities
├── Datasets/
└── Archive/
```

---

## Motivation

Training a full gesture recognizer on the complete HaGRID dataset can require substantial GPU memory and long training times.

This project investigates a more practical alternative:

* smaller datasets
* fewer output classes
* faster experimentation
* lower hardware requirements

The resulting models are suitable for experimentation, prototyping, or combining into larger gesture recognition systems.

---

## Technologies

* Python
* PyTorch
* timm
* torchvision
* Pillow
* pandas
* Hugging Face datasets
* Jupyter Notebook

---

## Acknowledgements

This work is adapted from the tutorial by Christian Mills:

https://christianjmills.com/posts/pytorch-train-image-classifier-timm-hf-tutorial/

The gesture images originate from the HaGRID dataset, and the project makes extensive use of the excellent `timm` model library for transfer learning.


# Part 2. Training models with Keras

The model building is in progress