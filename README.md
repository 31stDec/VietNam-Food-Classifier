# 🍜 VietNam Food Classifier

Image classification model for 30 popular Vietnamese dishes, built with EfficientNet-B0 and PyTorch.

## 📊 Results

| Metric | Score |
|--------|-------|
| Test Accuracy | **85.58%** |
| Original paper (30VNFoods, 2021) | 74.81% |
| Improvement | **+10.77%** |

## 🔬 Why the Improvement?

The original [30VNFoods paper](https://ieeexplore.ieee.org/document/9530774/) established a benchmark of 74.81% using EfficientNet-B0. This reimplementation achieves **85.58%** on the same dataset through several deliberate design choices:

**Stronger augmentation pipeline**
The original paper applied minimal augmentation. This implementation uses `RandomHorizontalFlip`, `RandomRotation`, and `ColorJitter` during training — forcing the model to be invariant to common real-world variations in food photography (lighting, angle, orientation).

**Updated pretrained weights**
PyTorch's EfficientNet-B0 weights have been significantly improved since 2021. The newer ImageNet-pretrained weights provide a stronger feature extraction foundation, which matters especially in a transfer learning setting where the backbone quality directly impacts downstream performance.

**Learning rate scheduling**
`ReduceLROnPlateau` automatically reduces the learning rate when validation loss plateaus — allowing the optimizer to escape local minima and fine-tune more precisely in later epochs, rather than overshooting with a fixed learning rate.

These are not architectural changes — the backbone is identical to the paper. The gains come from more careful training methodology.

## 🗂️ Dataset

[30VNFoods](https://www.kaggle.com/datasets/quandang/vietnamese-foods) — 25,136 images of 30 Vietnamese foods.

| Split | Images |
|-------|--------|
| Train | 17,581 |
| Validate | 2,515 |
| Test | 5,040 |

## 🏗️ Model

- **Architecture:** EfficientNet-B0 (pretrained on ImageNet)
- **Fine-tuned** on 30VNFoods dataset
- **Framework:** PyTorch 2.11
- **Training:** 10 epochs, Adam optimizer, ReduceLROnPlateau scheduler

## 🔍 Explainability

Beyond accuracy, understanding *where* the model looks is important for building trust in the predictions.

### Grad-CAM Visualization
Gradient-weighted Class Activation Mapping highlights the image regions most influential to each prediction. The model consistently attends to the food itself rather than background or tableware — suggesting it has learned meaningful visual features rather than spurious correlations.

![Grad-CAM](models/gradcam.png)

### Confusion Matrix
Most misclassifications occur between visually similar dishes — Phở vs Bún bò Huế, Cao lầu vs Mì quảng — which share similar color profiles and presentation styles. These are cases where even human judgment can be ambiguous from a single photograph.

![Confusion Matrix](models/confusion_matrix.png)

## 🚀 Run Demo

```bash
pip install -r requirements.txt
python app.py
```

## 📦 Project Structure

```
vietfood/
├── data/              # Dataset (not included)
├── models/            # Saved model + visualizations
├── notebooks/         # Training notebook
├── app.py             # Gradio demo
└── README.md
```