# 🍜 VietNam Food Classifier

Classify 30 popular Vietnamese dishes using Deep Learning (EfficientNet-B0 + PyTorch).

## 📊 Results

| Metric | Score |
|--------|-------|
| Test Accuracy | **85.58%** |
| Paper baseline (30VNFoods) | 74.81% |
| Improvement | **+10.77%** |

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

## 🔍 Explainability

### Confusion Matrix
![Confusion Matrix](models/confusion_matrix.png)

### Grad-CAM Visualization
![Grad-CAM](models/gradcam.png)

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