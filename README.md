# 🤖 ML Portfolio — Four Classic Machine Learning Projects

A modular, well-structured collection of four end-to-end machine learning projects, ready to run and easy to extend.

---

## 📁 Project Structure

```
ml-portfolio/
├── image_classification/      # CNN with CIFAR-10
├── text_classification/       # NLP Sentiment Analysis
├── regression/                # House Price Prediction
├── recommendation_system/     # Movie Recommender (Collaborative Filtering)
├── utils/                     # Shared utilities
├── requirements.txt
└── README.md
```

---

## 🚀 Projects Overview

| # | Project | Algorithm | Dataset |
|---|---------|-----------|---------|
| 1 | Image Classification | CNN (PyTorch) | CIFAR-10 |
| 2 | Text Classification | TF-IDF + Logistic Regression / LSTM | IMDb Sentiment |
| 3 | Regression | Random Forest + Linear Regression | California Housing |
| 4 | Recommendation System | SVD Collaborative Filtering | MovieLens |

---

## ⚙️ Setup

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/ml-portfolio.git
cd ml-portfolio

# Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

---

## 🧠 1. Image Classification (CNN)

Trains a Convolutional Neural Network on CIFAR-10 (10 image classes).

```bash
cd image_classification
python train.py
python evaluate.py
```

---

## 📝 2. Text Classification (NLP)

Sentiment analysis on IMDb movie reviews using TF-IDF + Logistic Regression.

```bash
cd text_classification
python train.py
python predict.py --text "This movie was absolutely fantastic!"
```

---

## 📈 3. Regression (House Price Prediction)

Predicts California housing prices using Random Forest with cross-validation.

```bash
cd regression
python train.py
python predict.py
```

---

## 🎬 4. Recommendation System

Collaborative filtering using SVD (Singular Value Decomposition) on MovieLens data.

```bash
cd recommendation_system
python train.py
python recommend.py --user_id 42
```

---

## 🛠️ Shared Utilities

The `utils/` folder contains reusable modules:
- `data_loader.py` — Dataset loading helpers
- `visualizer.py` — Plotting training curves, confusion matrices
- `metrics.py` — Common evaluation metrics

---

## 📊 Results

| Project | Metric | Score |
|---------|--------|-------|
| Image Classification | Test Accuracy | ~75% |
| Text Classification | F1 Score | ~88% |
| Regression | R² Score | ~82% |
| Recommendation | RMSE | ~0.87 |

---

## 🧪 Requirements

- Python 3.9+
- PyTorch, scikit-learn, pandas, numpy, matplotlib, surprise

See `requirements.txt` for full list.

---

## 📄 License

MIT License — free to use, modify, and distribute.
