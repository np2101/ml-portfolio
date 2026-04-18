"""
evaluate.py — Evaluate trained CIFAR-10 CNN and show confusion matrix
"""

import torch
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report
import sys, os

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.visualizer import plot_confusion_matrix
from model import get_model

DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "models/cifar10_cnn.pth"
CLASSES   = ["airplane","automobile","bird","cat","deer",
             "dog","frog","horse","ship","truck"]


def get_test_loader():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914,0.4822,0.4465),(0.2023,0.1994,0.2010)),
    ])
    test_set = datasets.CIFAR10(root="data", train=False, download=True, transform=transform)
    return DataLoader(test_set, batch_size=256, shuffle=False, num_workers=2)


@torch.no_grad()
def predict_all(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    for images, labels in loader:
        images = images.to(DEVICE)
        preds  = model(images).argmax(1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())
    return np.array(all_preds), np.array(all_labels)


def main():
    model = get_model().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    print(f"Loaded model from {MODEL_PATH}")

    loader = get_test_loader()
    preds, labels = predict_all(model, loader)

    print("\nClassification Report:")
    print(classification_report(labels, preds, target_names=CLASSES))

    acc = (preds == labels).mean()
    print(f"Overall Accuracy: {acc:.4f}")

    plot_confusion_matrix(labels, preds, CLASSES,
                          title="CIFAR-10 Confusion Matrix",
                          save_path="models/confusion_matrix.png")


if __name__ == "__main__":
    main()
