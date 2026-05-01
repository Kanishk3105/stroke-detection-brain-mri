import argparse
import os
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd
from torchvision import models, transforms

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
CLASS_NAMES = ["normal", "stroke"]


def validate_dir(path, name):
    if not os.path.isdir(path):
        raise FileNotFoundError(f"{name} directory does not exist: {path}")


def load_checkpoint(checkpoint_path, device="cpu"):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    return torch.load(checkpoint_path, map_location=device)


def build_model(num_classes=2):
    model = models.densenet121(weights=None)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model


def build_transform(img_size):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def get_image_paths(folder):
    folder = Path(folder)
    return [str(p) for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]


def predict_folder(model, image_paths, transform, label):
    y_true, y_pred = [], []
    for img_path in sorted(image_paths):
        image = Image.open(img_path).convert("RGB")
        image = transform(image).unsqueeze(0)
        with torch.no_grad():
            logits = model(image)
            pred = torch.argmax(logits, dim=1).item()
        y_true.append(label)
        y_pred.append(pred)
        print(f"{img_path} -> {CLASS_NAMES[pred]}")
    return y_true, y_pred


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference on the stroke detection dataset.")
    parser.add_argument("--checkpoint", type=str, default=os.path.join("outputs", "densenet121_best.pt"))
    parser.add_argument("--test_normal_dir", type=str, default=os.path.join("deep", "test", "normalMR"))
    parser.add_argument("--test_stroke_dir", type=str, default=os.path.join("deep", "test", "strokeMR"))
    args = parser.parse_args()

    validate_dir(args.test_normal_dir, "test_normal_dir")
    validate_dir(args.test_stroke_dir, "test_stroke_dir")

    checkpoint = load_checkpoint(args.checkpoint)
    model = build_model(num_classes=2)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    img_size = checkpoint.get("img_size", 224)
    transform = build_transform(img_size)

    normal_paths = get_image_paths(args.test_normal_dir)
    stroke_paths = get_image_paths(args.test_stroke_dir)

    if not normal_paths and not stroke_paths:
        raise ValueError("No test images found in the specified test directories.")

    y_true_norm, y_pred_norm = predict_folder(model, normal_paths, transform, label=0)
    y_true_strk, y_pred_strk = predict_folder(model, stroke_paths, transform, label=1)

    y_true = y_true_norm + y_true_strk
    y_pred = y_pred_norm + y_pred_strk

    report = classification_report(y_true, y_pred, target_names=["normal", "stroke"], output_dict=True)
    df = pd.DataFrame(report).transpose()
    print("\nMetrics Table:")
    print(df)

    cm = confusion_matrix(y_true, y_pred)
    print("\nConfusion Matrix:")
    print(cm)
