# 🧠 Stroke Detection Using Brain MRI

A deep learning project for **binary classification of brain MRI scans** to detect stroke. This repository contains training and inference scripts built around the folder structure under `deep/`.

---

## 📁 Project Structure

```bash
Stroke-Detection-Using-Brain-MRI/
├── deep/
│   ├── test/
│   │   ├── normalMR/
│   │   └── strokeMR/
│   └── train/
│       ├── 1- Stroke/StrokeMR/
│       └── 2- Control/NormalMR/
├── outputs/             # Model checkpoints and outputs
├── main.py              # Training script
├── inference.py         # Inference and test evaluation script
├── README.md
└── requirements.txt
```

---

## 🚀 Setup

1. Create a virtual environment.

```bash
python -m venv venv
venv\Scripts\activate
```

2. Install dependencies.

```bash
pip install -r requirements.txt
```

---

## ▶️ Training

Train the model with the repository dataset layout:

```bash
python main.py
```

Override paths if needed:

```bash
python main.py \
  --train_normal_dir deep/train/2- Control/NormalMR \
  --train_stroke_dir deep/train/1- Stroke/StrokeMR \
  --test_normal_dir deep/test/normalMR \
  --test_stroke_dir deep/test/strokeMR
```

---

## ▶️ Inference

Evaluate a saved checkpoint with:

```bash
python inference.py --checkpoint outputs/densenet121_best.pt
```

---

## 📌 Notes

* The default paths in both scripts match the repository dataset layout.
* The best model checkpoint is saved to `outputs/{model_name}_best.pt`.
* Add `outputs/` to `.gitignore` if you do not want model weights in Git.

---

## 🛠️ Dependencies

Install from `requirements.txt`.

---

## 🤝 Contributing

Run the training script, improve the model pipeline, and commit your code changes.
