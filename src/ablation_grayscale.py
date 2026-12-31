"""Grayscale ablation: do the three fluorescence channels matter?

Same pretrained ResNet-18 embeddings and leave-one-compound-out logistic
regression as the baseline, but the DAPI, tubulin and actin channels are
averaged into one grayscale image (repeated across input channels) before
embedding. The only difference from src/baseline.py is channel fusion.

Result (one replicate, 408 fields of view): macro-F1 0.586, balanced
accuracy 0.571, vs 3-channel baseline 0.584 / 0.575. Pretrained features
barely use channel-specific information; fine-tuning (0.748) is what
teaches the model the biology.
"""
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from torchvision import models

rows = list(csv.DictReader(open("data/manifest.csv")))
classes = sorted({r["moa"] for r in rows})
cls_idx = {c: i for i, c in enumerate(classes)}
y = np.array([cls_idx[r["moa"]] for r in rows])
compounds = np.array([r["compound"] for r in rows])
device = "cuda"


def load_gray(r):
    chans = []
    for ch in ["file_dapi", "file_tubulin", "file_actin"]:
        a = np.array(Image.open(Path("data/images") / r[ch])).astype(np.float32)
        lo, hi = np.percentile(a, [1, 99])
        chans.append(np.clip((a - lo) / max(hi - lo, 1), 0, 1))
    gray = np.mean(chans, axis=0)
    x = torch.tensor(np.stack([gray, gray, gray]), dtype=torch.float32)
    return torch.nn.functional.interpolate(
        x.unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False)[0]


def main():
    print("loading grayscale images...")
    X = torch.stack([load_gray(r) for r in rows])
    print("loaded", tuple(X.shape))
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Identity()
    model = model.to(device).eval()
    embs = []
    with torch.no_grad():
        for i in range(0, len(X), 32):
            embs.append(model(X[i:i + 32].to(device)).cpu().numpy())
    emb = np.concatenate(embs)
    print("embeddings", emb.shape)
    yt_all, yp_all = [], []
    for held in sorted(set(compounds)):
        tr, te = compounds != held, compounds == held
        scaler = StandardScaler().fit(emb[tr])
        clf = LogisticRegression(max_iter=1000, C=1.0)
        clf.fit(scaler.transform(emb[tr]), y[tr])
        yp_all.append(clf.predict(scaler.transform(emb[te])))
        yt_all.append(y[te])
    yt, yp = np.concatenate(yt_all), np.concatenate(yp_all)
    print("grayscale macro-F1:", round(f1_score(yt, yp, average="macro"), 3))
    print("grayscale balanced accuracy:",
          round(balanced_accuracy_score(yt, yp), 3))
    print("3-channel baseline to compare: macro-F1 0.584, balanced accuracy 0.575")


if __name__ == "__main__":
    main()
