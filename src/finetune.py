"""Fine-tune ResNet-18 (last block + head) under leave-one-compound-out.

Same compound-disjoint design as the pretrained baseline: for each of the
38 compounds, train on the other 37 and test on the held-out compound.
Only layer4 and a new 12-class head are trained (AdamW, lr 1e-4, 8 epochs,
flip augmentation, seed 42) so the small dataset does not destroy the
pretrained features. Each fold checkpoints to Drive so a disconnect
resumes instead of restarting.

Result (one replicate, 408 fields of view): macro-F1 0.748, balanced
accuracy 0.740, vs pretrained baseline 0.584 / 0.575.
"""
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, f1_score
from torchvision import models

rows = list(csv.DictReader(open("data/manifest.csv")))
classes = sorted({r["moa"] for r in rows})
cls_idx = {c: i for i, c in enumerate(classes)}
device = "cuda"


def load_fov(r):
    chans = []
    for ch in ["file_dapi", "file_tubulin", "file_actin"]:
        a = np.array(Image.open(Path("data/images") / r[ch])).astype(np.float32)
        lo, hi = np.percentile(a, [1, 99])
        chans.append(np.clip((a - lo) / max(hi - lo, 1), 0, 1))
    x = torch.tensor(np.stack(chans), dtype=torch.float32)
    return torch.nn.functional.interpolate(
        x.unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False)[0]


def train_fold(X, y, compounds, held_out, epochs=8):
    torch.manual_seed(42)
    tr, te = compounds != held_out, compounds == held_out
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    for p in model.parameters():
        p.requires_grad = False
    for p in model.layer4.parameters():
        p.requires_grad = True
    model.fc = nn.Linear(512, len(classes))
    model = model.to(device)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-4, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    Xtr, ytr = X[tr], torch.tensor(y[tr])
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 32):
            idx = perm[i:i + 32]
            batch = Xtr[idx].clone()
            for j in range(len(batch)):
                if torch.rand(1) < 0.5:
                    batch[j] = torch.flip(batch[j], dims=[2])
                if torch.rand(1) < 0.5:
                    batch[j] = torch.flip(batch[j], dims=[1])
            batch, labels = batch.to(device), ytr[idx].to(device)
            opt.zero_grad()
            loss = loss_fn(model(batch), labels)
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        preds = model(X[te].to(device)).argmax(1).cpu().numpy()
    return y[te], preds


def main():
    print("loading images...")
    X = torch.stack([load_fov(r) for r in rows])
    y = np.array([cls_idx[r["moa"]] for r in rows])
    compounds = np.array([r["compound"] for r in rows])
    print("loaded", tuple(X.shape))
    ckpt = Path("/content/drive/MyDrive/cell-painting/finetune_folds.json")
    done = json.loads(ckpt.read_text()) if ckpt.exists() else {}
    print("already done:", len(done), "of 38")
    t0 = time.time()
    for n, held in enumerate(sorted(set(compounds)), 1):
        if held in done:
            continue
        yt, yp = train_fold(X, y, compounds, held)
        done[held] = {"y_true": yt.tolist(), "y_pred": yp.tolist()}
        ckpt.write_text(json.dumps(done))
        print(f"{n}/38 {held} saved, elapsed {round((time.time()-t0)/60,1)} min",
              flush=True)
    if len(done) == 38:
        yt = np.concatenate([done[c]["y_true"] for c in sorted(done)])
        yp = np.concatenate([done[c]["y_pred"] for c in sorted(done)])
        print("fine-tuned macro-F1:", round(f1_score(yt, yp, average="macro"), 3))
        print("fine-tuned balanced accuracy:",
              round(balanced_accuracy_score(yt, yp), 3))
        print("baseline to beat: macro-F1 0.584, balanced accuracy 0.575")


if __name__ == "__main__":
    main()
