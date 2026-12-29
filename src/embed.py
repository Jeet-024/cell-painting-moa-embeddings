"""Extract pretrained ResNet-18 embeddings for manifest fields of view.

Each field of view has 3 channel images (DNA, tubulin, actin). They are
stacked as the 3 input channels, percentile-normalised per channel so
bright plates do not dominate, resized to 224x224, and passed through an
ImageNet-pretrained ResNet-18 with the classification head removed.
Output: data/embeddings_resnet18.npy, shape (n_fields, 512).
No training happens here; this is the honest baseline representation.
"""
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import models


def load_fov(row, image_dir):
    chans = []
    for ch in ["file_dapi", "file_tubulin", "file_actin"]:
        a = np.array(Image.open(Path(image_dir) / row[ch])).astype(np.float32)
        lo, hi = np.percentile(a, [1, 99])
        chans.append(np.clip((a - lo) / max(hi - lo, 1), 0, 1))
    x = torch.tensor(np.stack(chans), dtype=torch.float32).unsqueeze(0)
    return torch.nn.functional.interpolate(
        x, size=(224, 224), mode="bilinear", align_corners=False)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Identity()
    model = model.to(device).eval()
    rows = list(csv.DictReader(open("data/manifest.csv")))
    embs = []
    with torch.no_grad():
        for i in range(0, len(rows), 32):
            batch = torch.cat([load_fov(r, "data/images")
                               for r in rows[i:i + 32]]).to(device)
            embs.append(model(batch).cpu().numpy())
            print(i + len(batch), "/", len(rows))
    embs = np.concatenate(embs)
    np.save("data/embeddings_resnet18.npy", embs)
    print("embeddings:", embs.shape)


if __name__ == "__main__":
    main()
