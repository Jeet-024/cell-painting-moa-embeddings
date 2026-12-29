"""Leave-one-compound-out kNN retrieval on pretrained embeddings.

For each held-out compound, rank training fields of view by cosine
similarity in embedding space and measure how many of the top k share
the held-out compound's mechanism. Neighbours can never be the same
compound, so this measures whether the embedding space itself is
organised by biology.
"""
import csv

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler


def main():
    rows = list(csv.DictReader(open("data/manifest.csv")))
    X = np.load("data/embeddings_resnet18.npy")
    y = np.array([r["moa"] for r in rows])
    compounds = np.array([r["compound"] for r in rows])
    for k in [1, 5, 10]:
        hits = []
        for c in sorted(set(compounds)):
            tr, te = compounds != c, compounds == c
            scaler = StandardScaler().fit(X[tr])
            sims = cosine_similarity(scaler.transform(X[te]),
                                     scaler.transform(X[tr]))
            topk = np.argsort(-sims, axis=1)[:, :k]
            hits.append((y[tr][topk] == y[te][:, None]).mean())
        print(f"precision@{k}:", round(float(np.mean(hits)), 3))


if __name__ == "__main__":
    main()
