"""Leave-one-compound-out baseline on pretrained embeddings.

For each compound in turn, hide all its fields of view, train logistic
regression on the other compounds, and predict the hidden compound's
mechanism. Compound-disjoint by construction: no compound is ever in
both train and test, so the score cannot be inflated by memorising a
compound's appearance.
"""
import csv

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score,
                             classification_report, f1_score)
from sklearn.preprocessing import StandardScaler


def main():
    rows = list(csv.DictReader(open("data/manifest.csv")))
    X = np.load("data/embeddings_resnet18.npy")
    y = np.array([r["moa"] for r in rows])
    compounds = np.array([r["compound"] for r in rows])
    print(X.shape, len(set(compounds)), "compounds,",
          len(set(y)), "classes")
    y_true, y_pred = [], []
    for c in sorted(set(compounds)):
        tr, te = compounds != c, compounds == c
        scaler = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=1000, C=1.0)
        clf.fit(scaler.transform(X[tr]), y[tr])
        y_pred.extend(clf.predict(scaler.transform(X[te])))
        y_true.extend(y[te])
    print("macro-F1:", round(f1_score(y_true, y_pred, average="macro"), 3))
    print("balanced accuracy:",
          round(balanced_accuracy_score(y_true, y_pred), 3))
    print(classification_report(y_true, y_pred, zero_division=0))


if __name__ == "__main__":
    main()
