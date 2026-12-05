import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .data import REPO, read_split

FEAT_DIR = REPO / "features"


def load_features(name, feat_dir=FEAT_DIR):
    """Returns dict with trainval/test features (centre crop and flipped) and labels."""
    d = np.load(Path(feat_dir) / f"{name}.npz")
    n = int(d["n_trainval"])
    f, ff = d["feats"], d["feats_flip"]
    _, y_tv = read_split("trainval")
    _, y_te = read_split("test")
    return dict(
        tv=f[:n], tv_flip=ff[:n], te=f[n:], te_flip=ff[n:],
        y_tv=y_tv, y_te=y_te, seconds=float(d["seconds"]),
    )


def train_views(F, idx):
    """Both the centre crop and its mirror image go in as training samples."""
    X = np.concatenate([F["tv"][idx], F["tv_flip"][idx]])
    y = np.concatenate([F["y_tv"][idx], F["y_tv"][idx]])
    return X, y


def test_view(F, which="te"):
    return 0.5 * (F[which] + F[which + "_flip"])


class LogRegProbe:
    """Standardise features, then multinomial logistic regression (L-BFGS)."""

    def __init__(self, C=1.0, max_iter=1000):
        self.C = C
        self.max_iter = max_iter

    def fit(self, X, y):
        self.scaler = StandardScaler().fit(X)
        self.clf = LogisticRegression(C=self.C, max_iter=self.max_iter, tol=1e-4)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.clf.fit(self.scaler.transform(X), y)
        return self

    def logits(self, X):
        z = self.clf.decision_function(self.scaler.transform(X))
        # LogisticRegression only knows the classes it saw; scatter into 102 columns
        out = np.full((len(X), 102), -1e4, dtype=np.float64)
        out[:, self.clf.classes_] = z
        return out


def l2n(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True).clip(1e-8)


def ncm_logits(Xtr, ytr, Xte, scale=1.0):
    """Nearest class mean with cosine similarity. Features are centred on the
    training mean first, which helps a lot for the ReLU-ish CNN features."""
    mu = Xtr.mean(0, keepdims=True)
    Xtr = l2n(Xtr - mu)
    Xte = l2n(Xte - mu)
    protos = np.stack([Xtr[ytr == c].mean(0) for c in range(102)])
    return scale * Xte @ l2n(protos).T


def knn_predict(Xtr, ytr, Xte, k=10):
    mu = Xtr.mean(0, keepdims=True)
    Xtr = l2n(Xtr - mu)
    Xte = l2n(Xte - mu)
    preds = []
    for s in range(0, len(Xte), 1024):
        sim = Xte[s:s + 1024] @ Xtr.T
        nn = np.argsort(-sim, axis=1)[:, :k]
        votes = np.zeros((len(nn), 102))
        w = np.take_along_axis(sim, nn, 1)
        for j in range(k):
            np.add.at(votes, (np.arange(len(nn)), ytr[nn[:, j]]), np.exp(w[:, j] / 0.07))
        preds.append(votes.argmax(1))
    return np.concatenate(preds)
