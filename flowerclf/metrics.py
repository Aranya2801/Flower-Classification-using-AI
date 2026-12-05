import numpy as np
import torch
import torch.nn.functional as F


def top_k(logits, y, k=1):
    logits = torch.as_tensor(logits)
    y = torch.as_tensor(y)
    pred = logits.topk(k, dim=1).indices
    return (pred == y[:, None]).any(1).float().mean().item()


def mean_per_class_acc(pred, y):
    pred, y = np.asarray(pred), np.asarray(y)
    return float(np.mean([(pred[y == c] == c).mean() for c in np.unique(y)]))


def ece(probs, y, n_bins=15):
    """Expected calibration error with equal-width confidence bins."""
    probs = np.asarray(probs)
    y = np.asarray(y)
    conf = probs.max(1)
    correct = (probs.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    err = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            err += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(err)


def reliability_bins(probs, y, n_bins=15):
    probs = np.asarray(probs)
    conf = probs.max(1)
    correct = (probs.argmax(1) == np.asarray(y)).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            rows.append((lo, hi, int(m.sum()), float(conf[m].mean()), float(correct[m].mean())))
    return rows


def nll(logits, y):
    return F.cross_entropy(torch.as_tensor(logits).float(), torch.as_tensor(y).long()).item()


def fit_temperature(logits, y, lo=0.05, hi=20.0):
    """1-D search over T on log scale minimising NLL. LBFGS kept giving me
    negative temperatures on a couple of runs so I just do a grid + refine.

    If every calibration example is classified correctly the NLL keeps going
    down as T -> 0, so the answer just sits on the lower edge of the grid.
    Callers can check for that with `t <= lo * 1.1`."""
    logits = torch.as_tensor(logits).float()
    y = torch.as_tensor(y).long()
    grid = np.exp(np.linspace(np.log(lo), np.log(hi), 200))
    losses = [F.cross_entropy(logits / t, y).item() for t in grid]
    best = grid[int(np.argmin(losses))]
    fine = np.linspace(best * 0.9, best * 1.1, 101)
    losses = [F.cross_entropy(logits / t, y).item() for t in fine]
    return float(fine[int(np.argmin(losses))])
