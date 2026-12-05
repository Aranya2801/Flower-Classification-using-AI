import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flowerclf.data import class_names, dev_split, read_split  # noqa: E402
from flowerclf.metrics import ece, fit_temperature, mean_per_class_acc, top_k  # noqa: E402
from flowerclf.probe import ncm_logits  # noqa: E402


def test_split_sizes_match_official_protocol():
    f_tv, y_tv = read_split("trainval")
    f_te, y_te = read_split("test")
    assert len(f_tv) == 2040 and len(f_te) == 6149
    assert not set(f_tv) & set(f_te)
    assert np.all(np.bincount(y_tv, minlength=102) == 20)
    assert y_te.min() == 0 and y_te.max() == 101
    assert len(class_names()) == 102


def test_dev_split_is_stratified_and_disjoint():
    _, y = read_split("trainval")
    fit, dev = dev_split(y, n_dev=4, seed=0)
    assert len(set(fit) & set(dev)) == 0
    assert np.all(np.bincount(y[dev], minlength=102) == 4)
    fit2, _ = dev_split(y, n_dev=4, seed=0)
    assert np.array_equal(fit, fit2)


def test_metrics_on_toy_input():
    logits = torch.tensor([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0], [1.0, 0.0, 2.5]])
    y = torch.tensor([0, 2, 2])
    assert abs(top_k(logits, y) - 2 / 3) < 1e-6
    assert top_k(logits, y, k=2) == 1.0
    assert abs(mean_per_class_acc([0, 1, 2], [0, 2, 2]) - 0.75) < 1e-6


def test_ece_zero_when_confidence_matches_accuracy():
    # every prediction has confidence 0.5 and half of them are right
    probs = np.array([[0.5, 0.3, 0.2]] * 4)
    y = np.array([0, 0, 1, 2])
    assert ece(probs, y) < 1e-9


def test_temperature_recovers_scale():
    rng = np.random.RandomState(0)
    true = rng.randn(4000, 10) * 2
    y = np.array([rng.choice(10, p=np.exp(r) / np.exp(r).sum()) for r in true])
    T = fit_temperature(true * 3.0, y)
    assert 2.6 < T < 3.4


def test_ncm_separates_easy_clusters():
    rng = np.random.RandomState(0)
    centers = rng.randn(102, 16) * 5
    ytr = np.repeat(np.arange(102), 3)
    Xtr = centers[ytr] + rng.randn(len(ytr), 16)
    yte = np.arange(102)
    Xte = centers + rng.randn(102, 16)
    assert (ncm_logits(Xtr, ytr, Xte).argmax(1) == yte).mean() > 0.95
