"""Few-shot curves: k images per class sampled from trainval, test on all 6149.

There is no validation data at k=1, so the logistic regression reuses the C
that the full-data probe picked for that backbone. That slightly favours the
probe at small k, keep it in mind when reading the plot.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flowerclf.data import REPO  # noqa: E402
from flowerclf.metrics import top_k  # noqa: E402
from flowerclf.probe import FEAT_DIR, LogRegProbe, load_features, ncm_logits, test_view, train_views  # noqa: E402

SHOTS = [1, 2, 4, 8, 16]


def sample(y, k, seed):
    rng = np.random.RandomState(1000 + seed)
    idx = []
    for c in range(102):
        cand = np.where(y == c)[0]
        idx.extend(rng.choice(cand, k, replace=False))
    return np.array(idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+", default=None)
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    names = args.backbones or sorted(p.stem for p in FEAT_DIR.glob("*.npz"))
    lp_dir = REPO / "results" / "linear_probe"
    out = REPO / "results" / "few_shot.json"
    # keep rows for backbones that aren't being re-run
    rows = [r for r in json.load(open(out)) if r["backbone"] not in names] if out.exists() else []
    for n in names:
        F = load_features(n)
        C = json.load(open(lp_dir / f"{n}.json"))["best_C"]
        Xte, yte = test_view(F), F["y_te"]
        for k in SHOTS:
            for s in range(args.seeds):
                idx = sample(F["y_tv"], k, s)
                X, y = train_views(F, idx)
                ncm = top_k(ncm_logits(X, y, Xte), yte)
                lr = top_k(LogRegProbe(C).fit(X, y).logits(Xte), yte)
                rows.append(dict(backbone=n, shots=k, seed=s, ncm=ncm, logreg=lr))
            r = [x for x in rows if x["backbone"] == n and x["shots"] == k]
            print(f"{n:16s} k={k:2d}  ncm {np.mean([x['ncm'] for x in r])*100:5.1f}  "
                  f"logreg {np.mean([x['logreg'] for x in r])*100:5.1f}", flush=True)
        json.dump(rows, open(out, "w"), indent=0)


if __name__ == "__main__":
    main()
