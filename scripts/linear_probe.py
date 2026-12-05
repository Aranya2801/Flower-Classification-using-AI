"""Linear probe + simple non-parametric baselines on frozen features.

For each backbone:
  1. pick C for logistic regression on my dev split (16 fit / 4 dev per class)
  2. refit on all 20 trainval images per class with that C
  3. evaluate on the 6149 official test images
Temperature for the calibration numbers comes from the dev-split model.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import softmax

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flowerclf.data import REPO, dev_split  # noqa: E402
from flowerclf.metrics import ece, fit_temperature, mean_per_class_acc, nll, top_k  # noqa: E402
from flowerclf.probe import (FEAT_DIR, LogRegProbe, knn_predict, load_features,  # noqa: E402
                             ncm_logits, test_view, train_views)

C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]


def run(name):
    F = load_features(name)
    fit_idx, dev_idx = dev_split(F["y_tv"])
    Xf, yf = train_views(F, fit_idx)
    Xd = 0.5 * (F["tv"][dev_idx] + F["tv_flip"][dev_idx])
    yd = F["y_tv"][dev_idx]

    sweep = []
    for C in C_GRID:
        p = LogRegProbe(C).fit(Xf, yf)
        z = p.logits(Xd)
        sweep.append(dict(C=C, dev_acc=top_k(z, yd), dev_nll=nll(z, yd), _z=z))
    best = max(sweep, key=lambda r: (round(r["dev_acc"], 4), -r["dev_nll"]))
    T = fit_temperature(best["_z"], yd)

    all_idx = np.arange(len(F["y_tv"]))
    Xtv, ytv = train_views(F, all_idx)
    Xte, yte = test_view(F), F["y_te"]
    t0 = time.time()
    probe = LogRegProbe(best["C"]).fit(Xtv, ytv)
    fit_secs = time.time() - t0
    z = probe.logits(Xte)
    np.save(FEAT_DIR / f"{name}_test_logits.npy", z.astype(np.float32))
    # small enough to commit, predict.py uses these
    pdir = REPO / "results" / "probes"
    pdir.mkdir(exist_ok=True)
    np.savez(pdir / f"{name}.npz", mean=probe.scaler.mean_, scale=probe.scaler.scale_,
             coef=probe.clf.coef_.astype(np.float32), intercept=probe.clf.intercept_,
             classes=probe.clf.classes_, temperature=T)

    # same thing, but with C picked by dev NLL instead of dev accuracy
    best_nll = min(sweep, key=lambda r: r["dev_nll"])
    if best_nll["C"] == best["C"]:
        z_n = z
    else:
        z_n = LogRegProbe(best_nll["C"]).fit(Xtv, ytv).logits(Xte)

    p_raw, p_ts = softmax(z, 1), softmax(z / T, 1)
    ncm_acc = top_k(ncm_logits(Xtv, ytv, Xte), yte)
    knn_acc = float((knn_predict(Xtv, ytv, Xte, k=10) == yte).mean())
    res = dict(
        backbone=name,
        dim=int(Xte.shape[1]),
        best_C=best["C"],
        dev_acc=best["dev_acc"],
        top1=top_k(z, yte),
        top5=top_k(z, yte, 5),
        mean_class_acc=mean_per_class_acc(z.argmax(1), yte),
        nll=nll(z, yte),
        ece=ece(p_raw, yte),
        temperature=T,
        # dev set classified perfectly -> NLL has no minimum, T is just the grid edge
        temperature_at_grid_edge=bool(T <= 0.05 * 1.1),
        nll_ts=nll(z / T, yte),
        ece_ts=ece(p_ts, yte),
        nllC=best_nll["C"],
        nllC_top1=top_k(z_n, yte),
        nllC_nll=nll(z_n, yte),
        nllC_ece=ece(softmax(z_n, 1), yte),
        ncm_top1=ncm_acc,
        knn10_top1=knn_acc,
        extract_minutes=F["seconds"] / 60,
        probe_fit_seconds=fit_secs,
        sweep=[{k: v for k, v in r.items() if k != "_z"} for r in sweep],
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+", default=None)
    args = ap.parse_args()
    names = args.backbones or sorted(p.stem for p in FEAT_DIR.glob("*.npz"))
    out = REPO / "results" / "linear_probe"
    out.mkdir(parents=True, exist_ok=True)
    for n in names:
        r = run(n)
        json.dump(r, open(out / f"{n}.json", "w"), indent=1)
        print(f"{n:16s} C={r['best_C']:<6} top1={r['top1']*100:.2f}  top5={r['top5']*100:.2f}  "
              f"ncm={r['ncm_top1']*100:.2f}  knn={r['knn10_top1']*100:.2f}  "
              f"ece {r['ece']*100:.1f} -> {r['ece_ts']*100:.1f} (T={r['temperature']:.2f})  "
              f"| nll-picked C={r['nllC']}: top1={r['nllC_top1']*100:.2f} ece={r['nllC_ece']*100:.1f}", flush=True)


if __name__ == "__main__":
    main()
