"""Classify your own flower photos.

Default model is the best one from the study: frozen Swin-T (ImageNet-22k)
features + the logistic regression probe saved in results/probes/. The
backbone weights download from GitHub on first use (about 110 MB).

    python scripts/predict.py photo.jpg
    python scripts/predict.py a.jpg b.jpg --backbone mnv3_in21k --top 5
    python scripts/predict.py photo.jpg --finetuned features/mnv3_in21k_finetuned.pt --backbone mnv3_in21k
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flowerclf import backbones  # noqa: E402
from flowerclf.data import REPO, class_names, eval_transform  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--backbone", default="swin_t_in22k")
    ap.add_argument("--finetuned", default=None, help="state dict from finetune.py instead of a probe")
    ap.add_argument("--top", type=int, default=3)
    args = ap.parse_args()

    names = class_names()
    tf = eval_transform(*backbones.norm_stats(args.backbone))
    if args.finetuned:
        model = backbones.create(args.backbone, num_classes=102)
        model.load_state_dict(torch.load(args.finetuned, map_location="cpu"))
        T = 1.0
    else:
        model = backbones.create(args.backbone)
        pr = np.load(REPO / "results" / "probes" / f"{args.backbone}.npz")
        info = json.load(open(REPO / "results" / "linear_probe" / f"{args.backbone}.json"))
        # a temperature stuck at the grid edge is meaningless (see metrics.fit_temperature)
        T = 1.0 if info.get("temperature_at_grid_edge") else float(pr["temperature"])
    model.eval()

    for path in args.images:
        x = tf(Image.open(path).convert("RGB"))[None]
        with torch.inference_mode():
            out = 0.5 * (model(x) + model(x.flip(3)))
        if args.finetuned:
            z = out[0].numpy()
        else:
            f = (out[0].numpy() - pr["mean"]) / pr["scale"]
            z = np.full(102, -1e4)
            z[pr["classes"]] = pr["coef"] @ f + pr["intercept"]
        p = torch.softmax(torch.from_numpy(z / T), 0)
        conf, idx = p.topk(args.top)
        print(path)
        for c, i in zip(conf, idx):
            print(f"  {c.item()*100:5.1f}%  {names[i]}")


if __name__ == "__main__":
    main()
