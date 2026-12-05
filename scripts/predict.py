"""Classify your own flower photo with the fine-tuned MobileNetV3 (ImageNet-21k pretrained).

    python scripts/predict.py path/to/photo.jpg
    python scripts/predict.py photo.jpg --weights features/mnv3_in21k_finetuned.pt --top 5
"""
import argparse
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flowerclf import backbones  # noqa: E402
from flowerclf.data import REPO, class_names, eval_transform  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--backbone", default="mnv3_in21k")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--top", type=int, default=3)
    args = ap.parse_args()

    weights = args.weights or REPO / "features" / f"{args.backbone}_finetuned.pt"
    model = backbones.create(args.backbone, num_classes=102)
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.eval()
    tf = eval_transform(*backbones.norm_stats(args.backbone))
    names = class_names()

    for path in args.images:
        x = tf(Image.open(path).convert("RGB"))[None]
        with torch.inference_mode():
            p = torch.softmax(0.5 * (model(x) + model(x.flip(3))), 1)[0]
        conf, idx = p.topk(args.top)
        print(path)
        for c, i in zip(conf, idx):
            print(f"  {c.item()*100:5.1f}%  {names[i]}")


if __name__ == "__main__":
    main()
