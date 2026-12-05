"""Where do the models go wrong?

- per-class accuracy and the most confused class pairs for a given set of test logits
- agreement between two models (are their mistakes the same images?)
- Grad-CAM on the fine-tuned network for a few right and wrong test images

    python scripts/error_analysis.py --logits features/swin_t_in22k_test_logits.npy --tag swin_t_in22k
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flowerclf.data import REPO, class_names, read_split  # noqa: E402


def confusion_report(z, y, names, top=15):
    pred = z.argmax(1)
    per_class = []
    for c in range(102):
        m = y == c
        per_class.append(dict(cls=c, name=names[c], n_test=int(m.sum()), acc=float((pred[m] == c).mean())))
    pairs = Counter((int(a), int(b)) for a, b in zip(y, pred) if a != b)
    worst_pairs = [dict(true=names[a], pred=names[b], count=n, true_id=a, pred_id=b)
                   for (a, b), n in pairs.most_common(top)]
    return per_class, worst_pairs


class GradCAM:
    def __init__(self, model, layer):
        self.model = model
        self.acts = None
        self.grads = None
        layer.register_forward_hook(lambda m, i, o: setattr(self, "acts", o))
        layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "grads", go[0]))

    def __call__(self, x, cls=None):
        self.model.eval()
        x = x.clone().requires_grad_(True)
        z = self.model(x)
        cls = z.argmax(1) if cls is None else torch.as_tensor(cls)
        self.model.zero_grad()
        z.gather(1, cls.view(-1, 1)).sum().backward()
        w = self.grads.mean((2, 3), keepdim=True)
        cam = torch.relu((w * self.acts).sum(1))
        cam = cam / cam.flatten(1).max(1).values.view(-1, 1, 1).clamp_min(1e-8)
        return cam.detach(), z.detach()


def gradcam_figure(backbone, out_png, n_right=4, n_wrong=4, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch.nn.functional as F
    from PIL import Image

    from flowerclf import backbones
    from flowerclf.data import default_image_dir, eval_transform

    model = backbones.create(backbone, num_classes=102)
    model.load_state_dict(torch.load(REPO / "features" / f"{backbone}_finetuned.pt", map_location="cpu"))
    layer = model.conv_head if hasattr(model, "conv_head") else model.stages[-1]
    cam = GradCAM(model, layer)
    mean, std = backbones.norm_stats(backbone)
    tf = eval_transform(mean, std)

    files, y = read_split("test")
    z = np.load(REPO / "features" / f"{backbone}_finetuned_test_logits.npy")
    pred = z.argmax(1)
    rng = np.random.RandomState(seed)
    right = rng.choice(np.where(pred == y)[0], n_right, replace=False)
    wrong = rng.choice(np.where(pred != y)[0], n_wrong, replace=False)
    names = class_names()
    idx = list(right) + list(wrong)

    fig, axes = plt.subplots(2, len(idx), figsize=(2.2 * len(idx), 5))
    for j, i in enumerate(idx):
        img = Image.open(Path(default_image_dir()) / files[i]).convert("RGB")
        x = tf(img)[None]
        c, _ = cam(x)
        c = F.interpolate(c[None], size=(224, 224), mode="bilinear", align_corners=False)[0, 0].numpy()
        show = (x[0].permute(1, 2, 0).numpy() * np.array(std) + np.array(mean)).clip(0, 1)
        axes[0, j].imshow(show)
        axes[1, j].imshow(show)
        axes[1, j].imshow(c, cmap="jet", alpha=0.45)
        ok = "OK" if i in right else "WRONG"
        axes[0, j].set_title(f"{ok}\ntrue: {names[y[i]]}\npred: {names[pred[i]]}", fontsize=7)
        for a in axes[:, j]:
            a.axis("off")
    plt.tight_layout()
    plt.savefig(out_png, dpi=130)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logits", nargs="+", required=True, help="one or two test-logit .npy files")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--gradcam", default=None, help="backbone name of a fine-tuned model")
    args = ap.parse_args()

    names = class_names()
    _, y = read_split("test")
    out = REPO / "results" / "errors"
    out.mkdir(parents=True, exist_ok=True)

    z = np.load(args.logits[0])
    per_class, pairs = confusion_report(z, y, names)
    with open(out / f"{args.tag}_per_class.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_class[0]))
        w.writeheader()
        w.writerows(sorted(per_class, key=lambda r: r["acc"]))
    summary = dict(n_errors=int((z.argmax(1) != y).sum()), worst_pairs=pairs,
                   worst_classes=sorted(per_class, key=lambda r: r["acc"])[:10],
                   classes_at_100=sum(r["acc"] == 1.0 for r in per_class))

    if len(args.logits) == 2:
        a = z.argmax(1) == y
        b = np.load(args.logits[1]).argmax(1) == y
        summary["agreement"] = dict(both_right=int((a & b).sum()), only_first=int((a & ~b).sum()),
                                    only_second=int((~a & b).sum()), both_wrong=int((~a & ~b).sum()),
                                    second=Path(args.logits[1]).name)
        # the two models make different mistakes, so try averaging their probabilities
        from scipy.special import softmax
        p_avg = 0.5 * (softmax(z, 1) + softmax(np.load(args.logits[1]), 1))
        summary["ensemble_top1"] = float((p_avg.argmax(1) == y).mean())
        summary["ensemble_errors"] = int((p_avg.argmax(1) != y).sum())
    json.dump(summary, open(out / f"{args.tag}_summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "worst_classes"}, indent=1))

    if args.gradcam:
        gradcam_figure(args.gradcam, REPO / "figures" / "gradcam.png")


if __name__ == "__main__":
    main()
