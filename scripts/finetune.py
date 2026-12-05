"""Full fine-tuning baseline.

The recipe was fixed before looking at test numbers and not tuned afterwards:
AdamW, lr 1e-3 for the new head and 10x lower for the backbone, 5 warmup
epochs then cosine, label smoothing 0.1, 30 epochs on all 2040 trainval images.
Ran on CPU, so it is a small model on purpose.

    python scripts/finetune.py --backbone mnv3_in21k --epochs 30
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flowerclf import backbones  # noqa: E402
from flowerclf.data import (REPO, Flowers102, default_image_dir, eval_transform,  # noqa: E402
                            read_split, set_seed, train_transform)
from flowerclf.metrics import ece, mean_per_class_acc, nll, top_k  # noqa: E402


def lr_at(epoch, total, warmup):
    if epoch < warmup:
        return (epoch + 1) / warmup
    p = (epoch - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * p))


@torch.inference_mode()
def predict(model, loader, flip=True):
    model.eval()
    out, ys = [], []
    for x, y in loader:
        z = model(x)
        if flip:
            z = 0.5 * (z + model(x.flip(3)))
        out.append(z)
        ys.append(y)
    return torch.cat(out).numpy(), torch.cat(ys).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="mnv3_in21k")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--backbone-lr-mult", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--image-dir", default=default_image_dir())
    args = ap.parse_args()
    set_seed(args.seed)

    model = backbones.create(args.backbone, num_classes=102)
    mean, std = backbones.norm_stats(args.backbone)
    head = model.get_classifier()
    head_ids = {id(p) for p in head.parameters()}
    params = [
        {"params": [p for p in model.parameters() if id(p) not in head_ids], "lr": args.lr * args.backbone_lr_mult},
        {"params": list(head.parameters()), "lr": args.lr},
    ]
    for g in params:
        g["base_lr"] = g["lr"]
    opt = torch.optim.AdamW(params, weight_decay=args.wd)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)

    f_tv, y_tv = read_split("trainval")
    f_te, y_te = read_split("test")
    train_dl = DataLoader(Flowers102(args.image_dir, f_tv, y_tv, train_transform(mean, std)),
                          batch_size=args.bs, shuffle=True, num_workers=args.workers, drop_last=True,
                          persistent_workers=args.workers > 0)
    test_dl = DataLoader(Flowers102(args.image_dir, f_te, y_te, eval_transform(mean, std)),
                         batch_size=64, num_workers=args.workers)

    out_dir = REPO / "results" / "finetune"
    out_dir.mkdir(parents=True, exist_ok=True)
    log = []
    t_start = time.time()
    for ep in range(args.epochs):
        model.train()
        scale = lr_at(ep, args.epochs, args.warmup)
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * scale
        t0, tot, correct, n = time.time(), 0.0, 0, 0
        for x, y in train_dl:
            z = model(x)
            loss = crit(z, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
            correct += (z.argmax(1) == y).sum().item()
            n += len(y)
        log.append(dict(epoch=ep + 1, lr_scale=scale, loss=tot / n, train_acc=correct / n,
                        seconds=time.time() - t0))
        print(f"ep {ep+1:2d}  loss {tot/n:.3f}  train acc {correct/n*100:5.1f}  "
              f"{time.time()-t0:.0f}s", flush=True)
        json.dump(log, open(out_dir / f"{args.backbone}_log.json", "w"), indent=0)

    torch.save(model.state_dict(), REPO / "features" / f"{args.backbone}_finetuned.pt")
    z, y = predict(model, test_dl)
    np.save(REPO / "features" / f"{args.backbone}_finetuned_test_logits.npy", z.astype(np.float32))
    p = torch.softmax(torch.from_numpy(z), 1).numpy()
    res = dict(backbone=args.backbone, args=vars(args), top1=top_k(z, y), top5=top_k(z, y, 5),
               mean_class_acc=mean_per_class_acc(z.argmax(1), y), nll=nll(z, y), ece=ece(p, y),
               train_minutes=(time.time() - t_start) / 60)
    json.dump(res, open(out_dir / f"{args.backbone}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "args"}, indent=1))


if __name__ == "__main__":
    main()
