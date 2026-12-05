"""Extract frozen (pooled, pre-classifier) features for every image.

Decoding jpegs was slower than the forward pass for the small models on my
laptop, so the 224 centre crops are decoded once into a uint8 cache and reused
for every backbone.

    python scripts/extract_features.py --backbones resnet50_a1 swin_t_in22k
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flowerclf import backbones  # noqa: E402
from flowerclf.data import REPO, default_image_dir, read_split  # noqa: E402
from torchvision import transforms as T  # noqa: E402


def build_cache(image_dir, out):
    files = read_split("trainval")[0] + read_split("test")[0]
    tf = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224)])
    arr = np.lib.format.open_memmap(out, mode="w+", dtype=np.uint8, shape=(len(files), 224, 224, 3))
    t0 = time.time()
    for i, f in enumerate(files):
        arr[i] = np.asarray(tf(Image.open(Path(image_dir) / f).convert("RGB")))
        if i % 1000 == 0:
            print(f"  cached {i}/{len(files)}  {time.time() - t0:.0f}s", flush=True)
    arr.flush()
    with open(str(out) + ".files", "w") as fh:
        fh.write("\n".join(files))


@torch.inference_mode()
def extract(name, crops, batch_size=64, flip=True):
    model = backbones.create(name).eval()
    mean, std = backbones.norm_stats(name)
    mean = torch.tensor(mean).view(1, 3, 1, 1)
    std = torch.tensor(std).view(1, 3, 1, 1)
    feats, feats_flip = [], []
    t0 = time.time()
    for s in range(0, len(crops), batch_size):
        x = torch.from_numpy(np.array(crops[s:s + batch_size])).permute(0, 3, 1, 2).float() / 255
        x = (x - mean) / std
        feats.append(model(x).numpy().astype(np.float32))
        if flip:
            feats_flip.append(model(x.flip(3)).numpy().astype(np.float32))
        if s % (batch_size * 20) == 0:
            done = s + len(x)
            print(f"  {name}: {done}/{len(crops)}  {done / (time.time() - t0):.1f} img/s", flush=True)
    out = {"feats": np.concatenate(feats)}
    if flip:
        out["feats_flip"] = np.concatenate(feats_flip)
    return out, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+", default=list(backbones.BACKBONES))
    ap.add_argument("--image-dir", default=default_image_dir())
    ap.add_argument("--out", default=str(REPO / "features"))
    ap.add_argument("--no-flip", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    cache = out / "center224_uint8.npy"
    if not cache.exists():
        print("building image cache ...")
        build_cache(args.image_dir, cache)
    crops = np.load(cache, mmap_mode="r")
    n_trainval = len(read_split("trainval")[0])

    for name in args.backbones:
        dst = out / f"{name}.npz"
        if dst.exists():
            print(f"skip {name}, already have {dst.name}")
            continue
        d, secs = extract(name, crops, flip=not args.no_flip)
        np.savez(dst, n_trainval=n_trainval, seconds=secs, **d)
        print(f"saved {dst.name}  dim={d['feats'].shape[1]}  {secs / 60:.1f} min")


if __name__ == "__main__":
    main()
