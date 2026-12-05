"""Download Oxford Flowers-102 and check the split files in data/splits.

    python scripts/prepare_data.py            # downloads to data/
    python scripts/prepare_data.py --jpg-dir /some/folder/jpg   # already have the images

data/splits/trainval.txt is the official train+val set (trnid + valid in
setid.mat, 20 images per class) and test.txt is the official tstid set (6149).
If setid.mat is around, this script checks both files against it.
"""
import argparse
import sys
import tarfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flowerclf.data import REPO, read_split  # noqa: E402

BASE = "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/"
FILES = ["102flowers.tgz", "imagelabels.mat", "setid.mat"]


def download(dst):
    dst.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        if (dst / f).exists():
            continue
        print("downloading", f)
        urllib.request.urlretrieve(BASE + f, dst / f)
    if not (dst / "jpg").exists():
        print("extracting images ...")
        with tarfile.open(dst / "102flowers.tgz") as t:
            t.extractall(dst)


def check(data_dir, jpg_dir):
    f_tv, y_tv = read_split("trainval")
    f_te, y_te = read_split("test")
    missing = [f for f in f_tv + f_te if not (jpg_dir / f).exists()]
    print(f"images found: {len(f_tv) + len(f_te) - len(missing)} / {len(f_tv) + len(f_te)}")
    if missing:
        print("missing e.g.", missing[:3])

    try:
        from scipy.io import loadmat
    except ImportError:
        return
    if (data_dir / "imagelabels.mat").exists():
        lab = loadmat(data_dir / "imagelabels.mat")["labels"][0]
        bad = sum(lab[int(f[6:11]) - 1] - 1 != y for f, y in zip(f_tv + f_te, list(y_tv) + list(y_te)))
        print("labels vs imagelabels.mat:", "ok" if bad == 0 else f"{bad} mismatches")
    if (data_dir / "setid.mat").exists():
        s = loadmat(data_dir / "setid.mat")
        tv = set(s["trnid"][0]) | set(s["valid"][0])
        te = set(s["tstid"][0])
        ok_tv = tv == {int(f[6:11]) for f in f_tv}
        ok_te = te == {int(f[6:11]) for f in f_te}
        print("split vs setid.mat:", "ok" if ok_tv and ok_te else "DIFFERENT")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--jpg-dir", default=None, help="skip the download and use these images")
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    if args.jpg_dir is None:
        download(data_dir)
        jpg = data_dir / "jpg"
    else:
        jpg = Path(args.jpg_dir)
    check(data_dir, jpg)
    print(f"\nset FLOWERS_JPG={jpg} if it is not {REPO / 'data' / 'jpg'}")


if __name__ == "__main__":
    main()
