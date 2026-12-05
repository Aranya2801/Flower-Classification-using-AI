import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

REPO = Path(__file__).resolve().parent.parent
SPLITS = REPO / "data" / "splits"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def class_names():
    return [l.strip() for l in open(SPLITS / "classes.txt")]


def read_split(name):
    """Returns (filenames, labels) for 'trainval' or 'test'. Labels are 0..101."""
    files, labels = [], []
    for line in open(SPLITS / f"{name}.txt"):
        f, y = line.split()
        files.append(f)
        labels.append(int(y))
    return files, np.array(labels)


def dev_split(labels, n_dev=4, seed=0):
    """Hold out n_dev images per class from trainval for picking hyperparameters
    and fitting the temperature. The official setid.mat train/val boundary isn't
    used here (see README), so this is my own split, fixed by the seed."""
    rng = np.random.RandomState(seed)
    fit, dev = [], []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        dev.extend(idx[:n_dev])
        fit.extend(idx[n_dev:])
    return np.sort(fit), np.sort(dev)


def eval_transform(mean=IMAGENET_MEAN, std=IMAGENET_STD, size=224, resize=256):
    return T.Compose([
        T.Resize(resize, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(size),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])


def train_transform(mean=IMAGENET_MEAN, std=IMAGENET_STD, size=224):
    # kept fairly mild on purpose, flowers are often identified by colour
    # so no hue jitter
    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.35, 1.0), interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.2, 0.2, 0.1),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])


class Flowers102(Dataset):
    def __init__(self, image_dir, files, labels, transform):
        self.image_dir = Path(image_dir)
        self.files = list(files)
        self.labels = np.asarray(labels)
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = Image.open(self.image_dir / self.files[i]).convert("RGB")
        return self.transform(img), int(self.labels[i])


def default_image_dir():
    return os.environ.get("FLOWERS_JPG", str(REPO / "data" / "jpg"))


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
