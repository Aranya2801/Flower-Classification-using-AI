"""How many of the 102 flower classes are already ImageNet classes?

Matches each flower name against the lemmas of every ImageNet-1k and
ImageNet-22k synset (timm ships the synset descriptions, so this runs offline).

exact:   a synset lemma is the flower name ("petunia" == "petunia")
partial: every word of the flower name shows up in one lemma
         ("bird of paradise" ~ "bird of paradise flower")
Partial hits were spot-checked by hand, they are mostly real but not always
the same plant, so the exact count is the number I trust.

If per-class test logits from a 1k and a 22k model are given, it also compares
how much the 22k model gains on overlapping vs non-overlapping classes.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
from timm.data import ImageNetInfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flowerclf.data import REPO, class_names, read_split  # noqa: E402


def norm(s):
    s = s.lower().replace("-", " ").replace("'", "")
    return re.sub(r"\s+", " ", s).strip()


def lemmas(subset):
    info = ImageNetInfo(subset)
    out = []
    for i in range(info.num_classes()):
        d = info.index_to_description(i, detailed=True)
        names = d.split(":")[0]
        out.append([norm(x) for x in names.split(",")])
    return out


def match(name, lem_lists):
    n = norm(name)
    words = set(n.split())
    exact, partial = None, None
    for i, lems in enumerate(lem_lists):
        for l in lems:
            if l == n:
                return i, None
            if partial is None and words <= set(l.split()):
                partial = (i, l)
    return exact, partial


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logits-1k", default=str(REPO / "features" / "swin_t_in1k_test_logits.npy"))
    ap.add_argument("--logits-22k", default=str(REPO / "features" / "swin_t_in22k_test_logits.npy"))
    args = ap.parse_args()

    names = class_names()
    l1k = lemmas("imagenet-1k")
    l22k = lemmas("imagenet-22k")
    rows = []
    for c, n in enumerate(names):
        e1, p1 = match(n, l1k)
        e22, p22 = match(n, l22k)
        rows.append(dict(cls=c, name=n,
                         in1k="exact" if e1 is not None else ("partial" if p1 else ""),
                         in22k="exact" if e22 is not None else ("partial" if p22 else ""),
                         in22k_partial_lemma=p22[1] if (e22 is None and p22) else ""))
    out = REPO / "results" / "label_overlap.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summ = {k: {v: sum(r[k] == v for r in rows) for v in ["exact", "partial", ""]} for k in ["in1k", "in22k"]}

    if Path(args.logits_1k).exists() and Path(args.logits_22k).exists():
        _, y = read_split("test")
        p1 = np.load(args.logits_1k).argmax(1)
        p22 = np.load(args.logits_22k).argmax(1)
        acc1 = np.array([(p1[y == c] == c).mean() for c in range(102)])
        acc22 = np.array([(p22[y == c] == c).mean() for c in range(102)])
        seen = np.array([r["in22k"] == "exact" for r in rows])
        summ["swin_t_gain_by_overlap"] = dict(
            exact_in22k=dict(n=int(seen.sum()), acc_1k=float(acc1[seen].mean()), acc_22k=float(acc22[seen].mean())),
            not_exact=dict(n=int((~seen).sum()), acc_1k=float(acc1[~seen].mean()), acc_22k=float(acc22[~seen].mean())),
        )
    json.dump(summ, open(REPO / "results" / "label_overlap_summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
