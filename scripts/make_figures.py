"""Turn the json results into the figures and the markdown tables used in the README."""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.special import softmax  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flowerclf.data import REPO, read_split  # noqa: E402
from flowerclf.metrics import reliability_bins  # noqa: E402

FIG = REPO / "figures"
RES = REPO / "results"
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

PRETTY = {
    "resnet50_gluon": "ResNet-50 (gluon, 1k)",
    "resnet50_a1": "ResNet-50 (RSB A1, 1k)",
    "effnet_b0": "EfficientNet-B0 (1k)",
    "mnv3_in1k": "MobileNetV3-L (1k)",
    "mnv3_in21k": "MobileNetV3-L (21k)",
    "mnv3_in21k_ft1k": "MobileNetV3-L (21k->1k)",
    "convnext_nano": "ConvNeXt-nano (1k)",
    "swin_t_in1k": "Swin-T (1k)",
    "swin_t_in22k": "Swin-T (22k)",
    "vit_b16_in21k": "ViT-B/16 (21k->1k)",
    "clip_b32_laion2b": "CLIP ViT-B/32 (LAION-2B)",
    "clip_b16_laion400m": "CLIP ViT-B/16 (LAION-400M)",
    "dinov2_s14": "DINOv2 ViT-S/14 (LVD-142M)",
}

PRETRAIN = {
    "clip_b32_laion2b": "LAION-2B image-text",
    "clip_b16_laion400m": "LAION-400M image-text",
    "dinov2_s14": "LVD-142M self-sup.",
}

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 150, "savefig.bbox": "tight",
})


def load_lp():
    return {p.stem: json.load(open(p)) for p in sorted((RES / "linear_probe").glob("*.json"))}


def fig_backbones(lp):
    names = sorted(lp, key=lambda n: lp[n]["top1"])
    y = np.arange(len(names))
    h = 0.26
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(names) + 1))
    for off, key, lab, col in [(h, "top1", "logistic regression", COLORS[0]),
                               (0, "knn10_top1", "10-NN", COLORS[1]),
                               (-h, "ncm_top1", "nearest class mean", COLORS[2])]:
        v = [lp[n][key] * 100 for n in names]
        ax.barh(y + off, v, height=h - 0.03, color=col, label=lab)
    for i, n in enumerate(names):
        ax.text(lp[n]["top1"] * 100 + 0.3, i + h, f"{lp[n]['top1']*100:.1f}", va="center", fontsize=7, color=INK)
    ax.set_yticks(y, [PRETTY.get(n, n) for n in names])
    lo = min(min(lp[n]["ncm_top1"], lp[n]["knn10_top1"]) for n in names) * 100
    ax.set_xlim(np.floor(lo / 5) * 5, 100)
    ax.set_xlabel("top-1 accuracy on the 6149 test images (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Frozen features, 20 training images per class", loc="left", color=INK)
    fig.savefig(FIG / "backbones.png")
    plt.close(fig)


def fig_imagenet(lp):
    rows = [r for r in csv.reader(l for l in open(REPO / "data" / "imagenet_top1.csv") if not l.startswith("#"))][1:]
    pts = [(r[0], float(r[2]), lp[r[0]]["top1"] * 100) for r in rows if r[0] in lp]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    from scipy.stats import spearmanr
    only1k = [p for p in pts if "21k" not in p[0]]
    for group, col, lab in [(only1k, COLORS[0], "ImageNet-1k only"),
                            ([p for p in pts if "21k" in p[0]], COLORS[1], "saw ImageNet-21k first")]:
        for i, (name, x, yv) in enumerate(group):
            ax.scatter(x, yv, s=40, color=col, edgecolor="white", linewidth=1.5, zorder=3, label=lab if i == 0 else None)
            ax.annotate(PRETTY.get(name, name), (x, yv), xytext=(5, 3), textcoords="offset points", fontsize=7, color=INK)
    rho_all = spearmanr([p[1] for p in pts], [p[2] for p in pts]).correlation
    rho_1k = spearmanr([p[1] for p in only1k], [p[2] for p in only1k]).correlation
    ax.set_title(f"Spearman rho: {rho_1k:.2f} for the {len(only1k)} 1k-only models, {rho_all:.2f} for all {len(pts)}",
                 loc="left", fontsize=9, color=INK)
    ax.legend(fontsize=7, loc="lower left")
    ax.set_xlabel("ImageNet-1k top-1, from timm (%)")
    ax.set_ylabel("Flowers-102 linear probe top-1 (%)")
    fig.savefig(FIG / "imagenet_vs_flowers.png")
    plt.close(fig)


def fig_few_shot(lp, pick):
    rows = json.load(open(RES / "few_shot.json"))
    fig, ax = plt.subplots(figsize=(6, 4))
    full_rows = []
    for col, n in zip(COLORS, pick):
        shots = sorted({r["shots"] for r in rows if r["backbone"] == n})
        for key, ls in [("logreg", "-"), ("ncm", "--")]:
            m = [np.mean([r[key] for r in rows if r["backbone"] == n and r["shots"] == k]) * 100 for k in shots]
            s = [np.std([r[key] for r in rows if r["backbone"] == n and r["shots"] == k]) * 100 for k in shots]
            ax.errorbar(shots, m, yerr=s, color=col, ls=ls, lw=2 if ls == "-" else 1.2, marker="o", ms=4,
                        capsize=2, label=PRETTY.get(n, n) if key == "logreg" else None)
        full_rows.append(n)
    zs = RES / "zero_shot.json"
    if zs.exists():
        z = json.load(open(zs))
        vals = []
        for col, n in zip(COLORS, pick):
            if n in z:
                v = z[n]["flower_photo"]["top1"] * 100
                vals.append(v)
                ax.axhline(v, color=col, lw=1, ls=":")
        if vals:
            ax.text(5, min(vals) - 0.8, f"CLIP zero-shot, no images ({min(vals):.1f}-{max(vals):.1f}%)",
                    fontsize=7, color=INK2, va="top")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
    ax.set_xlabel("training images per class")
    ax.set_ylabel("top-1 on test (%)")
    ax.set_title("Few-shot: solid = logistic regression, dashed = NCM, dotted = CLIP zero-shot", loc="left",
                 fontsize=9, color=INK)
    ax.legend(fontsize=7, loc="lower right")
    fig.savefig(FIG / "few_shot.png")
    plt.close(fig)


def fig_reliability(name, T):
    z = np.load(REPO / "features" / f"{name}_test_logits.npy")
    _, y = read_split("test")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharey=True)
    for ax, (title, p) in zip(axes, [("as trained", softmax(z, 1)), (f"temperature T = {T:.2f}", softmax(z / T, 1))]):
        bins = reliability_bins(p, y)
        ctr = [(lo + hi) / 2 for lo, hi, *_ in bins]
        acc = [b[4] for b in bins]
        conf = [b[3] for b in bins]
        ax.bar(ctr, acc, width=1 / 15 - 0.006, color=COLORS[0], label="accuracy in bin")
        ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls=":")
        ax.scatter(ctr, conf, s=14, marker="_", linewidths=2, color=INK, zorder=3, label="mean confidence in bin")
        for c, b in zip(ctr, bins):
            ax.text(c, 0.01, str(b[2]), rotation=90, fontsize=5.5, color="white", ha="center", va="bottom")
        ax.set_title(f"{PRETTY.get(name, name)}: {title}", loc="left", fontsize=9, color=INK)
        ax.set_xlabel("confidence")
        ax.set_xlim(0, 1)
    axes[0].set_ylabel("accuracy")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.savefig(FIG / "reliability.png")
    plt.close(fig)


def fig_finetune(names):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    for col, name in zip(COLORS, names):
        log = json.load(open(RES / "finetune" / f"{name}_log.json"))
        ep = [r["epoch"] for r in log]
        axes[0].plot(ep, [r["loss"] for r in log], color=col, lw=2, label=PRETTY.get(name, name))
        axes[1].plot(ep, [r["train_acc"] * 100 for r in log], color=col, lw=2)
    axes[0].set_ylabel("train loss (label smoothing 0.1)")
    axes[1].set_ylabel("train accuracy, augmented (%)")
    axes[0].legend(fontsize=7)
    for a in axes:
        a.set_xlabel("epoch")
    fig.savefig(FIG / "finetune_curve.png")
    plt.close(fig)


def fig_confusions(summary_path, n_pairs=6):
    from PIL import Image
    from flowerclf.data import default_image_dir
    s = json.load(open(summary_path))
    pairs = s["worst_pairs"][:n_pairs]
    files, y = read_split("test")
    rng = np.random.RandomState(0)
    fig, axes = plt.subplots(2, n_pairs, figsize=(2 * n_pairs, 4.4))
    for j, p in enumerate(pairs):
        for i, cls in enumerate([p["true_id"], p["pred_id"]]):
            f = files[rng.choice(np.where(y == cls)[0])]
            img = Image.open(Path(default_image_dir()) / f).convert("RGB")
            w, h = img.size
            m = min(w, h)
            img = img.crop(((w - m) // 2, (h - m) // 2, (w + m) // 2, (h + m) // 2)).resize((256, 256))
            axes[i, j].imshow(img)
            axes[i, j].set_title(("true: " if i == 0 else "predicted: ") + p["true" if i == 0 else "pred"],
                                 fontsize=7, color=INK)
            axes[i, j].axis("off")
        axes[0, j].text(0.02, 0.04, f"{p['count']} errors", transform=axes[0, j].transAxes,
                        fontsize=7, color="white", backgroundcolor=(0, 0, 0, 0.55))
    plt.tight_layout()
    fig.savefig(FIG / "confused_pairs.png")
    plt.close(fig)


def tables(lp):
    lines = ["| backbone | pretrain | dim | C | top-1 | top-5 | mean/class | 10-NN | NCM | ECE | ECE after T | T | extract (min) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in sorted(lp, key=lambda n: -lp[n]["top1"]):
        r = lp[n]
        pre = "22k" if "22k" in n else ("21k" if "21k" in n else "1k")
        if n.endswith("ft1k") or n == "vit_b16_in21k":
            pre = "21k -> 1k"
        pre = PRETRAIN.get(n, pre)
        lines.append(f"| {PRETTY.get(n, n)} | {pre} | {r['dim']} | {r['best_C']} | {r['top1']*100:.2f} | "
                     f"{r['top5']*100:.2f} | {r['mean_class_acc']*100:.2f} | {r['knn10_top1']*100:.2f} | "
                     f"{r['ncm_top1']*100:.2f} | {r['ece']*100:.1f} | {r['ece_ts']*100:.1f} | "
                     f"{r['temperature']:.2f}{'*' if r.get('temperature_at_grid_edge') else ''} | "
                     f"{r['extract_minutes']:.1f} |")
    out = ["## Linear probe", ""] + lines + ["", "\\* dev split classified perfectly, so the temperature has no optimum and stops at the grid edge.", ""]

    fs = RES / "few_shot.json"
    if fs.exists():
        rows = json.load(open(fs))
        shots = sorted({r["shots"] for r in rows})
        out += ["## Few-shot (logistic regression, mean +- std over seeds)", "",
                "| backbone | " + " | ".join(f"k={k}" for k in shots) + " |",
                "|---|" + "---|" * len(shots)]
        for n in sorted({r["backbone"] for r in rows}, key=lambda n: -lp[n]["top1"]):
            cells = []
            for k in shots:
                v = [r["logreg"] * 100 for r in rows if r["backbone"] == n and r["shots"] == k]
                cells.append(f"{np.mean(v):.1f} +- {np.std(v):.1f}")
            out.append(f"| {PRETTY.get(n, n)} | " + " | ".join(cells) + " |")
        out += ["", "## Few-shot (nearest class mean)", "",
                "| backbone | " + " | ".join(f"k={k}" for k in shots) + " |",
                "|---|" + "---|" * len(shots)]
        for n in sorted({r["backbone"] for r in rows}, key=lambda n: -lp[n]["top1"]):
            cells = []
            for k in shots:
                v = [r["ncm"] * 100 for r in rows if r["backbone"] == n and r["shots"] == k]
                cells.append(f"{np.mean(v):.1f} +- {np.std(v):.1f}")
            out.append(f"| {PRETTY.get(n, n)} | " + " | ".join(cells) + " |")

    zs = RES / "zero_shot.json"
    if zs.exists():
        z = json.load(open(zs))
        out += ["", "## CLIP zero-shot (no training images)", "",
                "| model | prompt | top-1 | top-5 | mean/class | ECE |", "|---|---|---|---|---|---|"]
        for n, d in z.items():
            for r in d.values():
                out.append(f"| {PRETTY.get(n, n)} | `{r['template']}` | {r['top1']*100:.2f} | {r['top5']*100:.2f} | "
                           f"{r['mean_class_acc']*100:.2f} | {r['ece']*100:.1f} |")
    for p in sorted((RES / "finetune").glob("*.json")) if (RES / "finetune").exists() else []:
        if p.stem.endswith("_log"):
            continue
        r = json.load(open(p))
        out += ["", f"## Fine-tuned {PRETTY.get(r['backbone'], r['backbone'])}", "",
                f"top-1 {r['top1']*100:.2f}, top-5 {r['top5']*100:.2f}, mean/class {r['mean_class_acc']*100:.2f}, "
                f"NLL {r['nll']:.3f}, ECE {r['ece']*100:.1f}, {r['train_minutes']:.0f} min on CPU"]
    (RES / "tables.md").write_text("\n".join(out) + "\n")


def main():
    FIG.mkdir(exist_ok=True)
    lp = load_lp()
    fig_backbones(lp)
    fig_imagenet(lp)
    if (RES / "few_shot.json").exists():
        ranked = sorted(lp, key=lambda n: -lp[n]["top1"])
        pick = [n for n in ["dinov2_s14", "swin_t_in22k", "clip_b16_laion400m", "clip_b32_laion2b",
                            "mnv3_in21k", "swin_t_in1k"] if n in lp] or ranked[:5]
        fig_few_shot(lp, pick)
    # the worst-calibrated probe is the interesting one to look at
    worst = max(lp, key=lambda n: lp[n]["ece"])
    if (REPO / "features" / f"{worst}_test_logits.npy").exists():
        fig_reliability(worst, lp[worst]["temperature"])
    else:
        print(f"skipping reliability.png: run linear_probe.py first to get {worst}_test_logits.npy")
    ft = sorted(p.stem[:-4] for p in (RES / "finetune").glob("*_log.json")) if (RES / "finetune").exists() else []
    if ft:
        fig_finetune(ft)
    from flowerclf.data import default_image_dir
    if not Path(default_image_dir()).exists():
        print("skipping confused_pairs.png: images not found, see scripts/prepare_data.py")
    elif (RES / "errors" / "swin_t_in1k_summary.json").exists():
        fig_confusions(RES / "errors" / "swin_t_in1k_summary.json")
    tables(lp)
    print("figures ->", FIG, " tables ->", RES / "tables.md")


if __name__ == "__main__":
    main()
