"""Zero-shot classification with the OpenCLIP models: no flower images used at
all, only the 102 class names turned into text prompts.

Uses the image embeddings already saved by extract_features.py (centre crop and
mirror averaged), so it only has to run the text tower.

    python scripts/zero_shot.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flowerclf import backbones  # noqa: E402
from flowerclf.data import REPO, class_names  # noqa: E402
from flowerclf.metrics import ece, mean_per_class_acc, top_k  # noqa: E402
from flowerclf.probe import FEAT_DIR, l2n, load_features, test_view  # noqa: E402

# the CLIP paper's prompt for this dataset, plus two weaker ones to see how
# much the wording matters
PROMPTS = {
    "flower_photo": "a photo of a {}, a type of flower.",
    "photo": "a photo of a {}.",
    "name_only": "{}",
}
CLIP_LOGIT_SCALE = 100.0


@torch.inference_mode()
def text_embeddings(name, template):
    import open_clip
    o = backbones.OTHER[name]
    model = backbones.create(name).clip
    tok = open_clip.get_tokenizer(o["arch"])
    t = model.encode_text(tok([template.format(c) for c in class_names()]))
    return l2n(t.numpy())


def main():
    out = {}
    for name in [n for n, o in backbones.OTHER.items() if o["kind"] == "openclip"]:
        if not (FEAT_DIR / f"{name}.npz").exists():
            print(f"skip {name}: no features yet")
            continue
        F = load_features(name)
        img = l2n(test_view(F))
        y = F["y_te"]
        out[name] = {}
        for key, tpl in PROMPTS.items():
            z = CLIP_LOGIT_SCALE * img @ text_embeddings(name, tpl).T
            p = torch.softmax(torch.from_numpy(z), 1).numpy()
            out[name][key] = dict(template=tpl, top1=top_k(z, y), top5=top_k(z, y, 5),
                                  mean_class_acc=mean_per_class_acc(z.argmax(1), y), ece=ece(p, y))
            if key == "flower_photo":
                np.save(FEAT_DIR / f"{name}_zeroshot_test_logits.npy", z.astype(np.float32))
            print(f"{name:20s} {key:13s} top1 {out[name][key]['top1']*100:.2f}  ece {out[name][key]['ece']*100:.1f}")
    json.dump(out, open(REPO / "results" / "zero_shot.json", "w"), indent=1)


if __name__ == "__main__":
    main()
