"""Backbones used in the study.

Supervised ImageNet models come from timm. I load them from the GitHub release
URLs that timm lists in its pretrained configs (instead of the HF hub) so the
whole thing works behind a firewall that only lets GitHub through, which was
my situation. The same restriction decides where the CLIP and DINOv2 weights
come from, see OTHER below.
"""
import hashlib
from pathlib import Path

import numpy as np
import torch
import timm
from torch.hub import download_url_to_file, load_state_dict_from_url

# short name -> timm model name with pretrained tag
BACKBONES = {
    "resnet50_gluon": "resnet50.gluon_in1k",          # old-school recipe, 77.6% IN top-1
    "resnet50_a1": "resnet50.a1_in1k",                # "ResNet strikes back" A1, 80.4%
    "effnet_b0": "efficientnet_b0.ra_in1k",
    "mnv3_in1k": "mobilenetv3_large_100.ra_in1k",
    "mnv3_in21k": "mobilenetv3_large_100.miil_in21k",
    "mnv3_in21k_ft1k": "mobilenetv3_large_100.miil_in21k_ft_in1k",
    "convnext_nano": "convnext_nano.d1h_in1k",
    "swin_t_in1k": "swin_tiny_patch4_window7_224.ms_in1k",
    "swin_t_in22k": "swin_tiny_patch4_window7_224.ms_in22k",
    "vit_b16_in21k": "vit_base_patch16_224.orig_in21k_ft_in1k",
}


CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

# Not in timm's GitHub-hosted set.
# CLIP: OpenCLIP's own GitHub release (v0.2-weights).
# DINOv2: the official facebook/dinov2-small weights exported to ONNX by the
#   BIIGLE project (github.com/biigle/core, resources/scripts/labelBOT/
#   export_vits14_onnx.py, a plain Dinov2Model.from_pretrained + onnx export).
#   The sha256 below is the file I used.
OTHER = {
    "clip_b32_laion2b": dict(
        kind="openclip", arch="ViT-B-32",
        url="https://github.com/mlfoundations/open_clip/releases/download/v0.2-weights/vit_b_32-laion2b_e16-af8dbd0c.pth"),
    "clip_b16_laion400m": dict(
        kind="openclip", arch="ViT-B-16",
        url="https://github.com/mlfoundations/open_clip/releases/download/v0.2-weights/vit_b_16-laion400m_e32-55e67d44.pt"),
    "dinov2_s14": dict(
        kind="onnx_dinov2",
        url="https://github.com/biigle/core/releases/download/v3.106.0/dinov2_vits14.onnx",
        sha256="cc0f6f5821248e0dcb42bb4b50d25e35c6d8d3ed4874f743b9c73925066e5b4e"),
}


def _download(url, sha256=None):
    dst = Path(torch.hub.get_dir()) / "checkpoints" / url.split("/")[-1]
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        download_url_to_file(url, str(dst), progress=False)
    if sha256:
        h = hashlib.sha256(dst.read_bytes()).hexdigest()
        if h != sha256:
            raise RuntimeError(f"{dst.name}: sha256 {h} does not match the expected {sha256}")
    return str(dst)


class OpenClipImage(torch.nn.Module):
    """Image tower of an OpenCLIP model; output is the 512-d joint embedding
    (not normalised), so it can also be used for zero-shot."""

    def __init__(self, arch, path):
        super().__init__()
        import open_clip
        self.clip = open_clip.create_model(arch, pretrained=path).eval()
        self.arch = arch

    def forward(self, x):
        return self.clip.encode_image(x)


class OnnxDinoV2(torch.nn.Module):
    """DINOv2 ViT-S/14 through onnxruntime. The export has a fixed batch size of
    1, so images go through one at a time. Features are [CLS, mean of patch
    tokens] concatenated (768-d), the linear-eval recipe from the DINOv2 paper."""

    def __init__(self, path):
        super().__init__()
        import onnxruntime as ort
        self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

    def forward(self, x):
        out = []
        for xi in x.detach().cpu().numpy().astype(np.float32):
            tokens = self.sess.run(None, {"input": xi[None]})[0][0]
            out.append(np.concatenate([tokens[0], tokens[1:].mean(0)]))
        return torch.from_numpy(np.stack(out))


def _cfg(model_name):
    return timm.models.get_pretrained_cfg(model_name)


def create(short_name, num_classes=0, **kwargs):
    """Build a timm model with pretrained weights. num_classes=0 gives a
    pooled feature extractor."""
    if short_name in OTHER:
        if num_classes:
            raise ValueError(f"{short_name} is only set up as a frozen feature extractor")
        o = OTHER[short_name]
        path = _download(o["url"], o.get("sha256"))
        return OpenClipImage(o["arch"], path) if o["kind"] == "openclip" else OnnxDinoV2(path)
    name = BACKBONES.get(short_name, short_name)
    cfg = _cfg(name)
    url = cfg.url
    if not url:
        raise ValueError(f"{name} has no direct download url, pick another one")
    # download into the torch hub cache, then point timm at the local file so
    # it still runs its own key remapping (filter_fn) on the checkpoint
    load_state_dict_from_url(url, map_location="cpu", progress=False, check_hash=False)
    local = torch.hub.get_dir() + "/checkpoints/" + url.split("/")[-1]
    model = timm.create_model(
        name,
        pretrained=True,
        num_classes=num_classes,
        pretrained_cfg_overlay=dict(file=local, hf_hub_id=None),
        **kwargs,
    )
    return model


def norm_stats(short_name):
    if short_name in OTHER:
        return (CLIP_MEAN, CLIP_STD) if OTHER[short_name]["kind"] == "openclip" else \
            ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    cfg = _cfg(BACKBONES.get(short_name, short_name))
    return tuple(cfg.mean), tuple(cfg.std)
