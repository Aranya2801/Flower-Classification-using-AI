"""Backbones used in the study.

All weights come from timm. I load them from the GitHub release URLs that timm
lists in its pretrained configs (instead of the HF hub) so the whole thing works
behind a firewall that only lets GitHub through, which was my situation.
"""
import torch
import timm
from torch.hub import load_state_dict_from_url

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


def _cfg(model_name):
    return timm.models.get_pretrained_cfg(model_name)


def create(short_name, num_classes=0, **kwargs):
    """Build a timm model with pretrained weights. num_classes=0 gives a
    pooled feature extractor."""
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
    cfg = _cfg(BACKBONES.get(short_name, short_name))
    return tuple(cfg.mean), tuple(cfg.std)
