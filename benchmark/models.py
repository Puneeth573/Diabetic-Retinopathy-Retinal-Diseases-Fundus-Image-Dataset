"""Model registry for the diabetic-retinopathy / retinal-disease fundus notebooks.

Every model is wrapped so that it takes an RGB image batch with values in [0, 1]
(B, 3, H, W) and returns logits (B, num_classes). The wrapper does the model-specific normalisation, so the data
pipeline is identical for all models. (A 1-channel batch is also accepted and repeated to 3 channels; the chest-X-ray
models that expect 1 channel receive the channel mean of the RGB image.)
"""
import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("USE_JAX", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import torch
import torch.nn as nn
from torchvision import models as tvm

IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class Wrapped(nn.Module):
    def __init__(self, net, mean, std, in_ch=3):
        super().__init__()
        self.net, self.in_ch = net, in_ch
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float).view(1, -1, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float).view(1, -1, 1, 1))

    def forward(self, x):
        if self.in_ch == 3 and x.shape[1] == 1:
            x = x.expand(-1, 3, -1, -1)
        elif self.in_ch == 1 and x.shape[1] == 3:
            x = x.mean(1, keepdim=True)          # grey-scale input for the chest-X-ray pre-trained backbone
        x = (x - self.mean) / self.std
        out = self.net(x) if not getattr(self, "_hf", False) else self.net(pixel_values=x)
        return out.logits if hasattr(out, "logits") else out


def _hf(name, num_classes):
    from transformers import AutoModelForImageClassification, AutoImageProcessor
    proc = AutoImageProcessor.from_pretrained(name)
    try:
        net = AutoModelForImageClassification.from_pretrained(
            name, num_labels=num_classes, ignore_mismatched_sizes=True)
    except ValueError as e:
        if "torch.load" not in str(e):
            raise
        net = _hf_from_bin(name, num_classes)
    w = Wrapped(net, proc.image_mean, proc.image_std)
    w._hf = True
    return w


def _hf_from_bin(name, num_classes):
    """Some checkpoints (DeiT, BEiT) only ship pytorch_model.bin, which transformers refuses to load on
    torch < 2.6. Load the state dict ourselves with weights_only=True and drop the old classifier."""
    from transformers import AutoConfig, AutoModelForImageClassification
    from huggingface_hub import hf_hub_download
    cfg = AutoConfig.from_pretrained(name)
    cfg.num_labels = num_classes
    cfg.id2label = {i: str(i) for i in range(num_classes)}
    cfg.label2id = {v: k for k, v in cfg.id2label.items()}
    net = AutoModelForImageClassification.from_config(cfg)
    sd = torch.load(hf_hub_download(name, "pytorch_model.bin"), map_location="cpu", weights_only=True)
    sd = {k: v for k, v in sd.items() if not k.startswith("classifier.")}
    missing, unexpected = net.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.startswith("classifier.")]
    assert not missing, f"{name}: missing weights {missing[:5]}"
    if unexpected:
        print(f"{name}: ignored {len(unexpected)} unexpected keys, e.g. {unexpected[:3]}")
    return net


def _tv(fn, weights, head_path, num_classes):
    net = fn(weights=weights)
    parent, attr = net, head_path.split(".")
    for a in attr[:-1]:
        parent = parent[int(a)] if a.isdigit() else getattr(parent, a)
    old = parent[int(attr[-1])] if attr[-1].isdigit() else getattr(parent, attr[-1])
    new = nn.Linear(old.in_features, num_classes)
    if attr[-1].isdigit():
        parent[int(attr[-1])] = new
    else:
        setattr(parent, attr[-1], new)
    return Wrapped(net, IMAGENET_MEAN, IMAGENET_STD)


class _TXRVDenseNet(nn.Module):
    """TorchXRayVision DenseNet-121 backbone (pre-trained on ~8 public chest X-ray datasets) + new classification head."""
    def __init__(self, num_classes):
        super().__init__()
        import torchxrayvision as xrv
        base = xrv.models.DenseNet(weights="densenet121-res224-all")
        self.features = base.features
        self.head = nn.Linear(base.classifier.in_features, num_classes)

    def forward(self, x):
        f = torch.relu(self.features(x))
        return self.head(torch.flatten(nn.functional.adaptive_avg_pool2d(f, 1), 1))


def _txrv(num_classes):
    # TorchXRayVision expects 1 channel scaled to [-1024, 1024]:  (x - 0.5) / (1/2048)
    return Wrapped(_TXRVDenseNet(num_classes), [0.5], [1 / 2048], in_ch=1)


# name: (display name, family, learning rate, builder)
REGISTRY = {
    # --- Transformers ---
    "vit_b16":   ("ViT-B/16 (IN-21k)",       "Transformer", 2e-5, lambda n: _hf("google/vit-base-patch16-224-in21k", n)),
    "deit_b":    ("DeiT-B/16",               "Transformer", 2e-5, lambda n: _hf("facebook/deit-base-patch16-224", n)),
    "beit_b":    ("BEiT-B/16 (IN-22k)",      "Transformer", 2e-5, lambda n: _hf("microsoft/beit-base-patch16-224-pt22k-ft22k", n)),
    "dinov2_b":  ("DINOv2-B/14",             "Transformer", 2e-5, lambda n: _hf("facebook/dinov2-base", n)),
    "rad_dino":  ("RAD-DINO (chest-X-ray pre-trained)",  "Transformer", 2e-5, lambda n: _hf("microsoft/rad-dino", n)),
    "swin_b":    ("Swin-B (IN-22k)",         "Transformer", 5e-5, lambda n: _hf("microsoft/swin-base-patch4-window7-224-in22k", n)),
    "swin_v2_t": ("Swin V2-T",               "Transformer", 5e-5, lambda n: _tv(tvm.swin_v2_t, tvm.Swin_V2_T_Weights.IMAGENET1K_V1, "head", n)),
    "maxvit_t":  ("MaxViT-T",                "Hybrid",      5e-5, lambda n: _tv(tvm.maxvit_t, tvm.MaxVit_T_Weights.IMAGENET1K_V1, "classifier.5", n)),
    # --- CNNs ---
    "resnet50":        ("ResNet-50",                    "CNN", 3e-4, lambda n: _tv(tvm.resnet50, tvm.ResNet50_Weights.IMAGENET1K_V2, "fc", n)),
    "densenet121":     ("DenseNet-121",                 "CNN", 3e-4, lambda n: _tv(tvm.densenet121, tvm.DenseNet121_Weights.IMAGENET1K_V1, "classifier", n)),
    "txrv_densenet121": ("DenseNet-121 (TorchXRayVision, chest-X-ray pre-trained)", "CNN", 3e-4, _txrv),
    "efficientnet_b0": ("EfficientNet-B0",              "CNN", 3e-4, lambda n: _tv(tvm.efficientnet_b0, tvm.EfficientNet_B0_Weights.IMAGENET1K_V1, "classifier.1", n)),
    "efficientnet_v2_s": ("EfficientNetV2-S",           "CNN", 3e-4, lambda n: _tv(tvm.efficientnet_v2_s, tvm.EfficientNet_V2_S_Weights.IMAGENET1K_V1, "classifier.1", n)),
    "convnext_t":      ("ConvNeXt-T",                   "CNN", 1e-4, lambda n: _tv(tvm.convnext_tiny, tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1, "classifier.2", n)),
}


def build(name, num_classes=13):
    return REGISTRY[name][3](num_classes)
