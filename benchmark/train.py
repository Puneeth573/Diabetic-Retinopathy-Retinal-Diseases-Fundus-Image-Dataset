"""Shared data / metric code for the diabetic-retinopathy and retinal-disease fundus notebooks (13 classes).

Dataset: `DFU/Diabetic Retinopathy and Retinal Diseases Fundus I/<N.Class name>/*.jpg|jpeg`, colour fundus photographs in
13 folders (Dry AMD, Wet AMD, Mild DR, Moderate DR, Severe DR, Proliferate DR, Cataract, Hypertensive Retinopathy,
Pathological Myopia, Glaucoma, Normal Fundus, Advanced PDR, Very Severe NPDR). The folder has no train / test split.

Protocol: RGB 224 x 224 cache, exact-duplicate removal, one stratified 70 / 15 / 15 train / validation / test split
(split seed 42) of the de-duplicated images.
"""
import os, sys, re, random

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import models  # sets USE_TF/USE_JAX before transformers is imported

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix, matthews_corrcoef,
                             cohen_kappa_score)

DATA_DIR = os.path.join(HERE, "..", "Diabetic Retinopathy and Retinal Diseases Fundus I")
SIZE, SPLIT_SEED = 224, 42
EPOCHS, BATCH, WD = int(os.environ.get("BENCH_EPOCHS", 40)), 32, 0.01
VAL_FRAC, TEST_FRAC = 0.15, 0.15
NORMAL = "Normal Fundus"      # in the "any disease vs normal fundus" view: every class except this one
DEDUP = os.environ.get("DR_DEDUP", "1") != "0"      # drop exact duplicate images (see below)


# ---------------------------------------------------------------- data
def _folders():
    out = []
    for d in os.listdir(DATA_DIR):
        m = re.match(r"\s*(\d+)\s*\.\s*(.+)$", d)
        if m and os.path.isdir(os.path.join(DATA_DIR, d)):
            out.append((int(m.group(1)), m.group(2).strip(), d))
    return sorted(out)


FOLDERS = _folders() if os.path.isdir(DATA_DIR) else []
CLASSES = [name for _, name, _ in FOLDERS]          # ordered by the folder number: Dry AMD ... Very Severe NPDR


def scan():
    out = []
    for c, (_, name, d) in enumerate(FOLDERS):
        for f in sorted(os.listdir(os.path.join(DATA_DIR, d))):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                out.append((os.path.join(DATA_DIR, d, f), c))
    return out


def md5(path):
    import hashlib
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def load_cache():
    """Decode every image once (RGB, resized to SIZE x SIZE) and keep it as one uint8 tensor (N, 3, H, W).

    With DR_DEDUP=1 (default) byte-identical duplicates are removed: only the first copy is kept, and images whose
    copies carry different labels (different class folders) are dropped entirely. The files on disk are never
    modified; a report is written to benchmark/dedup_report.json.
    """
    path = os.path.join(HERE, f"cache_{SIZE}{'' if DEDUP else '_nodedup'}.pt")
    if os.path.exists(path):
        return torch.load(path, weights_only=False)
    import json
    from concurrent.futures import ThreadPoolExecutor
    items = scan()
    report = {"found": len(items), "per_class_found": {CLASSES[c]: sum(1 for _, y in items if y == c) for c in range(len(CLASSES))}}
    if DEDUP:
        with ThreadPoolExecutor(16) as ex:
            hashes = list(ex.map(md5, [p for p, _ in items]))
        labels_of = {}
        for h, (_, y) in zip(hashes, items):
            labels_of.setdefault(h, set()).add(y)
        conflict = {h for h, ys in labels_of.items() if len(ys) > 1}
        seen, kept, stats = set(), [], {"duplicates": 0, "label_conflicts": 0}
        for h, item in zip(hashes, items):
            if h in conflict:
                stats["label_conflicts"] += 1
            elif h in seen:
                stats["duplicates"] += 1
            else:
                seen.add(h); kept.append(item)
        items = kept
        report["dropped"] = stats
    report["kept"] = len(items)

    def load(p):
        return np.asarray(Image.open(p).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR))
    with ThreadPoolExecutor(16) as ex:
        imgs = np.stack(list(ex.map(load, [p for p, _ in items])))
    y = torch.tensor([y for _, y in items])
    out = {"all": (torch.from_numpy(imgs).permute(0, 3, 1, 2).contiguous(), y, list(CLASSES),
                   [os.path.relpath(p, DATA_DIR) for p, _ in items])}
    print(f"cached: {imgs.shape}", flush=True)
    report["per_class"] = {CLASSES[c]: int((y == c).sum()) for c in range(len(CLASSES))}
    json.dump(report, open(os.path.join(HERE, "dedup_report.json"), "w"), indent=1)
    torch.save(out, path)
    return out


class TensorDS(Dataset):
    def __init__(self, x, y, train):
        self.x, self.y = x, y
        self.tf = T.Compose([
            T.RandomRotation(15),
            T.RandomHorizontalFlip(),
            T.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            T.ColorJitter(brightness=0.1, contrast=0.1),
        ]) if train else None

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.x[i].float() / 255.0              # (3, H, W) in [0, 1]
        if self.tf is not None:
            x = self.tf(x).clamp(0, 1)
        return x, self.y[i]


def get_splits(cache):
    """Stratified 70 / 15 / 15 split of the de-duplicated images -> (train, val, test, class names)."""
    x, y, classes, paths = cache["all"]
    idx = np.arange(len(y))
    idx_tr, idx_rest = train_test_split(idx, test_size=VAL_FRAC + TEST_FRAC, stratify=y.numpy(), random_state=SPLIT_SEED)
    idx_va, idx_te = train_test_split(idx_rest, test_size=TEST_FRAC / (VAL_FRAC + TEST_FRAC), stratify=y.numpy()[idx_rest],
                                      random_state=SPLIT_SEED)
    split_paths = {"train": [paths[i] for i in idx_tr], "val": [paths[i] for i in idx_va], "test": [paths[i] for i in idx_te]}
    cache["split_paths"] = split_paths
    return (x[idx_tr], y[idx_tr]), (x[idx_va], y[idx_va]), (x[idx_te], y[idx_te]), classes


def foreground_mask(img, thr=0.08):
    """Rough mask of the circular retina (fundus disk) of a (H, W) grey image in [0, 1]: smoothed intensity threshold,
    holes filled, largest blob. Used only to measure how much of a heatmap lies on the retina rather than the black border."""
    from scipy import ndimage as ndi
    m = ndi.gaussian_filter(img, 2) > thr
    m = ndi.binary_fill_holes(ndi.binary_opening(m, iterations=2))
    lab, n = ndi.label(m)
    if n > 1:
        m = lab == (np.argmax(ndi.sum(m, lab, range(1, n + 1))) + 1)
    return m


# ---------------------------------------------------------------- metrics (multi-class)
def multiclass_metrics(y, prob, class_names=None):
    """y: (N,) integer labels, prob: (N, C) softmax probabilities. Macro averages; ROC-AUC / PR-AUC are one-vs-rest."""
    C = prob.shape[1]
    pred = prob.argmax(1)
    cm = confusion_matrix(y, pred, labels=list(range(C)))
    tp = np.diag(cm); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp; tn = cm.sum() - tp - fp - fn
    spec = tn / (tn + fp)
    yb = label_binarize(y, classes=list(range(C)))
    return {
        "Accuracy": accuracy_score(y, pred),
        "Balanced accuracy": balanced_accuracy_score(y, pred),
        "Precision (macro)": precision_score(y, pred, average="macro", zero_division=0),
        "Recall / Sensitivity (macro)": recall_score(y, pred, average="macro", zero_division=0),
        "Specificity (macro)": float(spec.mean()),
        "F1-score (macro)": f1_score(y, pred, average="macro", zero_division=0),
        "F1-score (weighted)": f1_score(y, pred, average="weighted", zero_division=0),
        "ROC-AUC (OvR macro)": roc_auc_score(yb, prob, average="macro"),
        "PR-AUC (OvR macro)": average_precision_score(yb, prob, average="macro"),
        "MCC": matthews_corrcoef(y, pred),
        "Cohen's kappa": cohen_kappa_score(y, pred),
    }


# ---------------------------------------------------------------- training helpers
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def predict(model, loader, device, criterion):
    """Returns (mean loss, softmax probabilities (N, C), labels (N,))."""
    model.eval()
    probs, ys, loss_sum = [], [], 0.0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x).float()
        loss_sum += criterion(logits, y).item() * len(y)
        probs.append(torch.softmax(logits, 1).cpu()); ys.append(y.cpu())
    y = torch.cat(ys).numpy()
    return loss_sum / len(y), torch.cat(probs).numpy(), y


def val_auc(y, prob):
    """Model-selection score: macro one-vs-rest ROC-AUC."""
    return roc_auc_score(y, prob, multi_class="ovr", average="macro")
