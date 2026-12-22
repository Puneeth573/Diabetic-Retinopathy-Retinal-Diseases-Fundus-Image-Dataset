# Retinal fundus classification: CNN, Transformer and hybrid architectures

Benchmark of 12 pre-trained image classifiers, plus a ConvNeXt-T → Swin V2-T hybrid with layer-level improvements, on a **13-class colour fundus dataset** (six diabetic-retinopathy grades, five other retinal conditions, normal fundus). Every model is fine-tuned with one shared protocol and trained with **three random seeds**, so differences between architectures can be read against seed-to-seed variation.

> **Note.** This is a research benchmark, not a medical device. The dataset has no patient identifiers and may contain near-duplicate (pre-augmented) images, so absolute scores are probably optimistic and must not be read as clinical or screening performance.

## Key results

Test set of 3,366 images, mean ± SD over seeds 42, 43, 44 (macro-averaged over 13 classes; "Bal. acc." = macro sensitivity). Full tables are produced by `benchmark/summarize_results.py`.

| Model | Accuracy | Bal. acc. | Macro-F1 | ROC-AUC | MCC |
|---|---|---|---|---|---|
| **MaxViT-T** | **0.891 ± 0.008** | **0.930 ± 0.003** | **0.915 ± 0.004** | **0.994** | **0.878 ± 0.007** |
| ViT-B/16 † | 0.877 ± 0.007 | 0.869 ± 0.009 | 0.877 ± 0.006 | 0.991 | 0.860 ± 0.008 |
| Hybrid-Full (MSF + CBAM) | 0.874 ± 0.005 | 0.900 ± 0.008 | 0.890 ± 0.006 | 0.993 | 0.859 ± 0.006 |
| ConvNeXt-T | 0.874 ± 0.009 | 0.904 ± 0.015 | 0.892 ± 0.013 | 0.992 | 0.858 ± 0.008 |
| Hybrid (ConvNeXt → Swin V2) | 0.871 ± 0.010 | 0.903 ± 0.003 | 0.891 ± 0.002 | 0.993 | 0.856 ± 0.010 |
| Swin V2-T | 0.871 ± 0.028 | 0.918 ± 0.013 | 0.900 ± 0.019 | 0.993 | 0.856 ± 0.026 |
| BEiT-B/16 | 0.866 ± 0.007 | 0.910 ± 0.007 | 0.892 ± 0.008 | 0.992 | 0.850 ± 0.008 |
| EfficientNetV2-S | 0.861 ± 0.015 | 0.889 ± 0.024 | 0.883 ± 0.020 | 0.992 | 0.843 ± 0.016 |
| DeiT-B/16 | 0.856 ± 0.004 | 0.905 ± 0.007 | 0.891 ± 0.003 | 0.992 | 0.839 ± 0.002 |
| EfficientNet-B0 | 0.849 ± 0.009 | 0.900 ± 0.004 | 0.878 ± 0.007 | 0.991 | 0.833 ± 0.008 |
| RAD-DINO (chest-X-ray pre-trained) | 0.842 ± 0.007 | 0.879 ± 0.009 | 0.871 ± 0.006 | 0.989 | 0.823 ± 0.005 |
| DenseNet-121 | 0.842 ± 0.022 | 0.885 ± 0.012 | 0.866 ± 0.017 | 0.991 | 0.823 ± 0.019 |
| DINOv2-B/14 | 0.839 ± 0.022 | 0.886 ± 0.017 | 0.866 ± 0.022 | 0.991 | 0.826 ± 0.021 |
| ResNet-50 | 0.830 ± 0.020 | 0.880 ± 0.006 | 0.856 ± 0.017 | 0.991 | 0.816 ± 0.019 |

† ViT-B/16 uses its own pipeline (different split without duplicate removal, batch 64, selection by validation accuracy) and is not strictly comparable.

What the results show:

* **MaxViT-T** (convolution + attention) was best on every metric and the most seed-stable; ViT-B/16, ConvNeXt-T, Swin V2-T and BEiT-B/16 form a middle group that cannot be reliably separated.
* **The hybrid and its add-ons gave no reliable gain** over ConvNeXt-T or Swin V2-T (3-seed accuracy 0.871–0.875) and stay 1.7–2.0 points below MaxViT-T.
* **Mild vs Moderate DR** is the dominant error for every model; the ordinal loss only shifts recall between the two grades.
* **Seed variation is large** (SD 0.4–2.8 accuracy points), so single-run differences of 1–2 points should not be trusted. Medical (chest-X-ray) pre-training did not help.

## Repository layout

```
benchmark/
  train.py               data cache, de-duplication, split, augmentation, metrics, training helpers
  models.py              registry of the 12 pre-trained models (+ wrapper that normalises inputs)
  hybrid.py              ConvNeXt-T → Swin V2-T hybrid, MSF/GeM head, residual CBAM, ordinal loss
  summarize_results.py   mean ± SD table from the per-run test_metrics.json files
  dedup_report.json      duplicate-removal report
notebooks/               one notebook per model (+ Hybrid and ViT-B notebooks)
run40/                   results for the 40-epoch protocol (seeds 43/44, hybrids, ViT-B in run40/vit)
```

Each run writes `dr_fundus_<model>_results[_seed43|_seed44]/` (figures, Grad-CAM, `test_metrics.json`) and `dr_fundus_<model>_model[...]/` (weights, history).

### Where the results are

* Seeds 42, 43 and 44 for the six models ConvNeXt-T, DeiT-B, DenseNet-121, DINOv2-B, EfficientNetV2-S and ResNet-50, all hybrid runs and ViT-B/16: `run40/`.
* Seed 42 for BEiT-B, EfficientNet-B0, MaxViT-T, RAD-DINO and Swin V2-T: `notebooks/dr_fundus_{beit_b,efficientnet_b0,maxvit_t,rad_dino,swin_v2_t}_results/`.
* **Superseded results:** the `dr_fundus_*` folders in `notebooks/` for ConvNeXt-T, DeiT-B, DenseNet-121, DINOv2-B, EfficientNetV2-S and ResNet-50 come from an earlier 20-epoch pass. Do not use them; `summarize_results.py` ignores them by default.

## Setup

Tested with Python 3.10, PyTorch 2.5.1, torchvision 0.20.1, transformers 4.52.3, scikit-learn 1.7.2 and one 24 GB GPU (NVIDIA RTX A5500).

```bash
pip install torch torchvision transformers scikit-learn pandas matplotlib tqdm scipy jupyter
```

TensorFlow/JAX are not needed; the code sets `USE_TF=0`, `USE_FLAX=0`, `USE_JAX=0` before importing `transformers`.

## Data

The images are not included. Place the dataset next to `benchmark/` as one sub-folder per class, named `<number>.<class name>` and containing `.jpg`/`.jpeg` files:

```
Diabetic Retinopathy and Retinal Diseases Fundus I/
  1.Dry AMD/  2.Wet AMD/  3.Mild DR/  ...  12. Advanced PDR/  13. Very Severe NPDR/
```

(the number and class name may be separated by a dot with optional spaces; the 13 class folders are Dry AMD, Wet AMD, Mild DR, Moderate DR, Severe DR, Proliferate DR, Cataract, Hypertensive Retinopathy, Pathological Myopia, Glaucoma, Normal Fundus, Advanced PDR and Very Severe NPDR).

On the first run `benchmark/train.py` removes exact duplicates (by hash), resizes to 224 × 224 and writes `benchmark/cache_224.pt` (about 3.4 GB), then makes one stratified 70/15/15 split (seed 42): 15,705 / 3,365 / 3,366 images. *[Add the dataset source and licence here.]*

## Running an experiment

The notebooks locate the shared code through the relative path `../benchmark`, so run them from a directory that sits next to `benchmark/` (for example `notebooks/` or `run40/`). Configuration is by environment variable:

| Variable | Meaning | Default |
|---|---|---|
| `DR_SEED` | training seed (results go to `..._seed<N>` folders when not 42) | 42 |
| `BENCH_EPOCHS` | epoch cap | 40 |
| `DR_PATIENCE` | early-stopping patience on validation macro ROC-AUC | 5 |
| `DR_TRAIN` | `0` reloads saved weights instead of training | 1 |
| `DR_DEDUP` | `0` keeps exact duplicates | 1 |
| `DR_HYBRID` | hybrid notebook only: `hyb_msf`, `hyb_cs`, `hyb_cs_msf`, `hyb_full`, `hyb_full_ord` | `hyb_full_ord` |

```bash
cd notebooks
DR_SEED=43 jupyter nbconvert --to notebook --execute --inplace MaxViT-T-on-Diabetic-Retinopathy-local-dataset.ipynb
```

(or open the notebook in Jupyter / VS Code). ViT-B/16 has its own notebook, `ViT-Model-Diabetic-Retinopathy-Detection.ipynb`, which also reads `DR_SEED` and writes `vit_b_results[_seedN]/test_metrics.json`.

To rebuild the summary table from the stored runs:

```bash
python benchmark/summarize_results.py          # default sources, see "Where the results are"
python benchmark/summarize_results.py run40    # only the given roots
```

## Protocol in brief

AdamW (weight decay 0.01), one-cycle LR with 10% warm-up, batch 32, bf16 autocast, gradient clipping 1.0, class-weighted cross-entropy, augmentation (rotation ±15°, flip, translation 5%, scale 0.95–1.05, brightness/contrast 0.1), at most 40 epochs, early stopping on validation macro ROC-AUC (patience 5) with the best epoch restored. Peak learning rates by family: ViT-style 2e-5, Swin V2-T/MaxViT-T 5e-5, ConvNeXt-T and the hybrids 1e-4, other CNNs 3e-4. These were not tuned per model.

## The hybrid

`benchmark/hybrid.py` joins ConvNeXt-T stages 1–2 (local detail) to Swin V2-T stages 3–4 (global context) through a LayerNorm adapter (both have widths 96/192/384/768 and strides 4/8/16/32). Optional additions: a multi-scale GeM fusion head (`msf`), residual CBAM attention (`cbam`, gate initialised to identity) and an ordinal loss over the DR grades (`ord`, order Mild < Moderate < Severe < Very Severe NPDR < Proliferate < Advanced PDR; this order is an assumption that should be checked against the labelling).

## Limitations

No patient identifiers (possible patient-level leakage), likely pre-augmented near-duplicates, a single fixed split, three seeds, 224 × 224 inputs, unknown label provenance, and Grad-CAM maps that are not validated against lesion annotations. Details are in the accompanying manuscript.

## Citation and licence

*[Add citation details once the manuscript is published, and choose a licence for the code.]* Pre-trained weights come from torchvision and the Hugging Face hub and keep their own licences.
