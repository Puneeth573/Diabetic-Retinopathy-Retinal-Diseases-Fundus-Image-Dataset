# Retinal fundus classification: 12 backbones and a ConvNeXt→Swin V2 hybrid

13-class classification of colour fundus photographs: Dry AMD, Wet AMD, Mild / Moderate / Severe / Proliferate DR, Cataract, Hypertensive Retinopathy, Pathological Myopia, Glaucoma, Normal Fundus, Advanced PDR and Very Severe NPDR. All numbers are on the held-out test set (3,366 images; 1 percentage point of accuracy ≈ 34 images). Full table: `comparison_all.md`.

## 1. Setup

| | |
|---|---|
| Data | 22,436 images after removing 17 exact duplicates; stratified 70 / 15 / 15 split (split seed 42): 15,705 train / 3,365 val / 3,366 test; RGB 224×224 |
| Training | up to 40 epochs, early stopping (patience 5 on validation macro ROC-AUC), AdamW (wd 0.01), one-cycle LR, class-weighted cross-entropy, bf16, batch 32; best-validation-AUC epoch kept |
| Seeds | 3 per model (42, 43, 44); the seed changes head initialisation, data order and augmentation. The split is the same for all seeds |
| Metrics | macro-averaged over 13 classes; ROC-AUC / PR-AUC one-vs-rest. Mean ± sample std over seeds |
| Compute | one RTX A5500; 6–45 min per run (ViT-B ~2–2.5 h) |

Every early stop came before epoch 40 except some hybrid runs (up to 40 epochs).

## 2. Results: the 12 models (3 seeds each, sorted by accuracy)

| Rank | Model | Family | Accuracy | Balanced acc. | Macro-F1 | ROC-AUC | PR-AUC | MCC |
|---|---|---|---|---|---|---|---|---|
| 1 | **MaxViT-T** | conv + attention | **0.8911 ± 0.0075** | **0.9304 ± 0.0027** | **0.9152 ± 0.0038** | **0.9940 ± 0.0000** | **0.9539 ± 0.0048** | **0.8776 ± 0.0070** |
| 2 | ViT-B/16 † | Transformer | 0.8771 ± 0.0068 | 0.8691 ± 0.0093 | 0.8774 ± 0.0061 | 0.9913 ± 0.0008 | 0.9190 ± 0.0079 | 0.8600 ± 0.0078 |
| 3 | ConvNeXt-T | CNN | 0.8739 ± 0.0092 | 0.9042 ± 0.0151 | 0.8924 ± 0.0134 | 0.9925 ± 0.0001 | 0.9415 ± 0.0045 | 0.8583 ± 0.0082 |
| 4 | Swin V2-T | Transformer | 0.8707 ± 0.0276 | 0.9182 ± 0.0133 | 0.9002 ± 0.0195 | 0.9928 ± 0.0007 | 0.9425 ± 0.0080 | 0.8564 ± 0.0257 |
| 5 | BEiT-B/16 | Transformer | 0.8661 ± 0.0066 | 0.9096 ± 0.0073 | 0.8921 ± 0.0078 | 0.9924 ± 0.0002 | 0.9358 ± 0.0017 | 0.8504 ± 0.0081 |
| 6 | EfficientNetV2-S | CNN | 0.8612 ± 0.0152 | 0.8887 ± 0.0244 | 0.8833 ± 0.0199 | 0.9916 ± 0.0007 | 0.9228 ± 0.0109 | 0.8435 ± 0.0161 |
| 7 | DeiT-B/16 | Transformer | 0.8558 ± 0.0039 | 0.9049 ± 0.0073 | 0.8912 ± 0.0030 | 0.9920 ± 0.0002 | 0.9399 ± 0.0036 | 0.8394 ± 0.0020 |
| 8 | EfficientNet-B0 | CNN | 0.8488 ± 0.0090 | 0.8997 ± 0.0042 | 0.8775 ± 0.0067 | 0.9910 ± 0.0002 | 0.9257 ± 0.0048 | 0.8328 ± 0.0078 |
| 9 | RAD-DINO (chest-X-ray pre-trained) | Transformer | 0.8418 ± 0.0067 | 0.8785 ± 0.0085 | 0.8711 ± 0.0062 | 0.9889 ± 0.0007 | 0.9099 ± 0.0030 | 0.8235 ± 0.0049 |
| 10 | DenseNet-121 | CNN | 0.8416 ± 0.0217 | 0.8850 ± 0.0120 | 0.8663 ± 0.0172 | 0.9905 ± 0.0004 | 0.9146 ± 0.0051 | 0.8234 ± 0.0191 |
| 11 | DINOv2-B/14 | Transformer | 0.8394 ± 0.0218 | 0.8857 ± 0.0168 | 0.8665 ± 0.0218 | 0.9906 ± 0.0017 | 0.9221 ± 0.0017 | 0.8260 ± 0.0206 |
| 12 | ResNet-50 | CNN | 0.8302 ± 0.0198 | 0.8797 ± 0.0060 | 0.8565 ± 0.0174 | 0.9906 ± 0.0004 | 0.9110 ± 0.0104 | 0.8157 ± 0.0188 |

† ViT-B was trained with its own Hugging Face pipeline: its split is a different stratified 70/15/15 split of the images **without** duplicate removal, and it selects the best epoch by validation accuracy (not AUC). Its row is not exactly like-for-like with the others.

**Reading the table**

* **MaxViT-T is the one clear winner.** It leads every metric, its lead over the next model (≈1.4 points of accuracy, ≈2 points of balanced accuracy over most others) is larger than the seed spread, and its ROC-AUC does not vary across seeds.
* **Ranks 2–5 are not separable.** ViT-B, ConvNeXt-T, Swin V2-T and BEiT-B are within about one standard deviation of each other on accuracy.
* **Swin V2-T is unstable**: one seed (43) scored 0.839 against 0.889 and 0.884 for the others, hence the ±0.028.
* **Bottom four** (RAD-DINO, DenseNet-121, DINOv2-B, ResNet-50) are within 1 point of each other, about 5 points of accuracy below MaxViT-T. The ROC-AUC range over all 12 is only 0.9889–0.9940, so accuracy, balanced accuracy and MCC separate the models better.
* **Pre-training domain did not help.** RAD-DINO (chest-X-ray) has the lowest ROC-AUC. The self-supervised DINOv2-B is also near the bottom.
* **Seed 42 alone gave a mostly right but not exact ranking.** The seed-42 ranking of the 12 models has a Spearman correlation of 0.94 with the 3-seed ranking and no model moves more than two places (Swin V2-T 2nd → 4th, ViT-B 3rd → 2nd). Individual accuracies shift more: EfficientNet-B0 0.8589 → mean 0.8488, Swin V2-T 0.8892 → 0.8707, ViT-B 0.8842 → 0.8771, BEiT-B 0.8624 → 0.8661. Differences of 1–2 points between single runs should not be trusted.

## 3. Hybrid ConvNeXt-T → Swin V2-T

**Motivation.** Most errors in the single-model runs are **Mild DR vs Moderate DR** (ConvNeXt-T seed 42: 103 of 366 Mild images called Moderate, 175 of 804 Moderate called Mild): these grades differ in tiny lesions that are blurred at 224×224, and on an ordered severity scale.

**Design** (`benchmark/hybrid.py`, notebook `Hybrid-ConvNeXt-SwinV2-…`). ConvNeXt-T and Swin V2-T share channel widths (96/192/384/768) and strides, so the model uses ConvNeXt stem + stages 1–2 (local detail) → LayerNorm adapter → Swin V2 patch-merging + stages 3–4 (global context). Optional layer-level additions: a multi-scale GeM-pooled fusion head (stages 2+3+4), residual CBAM attention after stages 1–2, and an ordinal DR-grade loss (my ordering: Mild < Moderate < Severe < Very Severe NPDR < Proliferate < Advanced PDR, which should be checked against your labelling).

**Ablation** (seed 42, then 3 seeds for the plain hybrid and the two full variants):

| Variant | Seeds | Accuracy | Balanced acc. | Macro-F1 | ROC-AUC | MCC |
|---|---|---|---|---|---|---|
| ConvNeXt-T (baseline) | 3 | 0.8739 ± 0.0092 | 0.9042 ± 0.0151 | 0.8924 ± 0.0134 | 0.9925 | 0.8583 ± 0.0082 |
| ConvNeXt-T + multi-scale GeM head | 1 | 0.8663 | 0.9011 | 0.8888 | 0.9922 | 0.8482 |
| Hybrid (ConvNeXt→Swin V2) | 3 | 0.8715 ± 0.0104 | 0.9033 ± 0.0028 | 0.8915 ± 0.0015 | 0.9926 | 0.8557 ± 0.0099 |
| Hybrid + multi-scale head | 1 | 0.8785 | 0.9121 | 0.9013 | 0.9932 | 0.8634 |
| Hybrid + multi-scale head + CBAM | 3 | 0.8741 ± 0.0051 | 0.9001 ± 0.0079 | 0.8903 ± 0.0056 | 0.9928 | 0.8585 ± 0.0062 |
| Hybrid + multi-scale head + CBAM + ordinal loss | 3 | 0.8745 ± 0.0115 | 0.8993 ± 0.0227 | 0.8855 ± 0.0189 | 0.9927 | 0.8578 ± 0.0128 |
| *(reference)* Swin V2-T | 3 | 0.8707 ± 0.0276 | 0.9182 ± 0.0133 | 0.9002 ± 0.0195 | 0.9928 | 0.8564 ± 0.0257 |
| *(reference)* MaxViT-T | 3 | 0.8911 ± 0.0075 | 0.9304 ± 0.0027 | 0.9152 ± 0.0038 | 0.9940 | 0.8776 ± 0.0070 |

**Findings**

* **The hybrid does not beat its parents or MaxViT-T.** All 3-seed hybrid variants land at 0.871–0.875 accuracy, level with ConvNeXt-T (0.874) and Swin V2-T (0.871) and about 1.7 points below MaxViT-T.
* **The seed-42 advantage did not hold up.** At seed 42 the full variants scored 0.880–0.882; the means over three seeds are 0.874–0.875. The only 1-seed rows left (multi-scale head alone, hybrid + multi-scale head) should not be read as improvements.
* **Neither CBAM nor the ordinal loss helped on aggregate metrics.** The two full variants differ by 0.0004 accuracy; the ordinal loss is slightly worse on macro-F1 and PR-AUC.
* **The ordinal loss changes the error balance, not the total.** Mean recall over 3 seeds: with CBAM only, Mild 0.768 / Moderate 0.740; adding the ordinal loss, Mild 0.706 / Moderate 0.785. It trades Mild recall for Moderate recall, consistent with Moderate being the much larger class.
* **The hybrid is steadier than Swin V2-T** (std 0.005–0.012 against 0.028), a modest practical benefit.
* The hybrid also needs more epochs (often 35–40, against 17–25 for ConvNeXt-T).

## 4. Per-class view of the DR grades (mean recall over seeds)

| Model | Mild DR | Moderate DR | Severe DR | Proliferate DR | Very Severe NPDR | Advanced PDR |
|---|---|---|---|---|---|---|
| MaxViT-T | 0.771 | 0.769 | 0.930 | 0.901 | 0.938 | 1.000 |
| ConvNeXt-T | 0.706 | 0.767 | 0.912 | 0.857 | 0.896 | 0.882 |
| Swin V2-T | 0.751 | 0.725 | 0.882 | 0.895 | 1.000 | 0.941 |
| BEiT-B/16 | 0.785 | 0.704 | 0.872 | 0.909 | 0.875 | 0.961 |
| Hybrid + CBAM | 0.768 | 0.740 | 0.878 | 0.881 | 0.771 | 0.922 |
| ResNet-50 | 0.845 | 0.580 | 0.884 | 0.798 | 0.771 | 0.902 |
| DINOv2-B/14 | 0.880 | 0.585 | 0.858 | 0.858 | 0.792 | 0.882 |

* **Mild and Moderate DR remain the weak spot for every model**: nobody exceeds about 0.77 on both. Models with high Mild recall (ResNet-50, DINOv2-B) get it by sacrificing Moderate recall (≈0.58), i.e. they shift the decision boundary rather than separate the grades better. MaxViT-T is the best balanced (0.771 / 0.769).
* The two rarest classes (Advanced PDR: 17 test images, Very Severe NPDR: 16) have very noisy recalls (one image ≈ 6 points); do not rank models on them.
* ViT-B's per-class recalls are omitted because its split differs (see † above).

## 5. Caveats

1. **No patient identifiers.** Several photographs or both eyes of one patient can fall in different splits, and file names suggest part of the data is pre-augmented copies of the same photograph. Exact-duplicate removal cannot catch those, so all test scores are probably optimistic compared with a patient-level split. This affects every model similarly, but absolute values should not be quoted as expected clinical performance.
2. **Three seeds** give a rough spread only; differences smaller than about one standard deviation (≈1 point of accuracy for most models) should be treated as ties. The split is fixed, so split-to-split variance is not captured.
3. **One protocol, 224×224 input, and one learning rate per model** (not tuned per model). Models may rank differently with tuned hyper-parameters or higher resolution; small-lesion detail (Mild vs Moderate DR) is the most likely beneficiary of higher resolution, which was not tried.
4. Early stopping and checkpoint selection use the validation set only; the test set was used once per run for reporting.
5. ViT-B differs in split and selection criterion (†). The two 1-seed hybrid rows are seed 42 only.

## 6. Conclusions

* **Best model: MaxViT-T** (accuracy 0.891, balanced accuracy 0.930, macro-F1 0.915, ROC-AUC 0.994), the only model whose lead survives the seed spread.
* **Mid-table is a statistical tie** (ViT-B, ConvNeXt-T, Swin V2-T, BEiT-B, and the hybrids); choose by other criteria (training time, stability: ConvNeXt-T and the hybrids are steadier than Swin V2-T).
* **The ConvNeXt→Swin V2 hybrid and its add-ons gave no reliable gain**; MaxViT-T, itself a conv + attention hybrid, is better than anything built here.
* **Domain-specific or self-supervised pre-training (RAD-DINO, DINOv2) did not help** on this task.
* **Suggested next steps:** higher input resolution (e.g. 384–512) for the Mild / Moderate confusion; a patient-level or de-augmented split to check optimism; fine-tuning MaxViT-T variants rather than hybridising other backbones.

## 7. Files

* Per-run results: `run40/dr_fundus_<model>_results[_seed43|_seed44]/test_metrics.json` (plus figures, Grad-CAM, confusion matrices); seed-42 results of BEiT, EfficientNet-B0, MaxViT-T, RAD-DINO, Swin V2-T are in `notebooks/`; ViT-B in `run40/vit/vit_b_results*`.
* Code: `benchmark/train.py`, `benchmark/models.py`, `benchmark/hybrid.py`; notebooks in `notebooks/` (the hybrid notebook is `Hybrid-ConvNeXt-SwinV2-on-Diabetic-Retinopathy-local-dataset.ipynb`; the ViT-B notebook now also saves full metrics).
* Tables: `run40/comparison_all.md`.
