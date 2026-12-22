# Vision Transformers vs. CNNs for Pediatric Pneumonia Detection on Chest X-rays

A controlled, multi-seed benchmark of **14 vision transformer, hybrid and convolutional models** for normal-vs-pneumonia classification on the pediatric chest X-ray dataset of Kermany et al. (5,856 images). Every model uses the same pipeline, three random seeds and two training–validation partitions (an image-level and a patient-level split), giving **84 runs**. All models are evaluated on the official 624-image test set.

The repository has two parts:
- **`notebooks/`**: one self-contained notebook per model, for step-by-step training, evaluation and visualization.
- **`benchmark/`**: the controlled multi-seed benchmark that trains all 14 models under identical conditions.

---

## Key findings

1. **Architecture mattered little.** Among ImageNet-initialized models, transformers (ViT, DeiT, BEiT, DINOv2, Swin) and CNNs (ResNet, DenseNet, EfficientNet, ConvNeXt) were mostly statistically indistinguishable. ViT-B/16 reached 0.867 accuracy.
2. **Chest-X-ray pre-training helped modestly, but not consistently.** The two chest-X-ray models (TorchXRayVision DenseNet-121 and RAD-DINO) ranked first and second over all runs.
   - RAD-DINO beat its ImageNet counterpart DINOv2 on both partitions (+2.6 accuracy points, p = 0.001).
   - The TorchXRayVision DenseNet led the ImageNet DenseNet-121 by 3.3 points on the image-level split, but that lead disappeared on the patient-level split.
3. **Seed and partition variance are large.** A different seed or partition moved single models by up to 11 accuracy points, enough to reorder single-run rankings.
4. **The common validation split leaks patients.** 40–62% of image-level validation images come from patients who also have training images; the range depends on how file-name patient IDs are matched.
5. **The validation set does not predict test performance, even without leakage.** Validation accuracy was about 0.987 under both splits, against about 0.88 on the test set. This points to a distribution shift between the dataset's `train/` and `test/` folders.

## Results

Test set (624 images), threshold 0.5. Each partition column is the mean of 3 seeds; pooled columns are the mean of all 6 runs. Rows are ordered by pooled MCC. † = pre-trained on chest X-rays.

| Model | Family | Pre-training | Acc. (image split) | Acc. (patient split) | Acc. pooled | Spec. | MCC | ROC-AUC |
|---|---|---|:-:|:-:|:-:|:-:|:-:|:-:|
| DenseNet-121 (TorchXRayVision) † | CNN | Chest X-ray | 0.920 | 0.904 | **0.912 ± 0.011** | 0.788 | 0.816 | 0.975 |
| RAD-DINO † | Transformer | Chest X-ray | 0.917 | 0.902 | **0.909 ± 0.011** | 0.769 | 0.812 | 0.989 |
| DenseNet-121 | CNN | ImageNet-1k | 0.888 | 0.909 | **0.899 ± 0.018** | 0.740 | 0.790 | 0.979 |
| DeiT-B/16 | Transformer | ImageNet-1k | 0.878 | 0.899 | **0.888 ± 0.023** | 0.709 | 0.770 | 0.978 |
| ConvNeXt-T | CNN | ImageNet-1k | 0.879 | 0.891 | **0.885 ± 0.023** | 0.706 | 0.763 | 0.978 |
| DINOv2-B/14 | Transformer | LVD-142M | 0.880 | 0.886 | **0.883 ± 0.008** | 0.695 | 0.759 | 0.968 |
| BEiT-B/16 | Transformer | ImageNet-22k | 0.876 | 0.889 | **0.882 ± 0.022** | 0.697 | 0.758 | 0.974 |
| ResNet-50 | CNN | ImageNet-1k | 0.872 | 0.881 | **0.877 ± 0.015** | 0.675 | 0.747 | 0.976 |
| EfficientNetV2-S | CNN | ImageNet-1k | 0.861 | 0.890 | **0.876 ± 0.020** | 0.676 | 0.745 | 0.971 |
| EfficientNet-B0 | CNN | ImageNet-1k | 0.872 | 0.880 | **0.876 ± 0.012** | 0.677 | 0.745 | 0.965 |
| Swin V2-T | Transformer | ImageNet-1k | 0.877 | 0.873 | **0.875 ± 0.004** | 0.675 | 0.743 | 0.972 |
| ViT-B/16 | Transformer | ImageNet-21k | 0.871 | 0.862 | **0.867 ± 0.018** | 0.654 | 0.726 | 0.973 |
| MaxViT-T | Hybrid | ImageNet-1k | 0.866 | 0.858 | **0.862 ± 0.027** | 0.638 | 0.717 | 0.973 |
| Swin-B | Transformer | ImageNet-22k | 0.824 | 0.869 | **0.847 ± 0.043** | 0.598 | 0.686 | 0.975 |

Sensitivity was 0.98–0.997 for every model, so the models differ almost entirely in **specificity**, that is, in false alarms on normal X-rays.

## Notebooks

Each notebook trains and evaluates one model on the local dataset. It saves the following to `notebooks/chest_xray_<model>_results/`:
- metrics (`test_metrics.json`)
- training curves
- ROC and PR curves, confusion matrix
- threshold analysis
- Grad-CAM or attention heatmaps

Trained weights go to `notebooks/chest_xray_<model>_model/`.

| Model | Pre-training | Notebook |
|---|---|---|
| ViT-B/16 | ImageNet-21k | [ViT-model-on-Chest-Xray-local-dataset.ipynb](notebooks/ViT-model-on-Chest-Xray-local-dataset.ipynb) |
| DeiT-B/16 | ImageNet-1k | [DeiT-on-Chest-Xray-local-dataset.ipynb](notebooks/DeiT-on-Chest-Xray-local-dataset.ipynb) |
| BEiT-B/16 | ImageNet-22k | [BEiT-on-Chest-Xray-local-dataset.ipynb](notebooks/BEiT-on-Chest-Xray-local-dataset.ipynb) |
| DINOv2-B/14 | LVD-142M | [DINOv2-on-Chest-Xray-local-dataset.ipynb](notebooks/DINOv2-on-Chest-Xray-local-dataset.ipynb) |
| RAD-DINO | Chest X-ray | [RAD-DINO-on-Chest-Xray-local-dataset.ipynb](notebooks/RAD-DINO-on-Chest-Xray-local-dataset.ipynb) |
| Swin-B | ImageNet-22k | [Swin-Transformer-on-Chest-Xray-local-dataset.ipynb](notebooks/Swin-Transformer-on-Chest-Xray-local-dataset.ipynb) |
| Swin V2-T | ImageNet-1k | [SwinV2-T-on-Chest-Xray-local-dataset.ipynb](notebooks/SwinV2-T-on-Chest-Xray-local-dataset.ipynb) |
| MaxViT-T | ImageNet-1k | [MaxViT-T-on-Chest-Xray-local-dataset.ipynb](notebooks/MaxViT-T-on-Chest-Xray-local-dataset.ipynb) |
| ResNet-50 | ImageNet-1k | [ResNet50-on-Chest-Xray-local-dataset.ipynb](notebooks/ResNet50-on-Chest-Xray-local-dataset.ipynb) |
| DenseNet-121 | ImageNet-1k | [DenseNet121-on-Chest-Xray-local-dataset.ipynb](notebooks/DenseNet121-on-Chest-Xray-local-dataset.ipynb) |
| DenseNet-121 (TorchXRayVision) | Chest X-ray | [TorchXRayVision-DenseNet121-on-Chest-Xray-local-dataset.ipynb](notebooks/TorchXRayVision-DenseNet121-on-Chest-Xray-local-dataset.ipynb) |
| EfficientNet-B0 | ImageNet-1k | [EfficientNet-on-Chest-Xray-local-dataset.ipynb](notebooks/EfficientNet-on-Chest-Xray-local-dataset.ipynb) |
| EfficientNetV2-S | ImageNet-1k | [EfficientNetV2-S-on-Chest-Xray-local-dataset.ipynb](notebooks/EfficientNetV2-S-on-Chest-Xray-local-dataset.ipynb) |
| ConvNeXt-T | ImageNet-1k | [ConvNeXt-T-on-Chest-Xray-local-dataset.ipynb](notebooks/ConvNeXt-T-on-Chest-Xray-local-dataset.ipynb) |

[benchmark/Model-Comparison-Chest-Xray.ipynb](benchmark/Model-Comparison-Chest-Xray.ipynb) compares all models side by side using the benchmark results.

## Repository structure

```
.
├── notebooks/
│   ├── <Model>-on-Chest-Xray-local-dataset.ipynb   # one notebook per model (table above)
│   ├── chest_xray_<model>_results/                 # metrics and plots written by each notebook
│   └── chest_xray_<model>_model/                   # trained weights written by each notebook
├── benchmark/
│   ├── models.py                       # model registry: one wrapper per backbone, 1-channel input -> 2 logits
│   ├── train.py                        # trains every model x seed, writes per-run JSON + probabilities
│   ├── Model-Comparison-Chest-Xray.ipynb
│   ├── results/                        # 42 runs, image-level validation split  (<model>_seed<s>.json / _probs.npz)
│   └── results_patient/                # 42 runs, patient-level validation split
└── chest_xray/                         # dataset: train/{NORMAL,PNEUMONIA}, test/{NORMAL,PNEUMONIA}
```

## Setup

Tested with Python 3.10, PyTorch 2.5.1 + CUDA, on one NVIDIA RTX A5500 (24 GB).

```bash
conda create -n VisionTransformer python=3.10 -y
conda activate VisionTransformer
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install transformers==4.52.3 torchxrayvision==1.5.7 scikit-learn==1.7.2 scipy==1.15.3 \
            numpy==1.26.4 pandas matplotlib==3.10.0 pillow jupyter
```

### Dataset

Download **Chest X-Ray Images (Pneumonia)** from Kaggle ([paultimothymooney/chest-xray-pneumonia](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)) and place it as:

```
chest_xray/
├── train/NORMAL, train/PNEUMONIA     # merge the 16-image Kaggle val/ folder into train/
└── test/NORMAL,  test/PNEUMONIA      # official 624-image test set, used only for final evaluation
```

| Split | Normal | Pneumonia | Total |
|---|--:|--:|--:|
| Training folder | 1,349 | 3,883 | 5,232 |
| Test folder | 234 | 390 | 624 |

## Running the benchmark

Run all commands from `benchmark/`. On the first run, the images are decoded once into `cache_224.pt` (224 × 224 grayscale).

```bash
# Image-level validation split (14 models x 3 seeds, ~92 GPU-min)
python train.py

# Patient-level validation split (no patient in both train and validation)
BENCH_SPLIT=patient BENCH_RESULTS=results_patient python train.py

# Subsets / restarts: finished runs are skipped automatically
python train.py --models vit_b16 rad_dino --seeds 42
```

| Environment variable | Default | Meaning |
|---|---|---|
| `BENCH_SPLIT` | `image` | `image` = stratified random 80/20 split; `patient` = stratified group split by patient ID |
| `BENCH_RESULTS` | `results` | output folder for per-run results |
| `BENCH_EPOCHS` | `10` | training epochs |
| `BENCH_SAVE_MODEL` | unset | if set, also save the best weights of each run |

### Training protocol (identical for all models)

- **Input:** 224 × 224 grayscale; each model's own normalization is applied inside the model wrapper.
- **Augmentation:** rotation ±10°, translation 5%, scale 0.95–1.05, brightness and contrast ±10%. No horizontal flips.
- **Optimization:**
  - AdamW (weight decay 0.01), batch 32, 10 epochs, gradient clipping at 1.0, bf16 mixed precision.
  - One-cycle learning-rate schedule with a peak learning rate per family: 2e-5 for ViT-style models, 5e-5 for Swin and MaxViT, 1e-4 for ConvNeXt, 3e-4 for the other CNNs.
- **Loss:** class-weighted cross-entropy (normal 1.94, pneumonia 0.67).
- **Model selection:** the epoch with the best validation ROC-AUC. Seeds 42, 43 and 44.
- **Metrics:**
  - Accuracy, sensitivity, specificity, precision, F1, MCC, ROC-AUC and PR-AUC at threshold 0.5.
  - The same metrics at a validation-tuned Youden threshold.

### Patient IDs

The patient ID is parsed from the file name: `personN_bacteria_*.jpeg`, `personN_virus_*.jpeg`, `IM-NNNN-*.jpeg` or `NORMAL2-IM-NNNN-*.jpeg`. It is undocumented whether bacterial and viral images with the same `personN` are the same child, so the patient split groups them together (the conservative choice).

## Limitations

- Single pediatric dataset from one hospital; no external test set.
- Learning rates are set per model family, not tuned per model; all inputs are 224 px (RAD-DINO was designed for 518 px).
- Three seeds and two partitions give limited statistical power.
- Patient IDs are inferred from file names.

## Citation

If you use this work, please cite the dataset:

> D. S. Kermany et al., "Identifying medical diagnoses and treatable diseases by image-based deep learning," *Cell*, vol. 172, no. 5, pp. 1122–1131, 2018.

## Acknowledgments

We thank KLE Institute of Technology for laboratory support, and the Samsung Innovation Campus (SIC) Laboratory, established under the CSR Project scheme, for resources and workstations. Pre-trained weights come from Hugging Face, torchvision, [TorchXRayVision](https://github.com/mlmed/torchxrayvision) and [RAD-DINO](https://huggingface.co/microsoft/rad-dino).
