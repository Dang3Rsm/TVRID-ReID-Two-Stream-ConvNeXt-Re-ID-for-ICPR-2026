# TVRID-ReID — Two-Stream ConvNeXt Re-ID for ICPR 2026

Person re-identification from top-view RGB and depth images.
Submission system for the TVRID ICPR 2026 challenge.

## Overview

- **Backbone**: Two-stream ConvNeXt-Base (RGB + Depth)
- **Embedding**: 512-dim with BNNeck bottleneck
- **Loss**: Cross-Entropy + Batch-Hard Triplet + Cross-Modal InfoNCE
- **Post-processing**: K-reciprocal re-ranking (Zhong et al. 2017)
- **Tracks**: RGB, Depth, Cross-modal (RGB query → Depth gallery)

## Requirements
```bash
pip install timm torch torchvision pandas numpy pillow
```

## Dataset Structure
```
data/
├── train/               # identity folders with _RGB.png and _depth.png frames
├── test_public/
├── train_labels.csv
└── public_test_labels.csv
```

## Usage

**Train + generate submission:**
```python
main(use_full_data=True)
```

## Output

Running `main()` produces `outputs/submission.zip` containing:
- `rankings_rgb.csv`
- `rankings_depth.csv`  
- `rankings_cross.csv`


## Results

| Track | mAP |
|---|---|
| Baseline (ResNet-50) | 0.49 |
| Our Model | 0.86 |
