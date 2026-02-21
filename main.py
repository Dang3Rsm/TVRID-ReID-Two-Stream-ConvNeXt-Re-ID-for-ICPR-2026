"""
tvrid_reid.py
=============
Two-Stream ConvNeXt-Base Re-Identification System for TVRID ICPR 2026.

Overview
--------
This module implements a dual-stream deep learning pipeline for top-view
person re-identification using paired RGB and depth images. A single
ConvNeXt-Base backbone is instantiated for each modality. Both streams
share a single linear classifier, which forces a common embedding space
and enables cross-modal retrieval (RGB query vs. depth gallery) without
any architectural changes at inference time.

Three submission tracks are supported:
    - rgb   : RGB query  → RGB gallery
    - depth : Depth query → Depth gallery
    - cross : RGB query  → Depth gallery (hardest setting)

After training, k-reciprocal re-ranking (Zhong et al., CVPR 2017) is
applied to all ranking outputs to refine retrieved results using mutual
neighbourhood consistency.

Pipeline
--------
    1. Identity-safe train/val split (disjoint person IDs)
    2. Balanced identity sampling (P identities × K images per batch)
    3. Two-stream ConvNeXt-Base with BNNeck bottleneck
    4. Combined loss: CrossEntropy + BatchHard Triplet + CrossModal InfoNCE
    5. Linear warmup → cosine LR decay with AdamW + differential LR
    6. Feature extraction with optional gallery fusion (cross track)
    7. K-reciprocal re-ranking on distance matrices
    8. Submission ZIP containing rankings_{rgb,depth,cross}.csv

Dependencies
------------
    pip install timm torch torchvision pandas numpy pillow

Usage
-----
    # Train on full dataset and generate submission:
    python tvrid_reid.py

    # Resume training from checkpoint (update CFG["epochs"] first):
    CFG["epochs"] = 300
    main(use_full_data=True)

    # Evaluate locally against ground-truth labels:
    local_eval("outputs/rankings_rgb.csv", "train_labels.csv", track="rgb")

References
----------
    - Liu et al., "A ConvNet for the 2020s", CVPR 2022
    - Zhong et al., "Re-ranking Person Re-ID with k-reciprocal Encoding", CVPR 2017
    - Hermans et al., "In Defense of the Triplet Loss for Person Re-ID", arXiv 2017
    - Sun et al., "Bag of Tricks for Person Re-ID", CVPRW 2019
"""

# ─────────────────────────────────────────────────────────────────────────────
# Standard library
# ─────────────────────────────────────────────────────────────────────────────
import math
import os
import random
import time
import warnings
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# Third-party
# ─────────────────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset, Sampler

warnings.filterwarnings("ignore", category=UserWarning)


# =============================================================================
# SECTION 1 — Reproducibility & Global Config
# =============================================================================

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
torch.backends.cudnn.benchmark = True  # Faster convolutions for fixed input sizes

# ── File system paths ─────────────────────────────────────────────────────────
DATA_ROOT  = Path("/kaggle/input/datasets/dang3rsm/tvrid-extracted-dataset")
TRAIN_CSV  = DATA_ROOT / "train_labels.csv"
TEST_CSV   = DATA_ROOT / "public_test_labels.csv"
TRAIN_DIR  = DATA_ROOT / "train"
TEST_DIR   = DATA_ROOT / "test_public"
OUTPUT_DIR = Path("/kaggle/working/outputs")
CKPT_DIR   = Path("/kaggle/working/checkpoints")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

# ── Hyperparameter config dict ────────────────────────────────────────────────
# All tunable parameters live here so experiments can be reproduced by
# logging/saving this dict alongside each checkpoint.
CFG: Dict = dict(
    # Model
    backbone        = "convnext_base",  # timm model name; 1024-dim output
    embed_dim       = 512,              # bottleneck output dimension
    dropout         = 0.2,              # dropout on the triplet embedding branch

    # Input
    img_size        = 224,              # spatial resolution fed to the backbone

    # Training schedule
    epochs          = 200,
    lr              = 5e-4,             # head learning rate; backbone uses lr * 0.3
    min_lr          = 1e-6,             # cosine decay floor
    warmup_epochs   = 3,                # linear LR warmup duration
    weight_decay    = 0.05,

    # Loss weights
    label_smoothing = 0.1,
    triplet_margin  = 0.3,
    ce_weight       = 1.0,              # cross-entropy loss weight
    triplet_weight  = 1.0,              # batch-hard triplet loss weight
    cross_modal_weight = 0.5,           # InfoNCE cross-modal alignment loss weight

    # Data loading
    val_split       = 0.15,             # fraction of person IDs held out for validation
    batch_size      = 32,
    ids_per_batch   = 8,                # P: number of identities per batch
    imgs_per_id     = 4,                # K: images sampled per identity per batch
    num_workers     = 2,
    pin_memory      = True,
    accum_steps     = 1,                # gradient accumulation steps

    device = "cuda" if torch.cuda.is_available() else "cpu",
)

print(f"Device  : {CFG['device']}")
print(f"Backbone: {CFG['backbone']}")
print(f"Data    : {DATA_ROOT}")


# =============================================================================
# SECTION 2 — Identity-Safe Train / Val Split
# =============================================================================

def make_identity_split(
    csv_path: Path,
    val_fraction: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split the dataset into train and validation by *disjoint* person IDs.

    This is the most important data-handling decision for Re-ID:
    if the same person appears in both train and val, validation accuracy
    becomes meaningless (the model has seen that identity before).

    Args:
        csv_path:     Path to CSV with at least a 'person_id' column.
        val_fraction: Proportion of unique IDs to hold out for validation.
        seed:         NumPy RNG seed for reproducibility.

    Returns:
        df_train: Rows whose person_id is in the training split.
        df_val:   Rows whose person_id is in the validation split.
    """
    df = pd.read_csv(csv_path)
    all_ids = df["person_id"].unique()

    rng = np.random.default_rng(seed)
    rng.shuffle(all_ids)

    n_val = max(1, int(len(all_ids) * val_fraction))
    val_ids   = set(all_ids[:n_val])
    train_ids = set(all_ids[n_val:])

    df_train = df[df["person_id"].isin(train_ids)].reset_index(drop=True)
    df_val   = df[df["person_id"].isin(val_ids)  ].reset_index(drop=True)

    print(
        f"[Split] Total IDs={len(all_ids)} | "
        f"Train IDs={len(train_ids)} ({len(df_train)} samples) | "
        f"Val IDs={len(val_ids)} ({len(df_val)} samples)"
    )
    return df_train, df_val


# =============================================================================
# SECTION 3 — Data Augmentation Transforms
# =============================================================================

def build_transforms(
    img_size: int,
    is_train: bool,
) -> Tuple[T.Compose, T.Compose]:
    """
    Build separate transform pipelines for RGB and depth modalities.

    RGB transforms apply colour jitter and grayscale conversion which are
    inappropriate for depth maps (single-channel intensity). Both modalities
    share the same geometric augmentations (crop, flip, random erasing).

    Depth images are treated as single-channel (mode 'L') and normalised
    to [-1, 1] using mean=0.5, std=0.5.

    Args:
        img_size: Target spatial resolution in pixels.
        is_train: If True, apply stochastic augmentation; else deterministic resize.

    Returns:
        rgb_transform:   Transform pipeline for 3-channel RGB images.
        depth_transform: Transform pipeline for 1-channel depth images.
    """
    if is_train:
        rgb_transform = T.Compose([
            T.Resize((img_size + 16, img_size + 16)),  # slight oversize for random crop
            T.RandomCrop(img_size),
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.05),
            T.RandomGrayscale(p=0.1),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            T.RandomErasing(p=0.3, scale=(0.02, 0.20)),  # simulate occlusion
        ])
        depth_transform = T.Compose([
            T.Resize((img_size + 16, img_size + 16)),
            T.RandomCrop(img_size),
            T.RandomHorizontalFlip(p=0.5),
            T.ToTensor(),
            T.Normalize(mean=[0.5], std=[0.5]),
            T.RandomErasing(p=0.2, scale=(0.02, 0.15)),
        ])
    else:
        rgb_transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        depth_transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.5], std=[0.5]),
        ])

    return rgb_transform, depth_transform


# =============================================================================
# SECTION 4 — Dataset
# =============================================================================

class TVRIDDataset(Dataset):
    """
    PyTorch Dataset for the TVRID top-view Re-ID benchmark.

    Each row in the CSV corresponds to a folder containing multiple frames
    of a person captured from a ceiling-mounted camera. The folder contains:
        - *_RGB.png   : colour frames
        - *_depth.png : aligned depth frames

    Memory strategy
    ---------------
    Only the middle frame of each folder is pre-loaded into RAM as a NumPy
    uint8 array. During training, a random frame is selected per sample; if
    that frame is not cached, it is read from disk on demand. This keeps
    RAM usage to ~300 MB rather than ~7 GB for the full dataset while still
    providing frame-level diversity.

    Attributes:
        id2label    (dict): Maps person_id string → contiguous integer label.
        num_classes (int):  Number of unique identities in this split.
        label2idxs  (dict): Maps integer label → list of dataset indices,
                            used by BalancedIdentitySampler.
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        base_dir: Path,
        rgb_transform: Optional[T.Compose] = None,
        depth_transform: Optional[T.Compose] = None,
        is_train: bool = True,
    ) -> None:
        """
        Args:
            dataframe:       DataFrame with at least a 'path' column (relative
                             folder path) and optionally 'person_id'.
            base_dir:        Absolute path to the root image directory.
            rgb_transform:   torchvision transform applied to RGB images.
            depth_transform: torchvision transform applied to depth images.
            is_train:        Controls random vs. deterministic frame selection
                             and whether to build id2label / label2idxs.
        """
        self.df              = dataframe.reset_index(drop=True)
        self.base_dir        = Path(base_dir)
        self.rgb_transform   = rgb_transform
        self.depth_transform = depth_transform
        self.is_train        = is_train

        # Build label mappings for training splits that include person_id
        if is_train and "person_id" in dataframe.columns:
            unique_ids       = sorted(dataframe["person_id"].unique())
            self.id2label    = {pid: idx for idx, pid in enumerate(unique_ids)}
            self.num_classes = len(unique_ids)
            self.label2idxs: Dict[int, List[int]] = defaultdict(list)
            for row_idx, row in self.df.iterrows():
                label = self.id2label[row["person_id"]]
                self.label2idxs[label].append(row_idx)
        else:
            self.id2label    = {}
            self.num_classes = 0
            self.label2idxs  = {}

        # ── Scan all identity folders once and cache file path lists ──────────
        print("[Dataset] Scanning identity folders...")
        t_start      = time.time()
        folder_cache = {}
        self._rgb_file_lists: List[List[Path]]   = []
        self._depth_file_lists: List[List[Path]] = []

        for _, row in self.df.iterrows():
            rel_path = str(row["path"]).replace("\\", "/")
            if rel_path not in folder_cache:
                folder = self.base_dir / rel_path
                if folder.exists():
                    rgb_files   = sorted(f for f in folder.iterdir() if "_RGB.png"   in f.name)
                    depth_files = sorted(f for f in folder.iterdir() if "_depth.png" in f.name)
                else:
                    rgb_files, depth_files = [], []
                folder_cache[rel_path] = (rgb_files, depth_files)

            rgb_files, depth_files = folder_cache[rel_path]
            self._rgb_file_lists.append(rgb_files)
            self._depth_file_lists.append(depth_files)

        # ── Pre-load middle frame per folder into RAM ─────────────────────────
        print("[Dataset] Pre-loading one canonical frame per folder into RAM...")
        self._image_cache: Dict[Path, np.ndarray] = {}
        num_loaded = 0

        for rgb_files, depth_files in zip(self._rgb_file_lists, self._depth_file_lists):
            # Use the middle frame index as the canonical cached frame
            if rgb_files:
                canonical_rgb = rgb_files[len(rgb_files) // 2]
                if canonical_rgb not in self._image_cache:
                    try:
                        self._image_cache[canonical_rgb] = np.array(
                            Image.open(canonical_rgb).convert("RGB"), dtype=np.uint8
                        )
                    except Exception:
                        self._image_cache[canonical_rgb] = np.full(
                            (224, 224, 3), 128, dtype=np.uint8
                        )
                    num_loaded += 1

            if depth_files:
                canonical_depth = depth_files[len(depth_files) // 2]
                if canonical_depth not in self._image_cache:
                    try:
                        self._image_cache[canonical_depth] = np.array(
                            Image.open(canonical_depth).convert("L"), dtype=np.uint8
                        )
                    except Exception:
                        self._image_cache[canonical_depth] = np.full(
                            (224, 224), 128, dtype=np.uint8
                        )
                    num_loaded += 1

        cache_mb = sum(arr.nbytes for arr in self._image_cache.values()) / 1024 ** 2
        print(
            f"[Dataset] Loaded {num_loaded} images ({cache_mb:.0f} MB) "
            f"in {time.time() - t_start:.1f}s — {len(self._rgb_file_lists)} samples ready."
        )

    def __len__(self) -> int:
        return len(self.df)

    def _load_image(self, file_list: List[Path], pil_mode: str) -> Image.Image:
        """
        Return a PIL Image for one sample, using the RAM cache when possible.

        Training: select a random frame from the sequence for diversity.
        Validation / test: always use the middle (cached) frame for consistency.

        Args:
            file_list: Sorted list of image Paths for this sample's folder.
            pil_mode:  'RGB' for colour frames, 'L' for depth frames.

        Returns:
            PIL Image of the selected frame.
        """
        if not file_list:
            return Image.new(pil_mode, (224, 224), color=128)

        selected_path = (
            random.choice(file_list)
            if self.is_train
            else file_list[len(file_list) // 2]
        )

        if selected_path in self._image_cache:
            return Image.fromarray(self._image_cache[selected_path])

        # Cache miss: fall back to disk read (rare during training)
        try:
            return Image.open(selected_path).convert(pil_mode)
        except Exception:
            return Image.new(pil_mode, (224, 224), color=128)

    def __getitem__(self, idx: int) -> Dict:
        row       = self.df.iloc[idx]
        rgb_image   = self._load_image(self._rgb_file_lists[idx],   "RGB")
        depth_image = self._load_image(self._depth_file_lists[idx], "L")

        if self.rgb_transform:
            rgb_image = self.rgb_transform(rgb_image)
        if self.depth_transform:
            depth_image = self.depth_transform(depth_image)

        sample = dict(
            rgb   = rgb_image,
            depth = depth_image,
            path  = str(row["path"]).replace("\\", "/"),
        )

        if self.is_train and "person_id" in row:
            sample["label"] = torch.tensor(
                self.id2label[row["person_id"]], dtype=torch.long
            )

        if "gallery_id" in row.index:
            sample["gallery_id"] = str(row["gallery_id"])

        return sample


# =============================================================================
# SECTION 5 — Identity-Balanced Batch Sampler
# =============================================================================

class BalancedIdentitySampler(Sampler):
    """
    Constructs batches with exactly P identities × K images per identity.

    Standard random sampling frequently produces batches where an identity
    appears only once, making positive pair mining for triplet loss impossible.
    This sampler guarantees at least K positive pairs per identity per batch.

    Args:
        dataset:       A TVRIDDataset with a populated label2idxs mapping.
        ids_per_batch: P — number of distinct identities per batch.
        imgs_per_id:   K — number of images sampled per identity per batch.
    """

    def __init__(
        self,
        dataset: TVRIDDataset,
        ids_per_batch: int,
        imgs_per_id: int,
    ) -> None:
        self.label2idxs  = dataset.label2idxs
        self.all_labels  = list(self.label2idxs.keys())
        self.ids_per_batch = ids_per_batch
        self.imgs_per_id   = imgs_per_id
        # Number of batches needed to cover all identities at least once
        self.num_batches = math.ceil(len(self.all_labels) / ids_per_batch)

    def __len__(self) -> int:
        return self.num_batches * self.ids_per_batch * self.imgs_per_id

    def __iter__(self):
        # Randomly select enough labels to fill all batches
        num_to_sample = min(len(self.all_labels), self.num_batches * self.ids_per_batch)
        selected_labels = random.sample(self.all_labels, num_to_sample)

        indices = []
        for label in selected_labels:
            candidate_indices = self.label2idxs[label]
            # Sample with replacement so identities with few images still get K samples
            chosen = random.choices(candidate_indices, k=self.imgs_per_id)
            indices.extend(chosen)

        random.shuffle(indices)
        return iter(indices)


# =============================================================================
# SECTION 6 — Model Architecture
# =============================================================================

def _patch_first_conv(backbone: nn.Module, target_in_channels: int) -> None:
    """
    Replace the first convolution layer to accept a different number of
    input channels, preserving pretrained weights via channel averaging.

    The new layer's weights are initialised by averaging the pretrained
    RGB weights across the channel dimension. This transfers ImageNet
    knowledge to single-channel (depth) inputs rather than random init.

    Supports:
        - ConvNeXt / ConvNeXt-V2: backbone.stem[0]
        - ResNet / ResNeXt / EfficientNet: backbone.conv1

    Args:
        backbone:             timm backbone module (mutated in-place).
        target_in_channels:   Desired number of input channels (e.g. 1 for depth).
    """
    # ConvNeXt stem
    if hasattr(backbone, "stem") and isinstance(backbone.stem, nn.Sequential):
        original_conv = backbone.stem[0]
        if isinstance(original_conv, nn.Conv2d) and original_conv.in_channels != target_in_channels:
            patched_conv = nn.Conv2d(
                in_channels  = target_in_channels,
                out_channels = original_conv.out_channels,
                kernel_size  = original_conv.kernel_size,
                stride       = original_conv.stride,
                padding      = original_conv.padding,
                bias         = original_conv.bias is not None,
            )
            with torch.no_grad():
                # Average RGB channel weights → single channel initialisation
                patched_conv.weight.copy_(original_conv.weight.mean(dim=1, keepdim=True))
                if original_conv.bias is not None:
                    patched_conv.bias.copy_(original_conv.bias)
            backbone.stem[0] = patched_conv
            print(
                f"[PatchConv] ConvNeXt stem[0]: "
                f"{original_conv.in_channels}ch → {target_in_channels}ch"
            )
        return

    # ResNet / ResNeXt conv1
    if hasattr(backbone, "conv1") and isinstance(backbone.conv1, nn.Conv2d):
        original_conv = backbone.conv1
        if original_conv.in_channels != target_in_channels:
            patched_conv = nn.Conv2d(
                in_channels  = target_in_channels,
                out_channels = original_conv.out_channels,
                kernel_size  = original_conv.kernel_size,
                stride       = original_conv.stride,
                padding      = original_conv.padding,
                bias         = False,
            )
            with torch.no_grad():
                patched_conv.weight.copy_(original_conv.weight.mean(dim=1, keepdim=True))
            backbone.conv1 = patched_conv
            print(
                f"[PatchConv] ResNet conv1: "
                f"{original_conv.in_channels}ch → {target_in_channels}ch"
            )
        return

    print(
        f"[PatchConv] WARNING: Could not locate first conv in "
        f"{type(backbone).__name__}. Depth stream may receive wrong input."
    )


class ModalityStream(nn.Module):
    """
    Single-modality feature extraction stream.

    Architecture:
        ConvNeXt-Base backbone (pretrained ImageNet-1k)
            → Global Average Pool  →  [B, 1024]
            → Linear(1024, embed_dim, bias=False)
            → BatchNorm1d(embed_dim)
            → [B, embed_dim]   (clean embedding for classifier + cross-modal loss)
            → Dropout(p)
            → [B, embed_dim]   (noisy embedding for triplet loss)

    The BNNeck design (Sun et al. 2019) provides two embedding branches:
    the clean branch is used for cosine distance at inference and for the
    classifier/cross-modal losses; the dropped branch is used for triplet
    mining so that dropout acts as a regulariser on the metric space.

    Args:
        backbone_name: timm model identifier string.
        embed_dim:     Output embedding dimension.
        in_channels:   1 for depth stream, 3 for RGB stream.
        use_pretrained: Whether to load ImageNet weights.
        dropout_prob:  Dropout probability on the triplet embedding branch.
    """

    def __init__(
        self,
        backbone_name: str = "convnext_base",
        embed_dim: int = 512,
        in_channels: int = 3,
        use_pretrained: bool = True,
        dropout_prob: float = 0.2,
    ) -> None:
        super().__init__()

        self.backbone = timm.create_model(
            backbone_name,
            pretrained  = use_pretrained,
            num_classes = 0,         # remove classification head
            global_pool = "avg",     # global average pool → feature vector
        )
        backbone_feat_dim = self.backbone.num_features  # 1024 for ConvNeXt-Base

        # Patch first conv for single-channel depth input
        if in_channels != 3:
            _patch_first_conv(self.backbone, in_channels)

        # BNNeck bottleneck: compress features and normalise for stable training
        self.bottleneck = nn.Sequential(
            nn.Linear(backbone_feat_dim, embed_dim, bias=False),
            nn.BatchNorm1d(embed_dim),
        )
        self.dropout = nn.Dropout(p=dropout_prob)

        # Conservative weight initialisation for the bottleneck
        nn.init.normal_(self.bottleneck[0].weight, mean=0.0, std=0.01)
        nn.init.constant_(self.bottleneck[1].bias, val=0.0)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input tensor of shape [B, C, H, W].

        Returns:
            clean_embedding:  [B, embed_dim] — for classifier & cross-modal loss.
            noisy_embedding:  [B, embed_dim] — dropout applied, for triplet loss.
        """
        backbone_features = self.backbone(x)       # [B, 1024]
        clean_embedding   = self.bottleneck(backbone_features)   # [B, 512]
        noisy_embedding   = self.dropout(clean_embedding)
        return clean_embedding, noisy_embedding


class TwoStreamReID(nn.Module):
    """
    Dual-stream Re-ID model with a shared classifier head.

    One ModalityStream processes RGB input; a second processes depth input.
    Both streams produce embeddings in the same 'embed_dim'-dimensional space
    because they share a single linear classifier. This shared head is the
    mechanism that aligns the two embedding spaces for cross-modal retrieval.

    At inference, embeddings from either or both streams can be compared
    directly using cosine similarity (inner product after L2 normalisation).

    Args:
        num_classes:   Number of person identities in the training set.
        backbone_name: timm backbone identifier (default: convnext_base).
        embed_dim:     Embedding space dimensionality (default: 512).
        dropout_prob:  Dropout probability for the triplet branch (default: 0.2).
    """

    def __init__(
        self,
        num_classes: int,
        backbone_name: str = "convnext_base",
        embed_dim: int = 512,
        dropout_prob: float = 0.2,
    ) -> None:
        super().__init__()
        self.rgb_stream   = ModalityStream(backbone_name, embed_dim, 3, True, dropout_prob)
        self.depth_stream = ModalityStream(backbone_name, embed_dim, 1, True, dropout_prob)
        # Shared head: both streams compete in the same classification space
        self.classifier   = nn.Linear(embed_dim, num_classes, bias=False)

    def forward(
        self,
        rgb_input:   Optional[torch.Tensor] = None,
        depth_input: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            rgb_input:   [B, 3, H, W] RGB tensor, or None to skip RGB stream.
            depth_input: [B, 1, H, W] depth tensor, or None to skip depth stream.

        Returns:
            Dictionary with keys:
                emb_rgb       — L2-normalised clean RGB embedding     [B, D]
                emb_rgb_tri   — L2-normalised noisy RGB embedding      [B, D]
                logits_rgb    — RGB classification logits              [B, num_classes]
                emb_depth     — L2-normalised clean depth embedding    [B, D]
                emb_depth_tri — L2-normalised noisy depth embedding    [B, D]
                logits_depth  — Depth classification logits            [B, num_classes]
        """
        outputs = {}

        if rgb_input is not None:
            clean_rgb, noisy_rgb = self.rgb_stream(rgb_input)
            outputs["emb_rgb"]      = F.normalize(clean_rgb, dim=1)
            outputs["emb_rgb_tri"]  = F.normalize(noisy_rgb, dim=1)
            outputs["logits_rgb"]   = self.classifier(clean_rgb)

        if depth_input is not None:
            clean_depth, noisy_depth = self.depth_stream(depth_input)
            outputs["emb_depth"]      = F.normalize(clean_depth, dim=1)
            outputs["emb_depth_tri"]  = F.normalize(noisy_depth, dim=1)
            outputs["logits_depth"]   = self.classifier(clean_depth)

        return outputs


# =============================================================================
# SECTION 7 — Loss Functions
# =============================================================================

class CrossModalAlignmentLoss(nn.Module):
    """
    Bidirectional InfoNCE loss that aligns RGB and depth embedding spaces.

    For each sample in a batch, its RGB embedding and depth embedding of
    the SAME person are treated as a positive pair. All cross-identity
    pairs are negatives. The temperature-scaled softmax encourages the
    positive pair similarity to be high relative to all negatives.

    This loss directly optimises the cross-modal track objective: an RGB
    query embedding should be nearest to the correct depth gallery embedding.

    Reference:
        Oord et al., "Representation Learning with Contrastive Predictive
        Coding", arXiv:1807.03748.

    Args:
        temperature: Softmax temperature τ. Lower = sharper distribution.
                     Typical range: 0.05 – 0.2.
    """

    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        rgb_embeddings:   torch.Tensor,
        depth_embeddings: torch.Tensor,
        labels:           torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            rgb_embeddings:   [B, D] L2-normalised RGB embeddings.
            depth_embeddings: [B, D] L2-normalised depth embeddings.
            labels:           [B]    Integer identity labels.

        Returns:
            Scalar cross-modal alignment loss.
        """
        # Cross-modal cosine similarity matrix: sim[i,j] = rgb_i · depth_j / τ
        similarity_matrix = (rgb_embeddings @ depth_embeddings.T) / self.temperature

        # Positive mask: 1 where labels[i] == labels[j], else 0
        positive_mask = (labels.unsqueeze(1) == labels.unsqueeze(0)).float()

        # InfoNCE: maximise log P(positive | all negatives)
        # Both directions: RGB→Depth and Depth→RGB
        loss_rgb_to_depth = (
            -(positive_mask * F.log_softmax(similarity_matrix,   dim=1)).sum(1)
            / positive_mask.sum(1).clamp(min=1)
        )
        loss_depth_to_rgb = (
            -(positive_mask * F.log_softmax(similarity_matrix.T, dim=1)).sum(1)
            / positive_mask.sum(1).clamp(min=1)
        )

        return (loss_rgb_to_depth.mean() + loss_depth_to_rgb.mean()) / 2.0


class BatchHardTripletLoss(nn.Module):
    """
    Batch-hard triplet loss with optional soft (softplus) margin.

    For each anchor in the batch:
        - Hardest positive: the same-identity sample with the LARGEST distance.
        - Hardest negative: the different-identity sample with the SMALLEST distance.

    Soft margin (softplus) provides smoother gradients throughout training
    compared to the hard-hinge (ReLU) formulation, which saturates at zero.

    Reference:
        Hermans et al., "In Defense of the Triplet Loss for Person Re-ID",
        arXiv:1703.07737.

    Args:
        margin:     Margin δ in the triplet constraint d(a,p) + δ < d(a,n).
        use_soft_margin: If True, use softplus instead of ReLU.
    """

    def __init__(self, margin: float = 0.3, use_soft_margin: bool = True) -> None:
        super().__init__()
        self.margin          = margin
        self.use_soft_margin = use_soft_margin

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            embeddings: [B, D] L2-normalised embedding vectors.
            labels:     [B]    Integer identity labels.

        Returns:
            Scalar mean triplet loss over valid (anchor has at least one positive) samples.
        """
        pairwise_distances = torch.cdist(embeddings, embeddings, p=2)

        same_identity    = labels.unsqueeze(1) == labels.unsqueeze(0)
        diagonal_mask    = torch.eye(pairwise_distances.size(0), dtype=torch.bool, device=pairwise_distances.device)
        positive_mask    = same_identity & ~diagonal_mask  # exclude self
        negative_mask    = ~same_identity

        # Hardest positive: maximum distance among same-identity pairs
        hardest_positive_dist = (pairwise_distances * positive_mask.float()).max(dim=1).values

        # Hardest negative: minimum distance among different-identity pairs
        # Large value added to same-identity distances to exclude them from min
        masked_negative_dist  = pairwise_distances + (~negative_mask).float() * 1e9
        hardest_negative_dist = masked_negative_dist.min(dim=1).values

        triplet_values = hardest_positive_dist - hardest_negative_dist + self.margin

        if self.use_soft_margin:
            per_sample_loss = F.softplus(triplet_values)
        else:
            per_sample_loss = F.relu(triplet_values)

        # Only average over anchors that have at least one valid positive
        valid_anchors = positive_mask.any(dim=1)
        if valid_anchors.any():
            return per_sample_loss[valid_anchors].mean()
        return per_sample_loss.mean() * 0.0


class CombinedReIDLoss(nn.Module):
    """
    Weighted combination of three complementary Re-ID training objectives.

    Loss = ce_weight      × CrossEntropy(logits, labels)
         + triplet_weight × BatchHardTriplet(embeddings, labels)
         + cross_weight   × CrossModalInfoNCE(rgb_emb, depth_emb, labels)

    The classification loss provides strong per-class gradient signal and
    prevents embedding collapse. The triplet loss directly optimises the
    distance structure of the embedding space. The cross-modal loss
    explicitly aligns the RGB and depth manifolds for cross-modal retrieval.

    Args:
        margin:          Triplet loss margin.
        ce_weight:       Weight for cross-entropy term.
        triplet_weight:  Weight for triplet loss term.
        label_smoothing: Label smoothing factor for cross-entropy.
        cross_weight:    Weight for cross-modal alignment term.
    """

    def __init__(
        self,
        margin:          float = 0.3,
        ce_weight:       float = 1.0,
        triplet_weight:  float = 1.0,
        label_smoothing: float = 0.1,
        cross_weight:    float = 0.5,
    ) -> None:
        super().__init__()
        self.ce_loss           = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.triplet_loss      = BatchHardTripletLoss(margin)
        self.cross_modal_loss  = CrossModalAlignmentLoss(temperature=0.07)
        self.ce_weight         = ce_weight
        self.triplet_weight    = triplet_weight
        self.cross_weight      = cross_weight

    def forward(
        self,
        logits:          torch.Tensor,
        embeddings:      torch.Tensor,
        labels:          torch.Tensor,
        rgb_embeddings:  Optional[torch.Tensor] = None,
        depth_embeddings: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            logits:           [B, num_classes] classification logits.
            embeddings:       [B, D] embeddings for triplet mining (dropout branch).
            labels:           [B] integer identity labels.
            rgb_embeddings:   [B, D] clean RGB embeddings for cross-modal loss.
            depth_embeddings: [B, D] clean depth embeddings for cross-modal loss.

        Returns:
            total_loss, ce_loss, triplet_loss, cross_modal_loss  (all scalars)
        """
        ce_loss      = self.ce_loss(logits, labels)
        triplet_loss = self.triplet_loss(embeddings, labels)

        if rgb_embeddings is not None and depth_embeddings is not None:
            cross_loss = self.cross_modal_loss(rgb_embeddings, depth_embeddings, labels)
        else:
            cross_loss = torch.tensor(0.0, device=logits.device)

        total_loss = (
            self.ce_weight      * ce_loss
            + self.triplet_weight * triplet_loss
            + self.cross_weight   * cross_loss
        )
        return total_loss, ce_loss, triplet_loss, cross_loss


# =============================================================================
# SECTION 8 — Learning Rate Scheduler
# =============================================================================

def build_lr_scheduler(
    optimizer:      torch.optim.Optimizer,
    warmup_epochs:  int,
    total_epochs:   int,
    min_lr:         float,
):
    """
    Build a linear warmup → cosine annealing learning rate schedule.

    Warmup prevents large gradient updates from destroying pretrained weights
    during the first few epochs. Cosine annealing then smoothly decays LR
    to min_lr over the remaining epochs.

    Args:
        optimizer:     The AdamW optimiser to schedule.
        warmup_epochs: Number of warmup epochs (LR ramps from lr*0.1 → lr).
        total_epochs:  Total training epochs.
        min_lr:        Minimum LR at the end of cosine decay.

    Returns:
        SequentialLR scheduler combining warmup and cosine phases.
    """
    from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

    warmup_scheduler = LinearLR(
        optimizer,
        start_factor = 0.1,
        end_factor   = 1.0,
        total_iters  = warmup_epochs,
    )
    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max   = total_epochs - warmup_epochs,
        eta_min = min_lr,
    )
    return SequentialLR(
        optimizer,
        schedulers = [warmup_scheduler, cosine_scheduler],
        milestones = [warmup_epochs],
    )


# =============================================================================
# SECTION 9 — Training & Validation Loops
# =============================================================================

def train_one_epoch(
    model:     TwoStreamReID,
    loader:    DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: CombinedReIDLoss,
    scaler:    GradScaler,
    device:    str,
    epoch:     int,
) -> Dict[str, float]:
    """
    Run one full pass over the training data.

    Uses mixed-precision (AMP) with gradient scaling for memory efficiency.
    Gradient accumulation is supported via CFG["accum_steps"]. Gradient
    clipping at norm 5.0 prevents instability from large early-epoch updates.

    Args:
        model:     TwoStreamReID model in training mode.
        loader:    DataLoader yielding batches with 'rgb', 'depth', 'label'.
        optimizer: AdamW optimiser.
        criterion: CombinedReIDLoss instance.
        scaler:    AMP GradScaler.
        device:    'cuda' or 'cpu'.
        epoch:     Current epoch number (for logging only).

    Returns:
        Dictionary with mean 'loss', 'ce', 'tri', 'acc' over the epoch.
    """
    model.train()
    accum_steps = CFG.get("accum_steps", 1)

    total_loss = total_ce = total_tri = 0.0
    num_correct = num_total = 0

    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(loader):
        rgb_input   = batch["rgb"  ].to(device, non_blocking=True)
        depth_input = batch["depth"].to(device, non_blocking=True)
        labels      = batch["label"].to(device, non_blocking=True)

        with autocast("cuda"):
            outputs = model(rgb_input, depth_input)

            # Compute loss for RGB stream (using depth embeddings for cross-modal term)
            rgb_loss, rgb_ce, rgb_tri, rgb_cross = criterion(
                logits           = outputs["logits_rgb"],
                embeddings       = outputs["emb_rgb_tri"],
                labels           = labels,
                rgb_embeddings   = outputs["emb_rgb"],
                depth_embeddings = outputs["emb_depth"],
            )

            # Compute loss for depth stream (same cross-modal embeddings, shared term)
            depth_loss, depth_ce, depth_tri, depth_cross = criterion(
                logits           = outputs["logits_depth"],
                embeddings       = outputs["emb_depth_tri"],
                labels           = labels,
                rgb_embeddings   = outputs["emb_rgb"],
                depth_embeddings = outputs["emb_depth"],
            )

            # Average stream losses; scale for gradient accumulation
            combined_loss = 0.5 * (rgb_loss + depth_loss) / accum_steps

        scaler.scale(combined_loss).backward()

        if (step + 1) % accum_steps == 0 or (step + 1) == len(loader):
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        total_loss  += combined_loss.detach().item()
        total_ce    += 0.5 * (rgb_ce.detach().item()  + depth_ce.detach().item())
        total_tri   += 0.5 * (rgb_tri.detach().item() + depth_tri.detach().item())
        num_correct += (outputs["logits_rgb"].detach().argmax(1) == labels).sum().item()
        num_total   += labels.size(0)

        if (step + 1) % 20 == 0:
            print(
                f"  Ep {epoch:02d} step {step+1:03d}/{len(loader):03d} | "
                f"loss={combined_loss.item() * accum_steps:.4f}  "
                f"ce={rgb_ce.item():.3f}  "
                f"tri={rgb_tri.item():.4f}  "
                f"cross={rgb_cross.item():.4f}"
            )

    n_steps = len(loader)
    return dict(
        loss = total_loss  / n_steps,
        ce   = total_ce    / n_steps,
        tri  = total_tri   / n_steps,
        acc  = num_correct / num_total,
    )


@torch.no_grad()
def validate(
    model:     TwoStreamReID,
    loader:    DataLoader,
    criterion: CombinedReIDLoss,
    device:    str,
) -> Dict[str, float]:
    """
    Evaluate the model on a held-out validation split.

    Args:
        model:     TwoStreamReID model.
        loader:    DataLoader for the validation set.
        criterion: CombinedReIDLoss instance.
        device:    'cuda' or 'cpu'.

    Returns:
        Dictionary with mean 'loss' and classification 'acc'.
    """
    model.eval()
    total_loss = num_correct = num_total = 0

    for batch in loader:
        rgb_input   = batch["rgb"  ].to(device)
        depth_input = batch["depth"].to(device)
        labels      = batch["label"].to(device)

        with autocast("cuda"):
            outputs = model(rgb_input, depth_input)

            rgb_loss, _, _, _ = criterion(
                logits           = outputs["logits_rgb"],
                embeddings       = outputs["emb_rgb_tri"],
                labels           = labels,
                rgb_embeddings   = outputs["emb_rgb"],
                depth_embeddings = outputs["emb_depth"],
            )
            depth_loss, _, _, _ = criterion(
                logits           = outputs["logits_depth"],
                embeddings       = outputs["emb_depth_tri"],
                labels           = labels,
                rgb_embeddings   = outputs["emb_rgb"],
                depth_embeddings = outputs["emb_depth"],
            )

        total_loss  += 0.5 * (rgb_loss + depth_loss).item()
        num_correct += (outputs["logits_rgb"].argmax(1) == labels).sum().item()
        num_total   += labels.size(0)

    return dict(
        loss = total_loss  / len(loader),
        acc  = num_correct / num_total,
    )


# =============================================================================
# SECTION 10 — Main Training Function
# =============================================================================

def run_training(track: str = "rgb", use_full_data: bool = False) -> Path:
    """
    Build, train, and save a TwoStreamReID model.

    A single training run produces one checkpoint that is shared across all
    three submission tracks (rgb, depth, cross). Training on the full dataset
    (use_full_data=True) is recommended for final submission; partial training
    with a validation split is useful for hyperparameter tuning.

    Checkpoint resume: if a checkpoint already exists at the expected path,
    training resumes from the saved epoch automatically.

    Args:
        track:         Used only for logging; the model itself is track-agnostic.
        use_full_data: If True, train on all 62 identities (no val split).

    Returns:
        Path to the saved checkpoint file.
    """
    print(f"\n{'='*60}")
    print(f"  Training track : {track.upper()}  |  full_data={use_full_data}")
    print(f"  Backbone       : {CFG['backbone']}  embed_dim={CFG['embed_dim']}")
    print(f"{'='*60}\n")

    # ── Build train / val DataFrames ──────────────────────────────────────────
    full_df = pd.read_csv(TRAIN_CSV)

    if use_full_data:
        train_df = full_df
        val_df   = None
    else:
        train_df, val_df = make_identity_split(TRAIN_CSV, val_fraction=CFG["val_split"])

    # ── Build datasets and loaders ────────────────────────────────────────────
    rgb_train_tfm, depth_train_tfm = build_transforms(CFG["img_size"], is_train=True)
    rgb_val_tfm,   depth_val_tfm   = build_transforms(CFG["img_size"], is_train=False)

    train_dataset = TVRIDDataset(train_df, TRAIN_DIR, rgb_train_tfm, depth_train_tfm, is_train=True)

    balanced_sampler = BalancedIdentitySampler(
        train_dataset,
        ids_per_batch = CFG["ids_per_batch"],
        imgs_per_id   = CFG["imgs_per_id"],
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size  = CFG["batch_size"],
        sampler     = balanced_sampler,
        drop_last   = True,
        num_workers = CFG["num_workers"],
        pin_memory  = CFG["pin_memory"],
        persistent_workers = CFG["num_workers"] > 0,
    )

    val_loader = None
    if val_df is not None:
        val_dataset = TVRIDDataset(val_df, TRAIN_DIR, rgb_val_tfm, depth_val_tfm, is_train=True)
        val_loader  = DataLoader(
            val_dataset,
            batch_size  = 64,
            shuffle     = False,
            num_workers = CFG["num_workers"],
            pin_memory  = CFG["pin_memory"],
            persistent_workers = CFG["num_workers"] > 0,
        )

    num_classes = train_dataset.num_classes
    print(f"Train: {len(train_dataset)} samples | {num_classes} identities")

    # ── Build model & optimiser ───────────────────────────────────────────────
    device = CFG["device"]
    model  = TwoStreamReID(
        num_classes   = num_classes,
        backbone_name = CFG["backbone"],
        embed_dim     = CFG["embed_dim"],
        dropout_prob  = CFG["dropout"],
    ).to(device)

    # Separate backbone and head parameters for differential learning rates
    # Backbone gets a lower LR to preserve pretrained representations
    backbone_params = [p for name, p in model.named_parameters() if "backbone" in name]
    head_params     = [p for name, p in model.named_parameters() if "backbone" not in name]

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": CFG["lr"] * 0.3},
            {"params": head_params,     "lr": CFG["lr"]},
        ],
        weight_decay = CFG["weight_decay"],
    )

    scheduler = build_lr_scheduler(
        optimizer,
        warmup_epochs = CFG["warmup_epochs"],
        total_epochs  = CFG["epochs"],
        min_lr        = CFG["min_lr"],
    )
    criterion = CombinedReIDLoss(
        margin          = CFG["triplet_margin"],
        ce_weight       = CFG["ce_weight"],
        triplet_weight  = CFG["triplet_weight"],
        label_smoothing = CFG["label_smoothing"],
        cross_weight    = CFG["cross_modal_weight"],
    )
    # growth_interval=100: less frequent loss scale updates → more stable early training
    grad_scaler = GradScaler("cuda", growth_interval=100)

    # ── Resume from checkpoint if available ───────────────────────────────────
    ckpt_path   = CKPT_DIR / "best_model.pt"
    start_epoch = 1

    if ckpt_path.exists():
        print(f"[Resume] Found checkpoint at {ckpt_path}, loading state...")
        checkpoint = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        if "optimizer_state" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
        if "scheduler_state" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state"])
        if "scaler_state" in checkpoint:
            grad_scaler.load_state_dict(checkpoint["scaler_state"])
        start_epoch = checkpoint["epoch"] + 1
        print(f"[Resume] Continuing from epoch {start_epoch}")
    else:
        print("[Resume] No checkpoint found — starting from scratch.")

    # ── Training loop ─────────────────────────────────────────────────────────
    best_val_loss = float("inf")

    for epoch in range(start_epoch, CFG["epochs"] + 1):
        epoch_start = time.time()

        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion, grad_scaler, device, epoch
        )
        scheduler.step()

        # Periodic VRAM cleanup to prevent fragmentation over long runs
        if epoch % 25 == 0:
            torch.cuda.empty_cache()

        val_log = ""
        if val_loader is not None:
            val_metrics = validate(model, val_loader, criterion, device)
            val_log = f"| Val loss={val_metrics['loss']:.4f} acc={val_metrics['acc']:.3f}"
            if val_metrics["loss"] < best_val_loss:
                best_val_loss = val_metrics["loss"]
                val_log += "  ✓"

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:03d}/{CFG['epochs']} ({time.time()-epoch_start:.1f}s) | "
            f"Train loss={train_metrics['loss']:.4f}  "
            f"ce={train_metrics['ce']:.4f}  "
            f"tri={train_metrics['tri']:.4f}  "
            f"acc={train_metrics['acc']:.3f} | "
            f"lr={current_lr:.2e} "
            + val_log
        )

    # ── Save final checkpoint (unconditional — last epoch always saved) ───────
    torch.save(
        {
            "epoch":           CFG["epochs"],
            "model_state":     model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state":    grad_scaler.state_dict(),
            "num_classes":     num_classes,
            "track":           track,
            "cfg":             CFG,
        },
        ckpt_path,
    )

    assert ckpt_path.exists(), f"[ERROR] Checkpoint save failed: {ckpt_path}"
    print(f"\nCheckpoint saved → {ckpt_path}  ({ckpt_path.stat().st_size / 1024:.0f} KB)")
    return ckpt_path


# =============================================================================
# SECTION 11 — Feature Extraction
# =============================================================================

@torch.no_grad()
def extract_features(
    model:    TwoStreamReID,
    loader:   DataLoader,
    device:   str,
    modality: str = "rgb",
) -> Tuple[np.ndarray, List[str], List[str]]:
    """
    Run inference and return L2-normalised embeddings for all samples.

    Args:
        model:    TwoStreamReID in eval mode.
        loader:   DataLoader for the test set.
        device:   'cuda' or 'cpu'.
        modality: 'rgb' or 'depth' — which embedding stream to return.

    Returns:
        features:    [N, D] float32 numpy array of L2-normalised embeddings.
        path_list:   List of relative sample paths (for result matching).
        gallery_ids: List of gallery_id strings (empty string if not present).
    """
    model.eval()
    feature_batches = []
    path_list       = []
    gallery_ids     = []

    embedding_key = "emb_rgb" if modality == "rgb" else "emb_depth"

    for batch in loader:
        rgb_input   = batch["rgb"  ].to(device)
        depth_input = batch["depth"].to(device)

        with autocast("cuda"):
            outputs = model(rgb_input, depth_input)

        feature_batches.append(outputs[embedding_key].cpu().float().numpy())
        path_list.extend(batch["path"])
        gallery_ids.extend(batch.get("gallery_id", [""] * len(batch["path"])))

    features = np.concatenate(feature_batches, axis=0)
    return features, path_list, [str(gid) for gid in gallery_ids]


# =============================================================================
# SECTION 12 — K-Reciprocal Re-Ranking
# =============================================================================

def re_ranking(
    query_features:   np.ndarray,
    gallery_features: np.ndarray,
    k1:               int   = 20,
    k2:               int   = 6,
    lambda_value:     float = 0.3,
) -> np.ndarray:
    """
    K-reciprocal re-ranking for Re-ID (Zhong et al., CVPR 2017).

    Refines an initial distance matrix by exploiting mutual nearest-neighbour
    structure. If sample A ranks B highly but B does not rank A highly, their
    similarity is down-weighted. This eliminates many false positives caused
    by cross-identity appearance confusion.

    Algorithm:
        1. Compute full pairwise L2 distance matrix over queries + gallery.
        2. For each sample, find its k1-reciprocal nearest neighbours
           (those that also list it among their own k1 neighbours).
        3. Expand reciprocal sets by merging sets with 2/3 overlap.
        4. Compute soft Jaccard distance from the expanded sets.
        5. Final distance = (1 - λ) × Jaccard + λ × original L2.

    Args:
        query_features:   [N_q, D] L2-normalised query embeddings.
        gallery_features: [N_g, D] L2-normalised gallery embeddings.
        k1:               Neighbourhood size for reciprocal set computation.
        k2:               Neighbourhood size for local query expansion.
        lambda_value:     Weight of original distance in final blend (0 = pure Jaccard).

    Returns:
        final_distance: [N_q, N_g] refined distance matrix.
    """
    all_features = np.concatenate([query_features, gallery_features], axis=0)
    n_query, n_total = len(query_features), len(all_features)

    # Compute pairwise squared L2 distances (clipped to avoid negative floats)
    feature_tensor = torch.tensor(all_features)
    pairwise_dist  = 2.0 - 2.0 * (feature_tensor @ feature_tensor.T).numpy()
    pairwise_dist  = np.clip(pairwise_dist, 0.0, None)

    # Step 1: Build k-reciprocal sets for every sample
    reciprocal_sets = []
    for i in range(n_total):
        # k1 nearest neighbours of i (excluding self)
        neighbours_of_i = np.argsort(pairwise_dist[i])[: k1 + 1]
        neighbours_of_i = neighbours_of_i[neighbours_of_i != i][:k1]
        # Reciprocal: keep only neighbours that also list i as a neighbour
        reciprocal = [
            j for j in neighbours_of_i
            if i in np.argsort(pairwise_dist[j])[: k1 + 1]
        ]
        reciprocal_sets.append(set(reciprocal))

    # Step 2: Expand reciprocal sets by merging highly overlapping sets
    soft_weight_matrix = np.zeros((n_total, n_total), dtype=np.float32)

    for i in range(n_total):
        expanded_set = reciprocal_sets[i].copy()

        for j in list(expanded_set):
            intersection_size = len(reciprocal_sets[i] & reciprocal_sets[j])
            if intersection_size >= (2.0 / 3.0) * len(reciprocal_sets[j]):
                expanded_set |= reciprocal_sets[j]

        # Include self and sort by distance for local query expansion
        expanded_list = sorted(expanded_set | {i}, key=lambda x: pairwise_dist[i][x])
        top_k2        = expanded_list[:k2]

        # Soft assignment weights via negative exponential of distance
        distances_to_k2 = np.exp(-pairwise_dist[i][top_k2])
        soft_weight_matrix[i, top_k2] = distances_to_k2 / distances_to_k2.sum()

    # Step 3: Compute Jaccard distance between query and gallery distributions
    query_weights   = soft_weight_matrix[:n_query]    # [N_q, N_total]
    gallery_weights = soft_weight_matrix[n_query:]    # [N_g, N_total]

    jaccard_distance = np.zeros((n_query, len(gallery_features)), dtype=np.float32)
    for qi in range(n_query):
        intersection = np.minimum(query_weights[qi], gallery_weights).sum(axis=1)
        union        = np.maximum(query_weights[qi], gallery_weights).sum(axis=1) + 1e-9
        jaccard_distance[qi] = 1.0 - (intersection / union)

    # Step 4: Blend Jaccard and original distance
    original_distance = pairwise_dist[:n_query, n_query:]
    final_distance    = (1.0 - lambda_value) * jaccard_distance + lambda_value * original_distance

    return final_distance


# =============================================================================
# SECTION 13 — Ranking Generation
# =============================================================================

def generate_rankings(
    ckpt_path:   Path,
    track:       str,
    test_csv:    Path = TEST_CSV,
    test_dir:    Path = TEST_DIR,
    output_path: Optional[Path] = None,
) -> Path:
    """
    Load a checkpoint, extract features, run re-ranking, and write a rankings CSV.

    Cross-modal gallery fusion: for the 'cross' track, gallery embeddings are
    formed by averaging the RGB and depth stream outputs, giving a richer
    representation than using depth alone.

    Output CSV columns:
        query_gallery_id, query_path, gallery_id, gallery_path, rank, distance

    Args:
        ckpt_path:   Path to a saved model checkpoint (.pt file).
        track:       One of 'rgb', 'depth', 'cross'.
        test_csv:    Path to the test set CSV file.
        test_dir:    Root directory containing test images.
        output_path: Destination path for the output CSV (auto-named if None).

    Returns:
        Path to the written rankings CSV.
    """
    print(f"\n[Rankings] Track={track.upper()}  |  Checkpoint: {ckpt_path}")

    device     = CFG["device"]
    checkpoint = torch.load(ckpt_path, map_location=device)

    model = TwoStreamReID(
        num_classes   = checkpoint["num_classes"],
        backbone_name = checkpoint["cfg"]["backbone"],
        embed_dim     = checkpoint["cfg"]["embed_dim"],
        dropout_prob  = checkpoint["cfg"]["dropout"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    print(f"  Loaded epoch {checkpoint['epoch']}, {checkpoint['num_classes']} identities")

    # Build test dataset and loader
    test_df          = pd.read_csv(test_csv)
    rgb_tfm, dep_tfm = build_transforms(CFG["img_size"], is_train=False)
    test_dataset     = TVRIDDataset(test_df, test_dir, rgb_tfm, dep_tfm, is_train=False)
    test_loader      = DataLoader(
        test_dataset,
        batch_size  = 64,
        shuffle     = False,
        num_workers = CFG["num_workers"],
        pin_memory  = CFG["pin_memory"],
    )

    # Extract query and gallery features based on track
    if track == "cross":
        # Query: RGB embeddings (per competition specification)
        query_features, query_paths, query_gids = extract_features(
            model, test_loader, device, modality="rgb"
        )
        # Gallery: average RGB + depth embeddings for richer representation
        gallery_rgb,    gallery_paths, gallery_gids = extract_features(
            model, test_loader, device, modality="rgb"
        )
        gallery_depth, _, _ = extract_features(
            model, test_loader, device, modality="depth"
        )
        gallery_features = (gallery_rgb + gallery_depth) / 2.0
        gallery_features = gallery_features / np.linalg.norm(
            gallery_features, axis=1, keepdims=True
        )
    else:
        modality = "rgb" if track == "rgb" else "depth"
        features, paths, gids = extract_features(model, test_loader, device, modality)
        query_features   = gallery_features = features
        query_paths      = gallery_paths    = paths
        query_gids       = gallery_gids     = gids

    print(f"  Query features: {query_features.shape}  Gallery: {gallery_features.shape}")
    print("  Running k-reciprocal re-ranking...")

    distance_matrix = re_ranking(
        query_features, gallery_features, k1=20, k2=6, lambda_value=0.3
    )

    # Build ranking rows
    rows = []
    for qi in range(len(query_paths)):
        sample_distances = distance_matrix[qi].copy()

        # For same-modality tracks, exclude the query sample from its own gallery
        if track != "cross":
            sample_distances[qi] = 1e9  # push self to last rank

        ranked_gallery_indices = np.argsort(sample_distances)  # ascending distance

        for rank_position, gallery_idx in enumerate(ranked_gallery_indices, start=1):
            rows.append({
                "query_gallery_id": query_gids[qi],
                "query_path"      : query_paths[qi],
                "gallery_id"      : gallery_gids[gallery_idx],
                "gallery_path"    : gallery_paths[gallery_idx],
                "rank"            : rank_position,
                "distance"        : float(sample_distances[gallery_idx]),
            })

    if output_path is None:
        output_path = OUTPUT_DIR / f"rankings_{track}.csv"

    pd.DataFrame(rows).to_csv(output_path, index=False)
    print(f"  → Saved {len(rows):,} rows to {output_path}")
    return output_path


# =============================================================================
# SECTION 14 — Local Evaluation
# =============================================================================

def local_eval(
    rankings_csv: str,
    labels_csv:   str,
    track:        str = "rgb",
    top_k:        Tuple[int, ...] = (1, 5, 10),
) -> None:
    """
    Compute CMC@k and mAP from a rankings CSV against ground-truth labels.

    Useful for offline evaluation before submitting to the competition server.
    The query sample is excluded from its own gallery (standard Re-ID protocol).

    Args:
        rankings_csv: Path to a rankings_{track}.csv file.
        labels_csv:   Path to a CSV with 'path' and 'person_id' columns.
        track:        Track name (for display only).
        top_k:        Tuple of k values for CMC@k computation.
    """
    rankings_df = pd.read_csv(rankings_csv)
    labels_df   = pd.read_csv(labels_csv)[["path", "person_id"]]

    path_to_pid = dict(zip(labels_df["path"], labels_df["person_id"]))
    rankings_df["query_pid"]   = rankings_df["query_path"].map(path_to_pid)
    rankings_df["gallery_pid"] = rankings_df["gallery_path"].map(path_to_pid)
    rankings_df["is_match"]    = (rankings_df["query_pid"] == rankings_df["gallery_pid"]).astype(int)

    average_precisions = []
    cmc_hits = {k: [] for k in top_k}

    for query_path, query_group in rankings_df.groupby("query_path"):
        query_group = query_group.sort_values("rank")
        # Exclude the query itself from its gallery (standard protocol)
        query_group = query_group[query_group["gallery_path"] != query_path].reset_index(drop=True)
        match_flags = query_group["is_match"].values

        for k in top_k:
            cmc_hits[k].append(int(match_flags[:k].any()))

        num_relevant = match_flags.sum()
        if num_relevant == 0:
            average_precisions.append(0.0)
            continue

        # Average Precision: mean of precision-at-k values at each correct retrieval
        precision_at_hits = []
        num_correct = 0
        for position, is_correct in enumerate(match_flags):
            if is_correct:
                num_correct += 1
                precision_at_hits.append(num_correct / (position + 1))
        average_precisions.append(np.mean(precision_at_hits))

    print(f"\n── Local Evaluation [{track.upper()}] ──────────────────")
    for k in top_k:
        print(f"  CMC@{k:<2} = {np.mean(cmc_hits[k]):.4f}")
    print(f"  mAP    = {np.mean(average_precisions):.4f}")


# =============================================================================
# SECTION 15 — Full Pipeline Entry Point
# =============================================================================

def main(use_full_data: bool = True) -> None:
    """
    Run the complete TVRID submission pipeline:
        1. Train a single TwoStreamReID model.
        2. Generate rankings for rgb, depth, and cross tracks.
        3. Package the three CSV files into submission.zip.

    Args:
        use_full_data: If True, train on all 62 identities (recommended for
                       final submission). If False, holds out 15% of IDs for
                       validation monitoring.
    """
    # ── Train once; the checkpoint is reused for all three tracks ─────────────
    checkpoint_path = run_training(track="rgb", use_full_data=use_full_data)

    # ── Generate ranked lists for all tracks ──────────────────────────────────
    ranking_file_paths = {}
    for track in ["rgb", "depth", "cross"]:
        out_csv = OUTPUT_DIR / f"rankings_{track}.csv"
        generate_rankings(checkpoint_path, track=track, output_path=out_csv)
        ranking_file_paths[track] = out_csv

    # ── Package into submission ZIP ───────────────────────────────────────────
    zip_path = OUTPUT_DIR / "submission.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zip_file:
        for track, csv_path in ranking_file_paths.items():
            zip_file.write(csv_path, arcname=csv_path.name)

    print(f"\n{'='*60}")
    print(f"  submission.zip → {zip_path}")
    with zipfile.ZipFile(zip_path) as zip_file:
        for entry_name in zip_file.namelist():
            size_kb = zip_file.getinfo(entry_name).file_size / 1024
            print(f"    {entry_name}  ({size_kb:.0f} KB)")
    print(f"{'='*60}\n")


# =============================================================================
# Entry Point
# =============================================================================

if __name__ == "__main__":
    main(use_full_data=True)
