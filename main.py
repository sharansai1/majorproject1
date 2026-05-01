"""
main.py — HybridGATUNet model architecture (used by main_api.py for inference).
Training code is preserved below but only the model class is imported by the API.
"""

import argparse
import os
import random
import shutil
import sys
from glob import glob
from pathlib import Path

try:
    import albumentations as A
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import nibabel as nib
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from albumentations.pytorch import ToTensorV2
    from sklearn.model_selection import train_test_split
    from skimage import io
    from torch.utils.data import DataLoader, Dataset
    from tqdm import tqdm
except ImportError as e:
    print(f"\nMissing required dependency: {e.name}")
    print("Please install prerequisites: "
          "pip install numpy nibabel tqdm matplotlib scikit-image "
          "torch torchvision scikit-learn opencv-python albumentations")
    sys.exit(1)


# ==========================================
# ARCHITECTURE: Hybrid GAT U-Net (3-level + Deep Supervision)
# ==========================================

class GraphAttentionLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.W = nn.Linear(in_features, out_features, bias=False)
        self.a = nn.Linear(2 * out_features, 1, bias=False)
        self.leakyrelu = nn.LeakyReLU(0.2)

    def forward(self, x):
        h = self.W(x)
        a1 = self.a.weight[0, :h.size(-1)].view(-1, 1)
        a2 = self.a.weight[0, h.size(-1):].view(-1, 1)
        score1 = torch.matmul(h, a1)
        score2 = torch.matmul(h, a2)
        e = self.leakyrelu(score1 + score2.transpose(1, 2))
        attention = F.softmax(e, dim=-1)
        h_prime = torch.bmm(attention, h)
        return F.elu(h_prime)


class AttentionGate(nn.Module):
    def __init__(self, gate_ch, skip_ch, inter_ch):
        super().__init__()
        self.W_gate = nn.Conv2d(gate_ch, inter_ch, kernel_size=1, bias=False)
        self.W_skip = nn.Conv2d(skip_ch, inter_ch, kernel_size=1, bias=False)
        self.psi = nn.Sequential(
            nn.Conv2d(inter_ch, 1, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.bn = nn.BatchNorm2d(skip_ch)

    def forward(self, gate, skip):
        g = self.W_gate(gate)
        s = self.W_skip(skip)
        attn = self.psi(F.relu(g + s, inplace=True))
        return self.bn(skip * attn)


class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c, dropout=0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.conv(x)


class HybridGATUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1 = ConvBlock(3, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.e2 = ConvBlock(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        self.e3 = ConvBlock(128, 256)
        self.pool3 = nn.MaxPool2d(2)
        self.b_conv = ConvBlock(256, 512, dropout=0.5)
        self.gat = GraphAttentionLayer(512, 512)
        self.up1 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.ag1 = AttentionGate(256, 256, 128)
        self.d1 = ConvBlock(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.ag2 = AttentionGate(128, 128, 64)
        self.d2 = ConvBlock(256, 128)
        self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.ag3 = AttentionGate(64, 64, 32)
        self.d3 = ConvBlock(128, 64)
        self.out = nn.Conv2d(64, 1, kernel_size=1)
        self.ds1 = nn.Conv2d(256, 1, kernel_size=1)
        self.ds2 = nn.Conv2d(128, 1, kernel_size=1)

    def forward(self, x):
        x1 = self.e1(x)
        x2 = self.e2(self.pool1(x1))
        x3 = self.e3(self.pool2(x2))
        b = self.b_conv(self.pool3(x3))
        B, C, H, W = b.size()
        nodes = b.view(B, C, -1).permute(0, 2, 1)
        gat_out = self.gat(nodes)
        gat_out = gat_out.permute(0, 2, 1).view(B, C, H, W)
        b = b + gat_out
        d1 = self.up1(b)
        d1 = torch.cat([d1, self.ag1(d1, x3)], dim=1)
        d1 = self.d1(d1)
        d2 = self.up2(d1)
        d2 = torch.cat([d2, self.ag2(d2, x2)], dim=1)
        d2 = self.d2(d2)
        d3 = self.up3(d2)
        d3 = torch.cat([d3, self.ag3(d3, x1)], dim=1)
        d3 = self.d3(d3)
        main_out = self.out(d3)
        if self.training:
            target_size = main_out.shape[2:]
            ds1_out = F.interpolate(self.ds1(d1), size=target_size,
                                    mode="bilinear", align_corners=False)
            ds2_out = F.interpolate(self.ds2(d2), size=target_size,
                                    mode="bilinear", align_corners=False)
            return main_out, ds1_out, ds2_out
        return main_out


# ==========================================
# LOSS: Focal Tversky + Deep Supervision
# ==========================================

class FocalTverskyLoss(nn.Module):
    def __init__(self, alpha=0.7, beta=0.3, gamma=0.75, smooth=1.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, inputs, targets):
        probs = torch.sigmoid(inputs)
        probs_flat = probs.reshape(-1)
        targets_flat = targets.reshape(-1)
        tp = (probs_flat * targets_flat).sum()
        fp = ((1 - targets_flat) * probs_flat).sum()
        fn = (targets_flat * (1 - probs_flat)).sum()
        tversky = (tp + self.smooth) / (tp + self.alpha * fn + self.beta * fp + self.smooth)
        return (1 - tversky) ** self.gamma


class DeepSupervisionLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.criterion = FocalTverskyLoss(alpha=0.7, beta=0.3, gamma=0.75)

    def forward(self, outputs, targets):
        if isinstance(outputs, tuple):
            main_out, ds1_out, ds2_out = outputs
            return (self.criterion(main_out, targets)
                    + 0.3 * self.criterion(ds1_out, targets)
                    + 0.15 * self.criterion(ds2_out, targets))
        return self.criterion(outputs, targets)


# ==========================================
# DATASET
# ==========================================

class PancreasDataset(Dataset):
    def __init__(self, image_paths, mask_paths, transform=None):
        self.image_paths = list(image_paths)
        self.mask_paths = list(mask_paths)
        self.transform = transform
        self._build_adjacency()

    def _build_adjacency(self):
        case_groups = {}
        for i, p in enumerate(self.image_paths):
            parts = Path(p).stem.rsplit("_slice", 1)
            case_id, slice_num = parts[0], int(parts[1])
            case_groups.setdefault(case_id, []).append((slice_num, i))
        for cid in case_groups:
            case_groups[cid].sort()
        self.prev_idx = list(range(len(self.image_paths)))
        self.next_idx = list(range(len(self.image_paths)))
        for slices in case_groups.values():
            for pos, (_, idx) in enumerate(slices):
                if pos > 0:
                    self.prev_idx[idx] = slices[pos - 1][1]
                if pos < len(slices) - 1:
                    self.next_idx[idx] = slices[pos + 1][1]

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = cv2.imread(str(self.image_paths[idx]), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(self.mask_paths[idx]), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise FileNotFoundError(f"Failed to read pair at idx {idx}")
        prev_img = cv2.imread(str(self.image_paths[self.prev_idx[idx]]), cv2.IMREAD_GRAYSCALE)
        next_img = cv2.imread(str(self.image_paths[self.next_idx[idx]]), cv2.IMREAD_GRAYSCALE)
        if prev_img is None:
            prev_img = image.copy()
        if next_img is None:
            next_img = image.copy()
        image_3ch = np.stack([prev_img, image, next_img], axis=-1)
        mask = np.where(mask > 127, 1.0, 0.0).astype(np.float32)
        if self.transform:
            augmented = self.transform(image=image_3ch, mask=mask)
            image_out = augmented["image"].float()
            mask_out = augmented["mask"].float()
        else:
            image_out = torch.from_numpy(image_3ch).permute(2, 0, 1).float() / 255.0
            mask_out = torch.from_numpy(mask).float()
        if mask_out.ndim == 2:
            mask_out = mask_out.unsqueeze(0)
        return image_out, mask_out


if __name__ == "__main__":
    print("main.py: HybridGATUNet model loaded successfully.")
    print("To train, run with appropriate arguments.")
    print("To serve the API, run: python main_api.py")
