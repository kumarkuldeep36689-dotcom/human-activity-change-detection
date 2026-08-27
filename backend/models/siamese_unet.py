"""
Siamese U-Net Deep Learning Architecture for Satellite Bi-Temporal Change Detection
Extracts deep spatial-spectral embeddings from Image T1 and Image T2 using weight-shared twin encoders,
computes multi-scale differential cross-attention, and decodes into multi-class human activity masks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class ResidualConvBlock(nn.Module):
    """Residual Convolutional Block with BatchNorm and LeakyReLU."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.LeakyReLU(0.1, inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + residual)
        return out


class CrossTemporalAttention(nn.Module):
    """
    Bi-temporal Cross Attention Module.
    Models spatial-temporal correlations between T1 and T2 feature maps
    to focus on structural human modifications while rejecting natural variations.
    """
    def __init__(self, channels):
        super().__init__()
        self.query = nn.Conv2d(channels, channels // 4, kernel_size=1)
        self.key = nn.Conv2d(channels, channels // 4, kernel_size=1)
        self.value = nn.Conv2d(channels, channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, f1, f2):
        # Difference feature
        diff = torch.abs(f2 - f1)
        b, c, h, w = diff.size()
        
        q = self.query(f2).view(b, -1, h * w).permute(0, 2, 1) # B x HW x C/4
        k = self.key(f1).view(b, -1, h * w)                     # B x C/4 x HW
        attn = torch.softmax(torch.bmm(q, k), dim=-1)           # B x HW x HW
        
        v = self.value(diff).view(b, -1, h * w)                 # B x C x HW
        out = torch.bmm(v, attn.permute(0, 2, 1)).view(b, c, h, w)
        return f2 + self.gamma * out


class SiameseUNetChangeDetector(nn.Module):
    """
    Siamese U-Net with Shared Feature Extractor and Multi-Head Anthropogenic Classifier.
    """
    def __init__(self, in_channels=3, num_classes=8):
        super().__init__()
        # Number of classes:
        # 0: No Change / Natural Background
        # 1: New Buildings & Urban Construction
        # 2: Road Development & Infrastructure
        # 3: Industrial Expansion
        # 4: Deforestation & Canopy Loss
        # 5: Agricultural Land Conversion
        # 6: Mining & Land Excavation
        # 7: Urban Sprawl & Surface Hardening
        self.num_classes = num_classes

        # Shared Twin Encoder Layers
        self.enc1 = ResidualConvBlock(in_channels, 32)
        self.enc2 = ResidualConvBlock(32, 64)
        self.enc3 = ResidualConvBlock(64, 128)
        self.enc4 = ResidualConvBlock(128, 256)
        self.pool = nn.MaxPool2d(2, 2)

        # Cross Temporal Attention at Bottleneck
        self.cross_attn = CrossTemporalAttention(256)

        # Decoder Blocks
        self.up3 = nn.ConvTranspose2d(256 * 2, 128, kernel_size=2, stride=2)
        self.dec3 = ResidualConvBlock(128 + 128 * 2, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = ResidualConvBlock(64 + 64 * 2, 64)

        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = ResidualConvBlock(32 + 32 * 2, 32)

        # Multi-Headed Output Layers
        # 1. Binary Change Mask (Is change present?)
        self.binary_head = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(16, 1, kernel_size=1)
        )

        # 2. Multi-Class Semantic Change Mask (What changed?)
        self.semantic_head = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(32, num_classes, kernel_size=1)
        )

        # 3. Uncertainty / Confidence Map
        self.confidence_head = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def extract_encoder_features(self, x):
        """Runs single branch through shared encoder."""
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        return e1, e2, e3, e4

    def forward(self, t1, t2):
        # 1. Shared feature extraction for T1 and T2
        e1_t1, e2_t1, e3_t1, e4_t1 = self.extract_encoder_features(t1)
        e1_t2, e2_t2, e3_t2, e4_t2 = self.extract_encoder_features(t2)

        # 2. Bottleneck difference and cross attention
        f4_diff = torch.abs(e4_t2 - e4_t1)
        f4_attn = self.cross_attn(e4_t1, e4_t2)
        f4_combined = torch.cat([f4_diff, f4_attn], dim=1) # 256*2 channels

        # 3. Multi-scale decoding with bi-temporal skip connections
        d3 = self.up3(f4_combined)
        d3 = torch.cat([d3, torch.abs(e3_t2 - e3_t1), e3_t2], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, torch.abs(e2_t2 - e2_t1), e2_t2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, torch.abs(e1_t2 - e1_t1), e1_t2], dim=1)
        d1 = self.dec1(d1)

        # 4. Multi-head predictions
        binary_logits = self.binary_head(d1)
        semantic_logits = self.semantic_head(d1)
        confidence_map = self.confidence_head(d1)

        return {
            "binary_logits": binary_logits,
            "semantic_logits": semantic_logits,
            "confidence_map": confidence_map
        }
