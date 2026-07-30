
import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureExtractor(nn.Module):
    """F(·) = 3 层 conv+pool
    输入: (B, 3, 64, 64)
    输出: flatten (B, 3136) + feat_map (B, 64, 7, 7) (供分析/调试用, 不接 Decoder)
    无末端 FC, 主干输出即是 raw flatten
    """
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu1 = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(2, 2, 0)              # 64 -> 32

        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.relu2 = nn.ReLU(inplace=True)
        self.pool2 = nn.MaxPool2d(2, 2, 0)              # 32 -> 16

        self.conv3 = nn.Conv2d(32, 64, kernel_size=5, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.relu3 = nn.ReLU(inplace=True)
        self.pool3 = nn.MaxPool2d(2, 2, 0)             # 16 -> 7

    def forward(self, x):
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu3(self.bn3(self.conv3(x))))
        feat_map = x                                    # (B, 64, 7, 7)
        flatten = x.view(x.size(0), -1)                 # (B, 3136)
        return flatten, feat_map


class MRDecoder(nn.Module):
    """3 层反卷积 Decoder
    输入是 fc3 之后的 1024 维瓶颈向量 (共享决策分支的瓶颈层), 不是主干末端 feat_map
    输出: patch 重建 (B, 3, 16, 16), 与 mask_region 做 L1
    流程: 1024 维 -> reshape (1024, 1, 1) -> deconv1 -> deconv2 -> deconv3 -> patch (16x16x3)
    """
    def __init__(self, in_dim=1024, mask_size=16):
        super().__init__()
        self.mask_size = mask_size
        # 起始通道配为 1024 (Codice 极小尺寸 -> 大尺寸上采样)
        # 第一层 deconv: (1024,1,1) -> 用 ConvTranspose 把 1x1 -> 4x4, 通道 1024 -> 512
        self.deconv1 = nn.ConvTranspose2d(in_dim, 512, kernel_size=4, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(512)
        self.relu1 = nn.ReLU(inplace=True)

        # 第二层 deconv: 4x4 -> 8x8, 通道 512 -> 128
        self.deconv2 = nn.ConvTranspose2d(512, 128, kernel_size=4, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.relu2 = nn.ReLU(inplace=True)

        # 第三层 deconv: 8x8 -> 16x16, 通道 128 -> 3
        self.deconv3 = nn.ConvTranspose2d(128, 3, kernel_size=4, stride=2, padding=1)

    def forward(self, bottleneck_feat):
        """bottleneck_feat: (B, 1024) (决策分支 fc3 之后的输出)"""
        b = bottleneck_feat.size(0)
        # reshape 到 (B, 1024, 1, 1) 以适配 ConvTranspose2d
        x = bottleneck_feat.view(b, -1, 1, 1)
        x = self.relu1(self.bn1(self.deconv1(x)))           # (B, 512, 4, 4)
        x = self.relu2(self.bn2(self.deconv2(x)))           # (B, 128, 8, 8)
        x = torch.sigmoid(self.deconv3(x))                  # (B, 3, 16, 16)
        return x