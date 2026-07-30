"""
MSTAR 数据加载器
MSTAR 10 类加载器, 支持基类+增量类划分和 K-shot 采样
"""
import numpy as np
import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import datasets


class MSTAR(Dataset):
    """MSTAR 数据集 - 支持类别子集选择 + 少样本 K 采样"""

    def __init__(self, root, classes=range(10), train=True,
                 transform=None, k_shot=None):
        """
        Args:
            root: MSTAR 目录 (子文件夹每类)
            classes: 选用的类别范围 range(s, s+num_classes)
            train: True=训练集, False=测试集
            transform: torchvision transforms
            k_shot: 少样本设置下, 每类样本数 K (None=用全部)
        """
        super().__init__()
        self.root = root
        self.classes = classes
        self.train = train
        self.transform = transform
        self.k_shot = k_shot

        x = datasets.ImageFolder(root)
        self.data, self.targets = [], []
        for i in range(len(x)):
            try:
                img, label = x[i]
                self.data.append(img)
                self.targets.append(label)
            except Exception:
                path, _ = x.samples[i]
                print(f"  [WARN] 跳过损坏图片: {path}")
                continue

        # 按类过滤
        kept_data, kept_labels = [], []
        for i in range(len(self.data)):
            if self.targets[i] in classes:
                kept_data.append(self.data[i])
                kept_labels.append(self.targets[i])

        # 少样本 K 采样 (只对训练集)
        if self.train and self.k_shot is not None:
            sampled_data, sampled_labels = [], []
            for c in classes:
                idx = [i for i, l in enumerate(kept_labels) if l == c]
                if len(idx) > 0:
                    # 随机抽 k_shot 个
                    rng = np.random.RandomState(c)
                    chosen = rng.choice(idx, size=min(self.k_shot, len(idx)), replace=False)
                    for j in chosen:
                        sampled_data.append(kept_data[j])
                        sampled_labels.append(kept_labels[j])
            kept_data, kept_labels = sampled_data, sampled_labels

        if self.train:
            self.trn_data = kept_data
            self.trn_labels = kept_labels
        else:
            self.tst_data = kept_data
            self.tst_labels = kept_labels

    def __getitem__(self, index):
        if self.train:
            img, target = self.trn_data[index], self.trn_labels[index]
        else:
            img, target = self.tst_data[index], self.tst_labels[index]
        if self.transform is not None:
            img = self.transform(img)
        return index, img, target

    def __len__(self):
        return len(self.trn_data) if self.train else len(self.tst_data)

    def get_image_class(self, label):
        """返回单一类别下的所有 PIL 图片 (供 herding 用)"""
        idx = [i for i, l in enumerate(self.trn_labels) if l == label]
        return [self.trn_data[i] for i in idx]

    def append(self, images, labels):
        """合并 exemplar 到训练集 (旧类回放)"""
        self.trn_data.extend(images)
        self.trn_labels.extend(list(labels))