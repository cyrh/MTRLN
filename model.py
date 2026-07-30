
import os
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.autograd import Variable

from CNN import FeatureExtractor, MRDecoder
from herding import herding_selection


class MTRLN(nn.Module):
    def __init__(self, feature_size=3136, n_base_classes=4,
                 alpha=0.002, lam=0.5, beta=0.3,
                 m_upper_p=0.3, m_ave_p=0.2,
                 m_upper_n=-0.3, m_ave_n=-0.2,
                 mask_size=16, bottleneck_dim=1024):
        super().__init__()

        # ---- F(·): 主干 ----
        self.feature_extractor = FeatureExtractor()
        self.feature_size = feature_size      # 3136

        # ---- [3] 决策分类器 (正分支 L_pos): fc3 → bn4 → relu4 → fc4 ----
        self.fc3 = nn.Linear(feature_size, bottleneck_dim, bias=False)   # 共享给 MR Decoder (瓶颈层)
        self.bn4 = nn.BatchNorm1d(bottleneck_dim)
        self.relu4 = nn.ReLU(inplace=True)
        self.fc4 = nn.Linear(bottleneck_dim, n_base_classes, bias=False)

        # ---- [2] 辅助分类器 (负分支 L_neg): 单层裸 FC, 无瓶颈/BN/ReLU ----
        self.fc_neg = nn.Linear(feature_size, n_base_classes, bias=False)

        # ---- [1] MR Decoder: 输入 fc3 后 1024 维, 输出 patch (16x16x3) ----
        self.mr_decoder = MRDecoder(in_dim=bottleneck_dim, mask_size=mask_size)

        # ---- 超参 ----
        self.alpha = alpha
        self.lam = lam
        self.beta = beta
        self.m_upper_p = m_upper_p
        self.m_ave_p = m_ave_p
        self.m_upper_n = m_upper_n
        self.m_ave_n = m_ave_n
        self.mask_size = mask_size

        # ---- 状态 ----
        self.n_classes = n_base_classes
        self.n_known = 0
        self.exemplar_sets = []           # 每旧类的 PIL 样本列表
        self.M = 2                        # exemplar 数 (默认 M=2)
        self.old_model = None             # KD 旧模型快照 (蒸馏用)

        self.cls_loss = nn.CrossEntropyLoss()
        self.l2loss = nn.MSELoss()

    # ============================================================
    # 前向: 三路分支
    # ============================================================
    def _extract(self, x):
        """F(·) -> (flatten [B,3136], feat_map [B,64,7,7])"""
        return self.feature_extractor(x)

    def _bottleneck(self, flatten):
        """决策分支瓶颈层 fc3 输出 (共享给 MR Decoder)"""
        return self.fc3(flatten)                                            # (B, bottleneck_dim)

    def _aux_head(self, flatten):
        """辅助分类器(负分支): 单层裸 FC, 无 BN/ReLU"""
        return self.fc_neg(flatten)                                          # (B, n_classes)

    def _decision_head(self, flatten):
        """决策分类器(正分支): fc3 -> bn4 -> relu4 -> fc4"""
        bn_feat = self._bottleneck(flatten)                                  # (B, 1024) 供 MR Decoder 复用
        bn_feat = self.relu4(self.bn4(bn_feat))
        logits = self.fc4(bn_feat)                                            # (B, n_classes)
        return logits, bn_feat

    def forward(self, x):
        """推理前向: 用决策分类器 (增量只用 L_pos)"""
        flatten, _ = self._extract(x)
        logits, _ = self._decision_head(flatten)
        return logits, flatten

    # ============================================================
    # 掩码重建 MR (只重建 patch)
    # ============================================================
    @staticmethod
    def _mask_image(images, mask_size=16):
        """对中心随机块遮挡, 返回 (masked_image, masked_region [B,3,16,16])"""
        b, c, h, w = images.shape
        masked = images.clone()
        cx, cy = h // 2, w // 2
        xs = torch.randint(cx - mask_size // 2, cx + mask_size // 2 + 1, (b,))
        ys = torch.randint(cy - mask_size // 2, cy + mask_size // 2 + 1, (b,))
        xs = torch.clamp(xs, 0, h - mask_size)
        ys = torch.clamp(ys, 0, w - mask_size)
        mask_region = torch.zeros((b, c, mask_size, mask_size), device=images.device)
        for i in range(b):
            masked[i, :, xs[i]:xs[i] + mask_size, ys[i]:ys[i] + mask_size] = 0
            mask_region[i] = images[i, :, xs[i]:xs[i] + mask_size, ys[i]:ys[i] + mask_size]
        return masked, mask_region

    def compute_loss_mask(self, images):
        """L_mask = Σ|y_con - y_mask| (L1)"""
        masked_img, y_mask = self._mask_image(images, self.mask_size)
        # 走完整 forward 路径取 fc3 之后的瓶颈输出
        flatten, _ = self._extract(masked_img)
        bottleneck = self._bottleneck(flatten)
        y_con = self.mr_decoder(bottleneck)
        return torch.norm(y_mask - y_con, p=1)

    # ============================================================
    # margin per-pair 矩阵化 (protos detach)
    # ============================================================
    @staticmethod
    def _class_relations(protos):
        """S_ij = cos(P_i, P_j)
        protos: [n, dim] 已归一化的原型, 返回 [n, n] 相似度矩阵
        """
        protos = F.normalize(protos, dim=-1)
        return torch.mm(protos, protos.t())

    @staticmethod
    def _s_ave(class_relations):
        """S_ave = (1/(C*(C-1))) * Σ_{j,k≠j} S_jk"""
        C = class_relations.shape[0]
        return (torch.sum(class_relations) - C) / (C * C - C)

    @staticmethod
    def _dynamic_margin_per_pair(label_relations, s_ave, m_upper, m_ave):
        """m_p(S_ij) = m_ave + (m_upper - m_ave)/(1 - S_ave) * (S_ij - S_ave)
        per-pair 矩阵化. label_relations: [B, n_classes]  (每个样本对其真类与各非真类的相似度)
        返回 [B, n_classes] 的 margin 矩阵
        """
        return m_ave + (m_upper - m_ave) / (1.0 - s_ave) * (label_relations - s_ave)

    def _apply_margin(self, logits, labels, n_classes, classifier_weight,
                      m_upper, m_ave):
        """把动态 margin 加到非真类 logits 上
        classifier_weight: [n_classes, dim] (当前分类器权重, detach)
        流程:
          1. P_i = normalize(classifier_weight) [detach]
          2. S_ij = cos(P_i, P_j) per-pair
          3. label_relations = one_hot(labels) @ S_ij  -> [B, n]
              每个样本 i 在 j 列的值 = cosine(真类原型, 类 j 原型)
          4. m_p(S_ij) per-pair [B, n]
          5. logits[非真类] += m_p
        """
        protos = F.normalize(classifier_weight.detach(), dim=-1)
        s_ij_mat = self._class_relations(protos)                              # [n, n]
        s_ave = self._s_ave(s_ij_mat)
        one_hot = F.one_hot(labels, n_classes).float()                        # [B, n]
        label_relations = torch.mm(one_hot, s_ij_mat)                          # [B, n]
        # 公式只对非真类加 margin
        margin_per_pair = self._dynamic_margin_per_pair(label_relations, s_ave, m_upper, m_ave)
        logits = logits + (1 - one_hot) * margin_per_pair
        return logits

    # ============================================================
    # 双边际交叉熵 L_cls = L_neg + λ*L_pos
    # ============================================================
    def compute_loss_cls(self, flatten, labels, n_classes):
        """双分支 CE, margin detach + per-pair
        返回 (L_cls, L_neg, L_pos, logits_pos)
        """
        logits_pos, _ = self._decision_head(flatten)                          # 决策分支
        logits_neg = self._aux_head(flatten)                                  # 辅助分支

        # 动态 margin 加到非真类
        logits_pos = self._apply_margin(logits_pos, labels, n_classes,
                                        self.fc4.weight,
                                        self.m_upper_p, self.m_ave_p)
        logits_neg = self._apply_margin(logits_neg, labels, n_classes,
                                        self.fc_neg.weight,
                                        self.m_upper_n, self.m_ave_n)

        L_pos = self.cls_loss(logits_pos, labels)
        L_neg = self.cls_loss(logits_neg, labels)
        # L_cls = L_neg + λ*L_pos (双分支不对称)
        L_cls = L_neg + self.lam * L_pos
        return L_cls, L_neg, L_pos, logits_pos

    # ============================================================
    # 结构知识蒸馏 L_dis
    # ============================================================
    @staticmethod
    def _angle_relation(features):
        """A(x1,x2,x3) = <(f1-f2)/||·||, (f3-f2)/||·||>
        对一个 batch 内所有三元组计算角度关系, 返回 [N_triplet]"""
        n = features.size(0)
        if n < 3:
            return torch.zeros(0, device=features.device)
        relations = []
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    if i != j and j != k and i != k:
                        vp, vq, vz = features[i], features[j], features[k]
                        e_pq = (vp - vq) / (torch.norm(vp - vq, p=2) + 1e-8)
                        e_zq = (vz - vq) / (torch.norm(vz - vq, p=2) + 1e-8)
                        relations.append((e_pq * e_zq).sum(dim=-1))
        return torch.stack(relations)

    def compute_loss_dis(self, feat_new, feat_old):
        """L_dis = ‖A(Θ^(t-1)) - A(Θ^t)‖"""
        A_new = self._angle_relation(feat_new)
        A_old = self._angle_relation(feat_old).detach()
        if A_new.numel() == 0:
            return torch.zeros(1, device=feat_new.device).squeeze()
        n = min(A_new.numel(), A_old.numel())
        return torch.norm(A_new[:n] - A_old[:n], p=2) / n

    # ============================================================
    # 增加新类: 扩双分支分类器输出维度
    # ============================================================
    def increment_classes(self, n):
        """扩 fc4 (决策分支) 和 fc_neg (辅助分支) 输出维度"""
        # 决策分支 fc4
        in_f, out_f = self.fc4.in_features, self.fc4.out_features
        w = self.fc4.weight.data
        new_fc = nn.Linear(in_f, out_f + n, bias=False).to(self.fc4.weight.device)
        new_fc.weight.data[:out_f] = w
        self.fc4 = new_fc

        # 辅助分支 fc_neg
        in_f, out_f = self.fc_neg.in_features, self.fc_neg.out_features
        w = self.fc_neg.weight.data
        new_fc = nn.Linear(in_f, out_f + n, bias=False).to(self.fc_neg.weight.device)
        new_fc.weight.data[:out_f] = w
        self.fc_neg = new_fc

        self.n_classes += n

    # ============================================================
    # 冻结主干 F(·): 仅冻 3 层 conv 主干, 分支 f/w 不冻
    # ============================================================
    def freeze_feature_extractor(self):
        """仅冻 F(·)=3 层 conv 主干; 分类器前的全连接层与分类权重保持可训"""
        for p in self.feature_extractor.parameters():
            p.requires_grad = False
        # fc3/bn4/relu4/fc4/fc_neg/mr_decoder 全部保持可训

    # ============================================================
    # Herding 选样
    # ============================================================
    def construct_exemplar_set(self, images, m, transform, device):
        """对单类图片用 Herding 选 m 个代表样本, 存入 exemplar_sets"""
        feats = []
        for img in images:
            x = Variable(transform(img).unsqueeze(0)).to(device)
            with torch.no_grad():
                feat, _ = self._extract(x)
            feat = feat.squeeze().cpu().numpy()
            feat = feat / (np.linalg.norm(feat) + 1e-8)
            feats.append(feat)
        feats = np.array(feats)
        pos_s = herding_selection(feats, m=m)
        self.exemplar_sets.append([images[i] for i in pos_s])   # 存为 PIL 列表 (避免 np.array 因通道数报错)

    def reduce_exemplar_sets(self, m):
        for y, P_y in enumerate(self.exemplar_sets):
            self.exemplar_sets[y] = P_y[:m]

    def combine_dataset_with_exemplars(self, dataset):
        """D_old + D_i 联合重训练"""
        for y, P_y in enumerate(self.exemplar_sets):
            labels = [y] * len(P_y)
            dataset.append(P_y, labels)
        return dataset

    # ============================================================
    # 旧模型快照 (用 deepcopy, 不依赖文件)
    # ============================================================
    def _snapshot(self, device):
        snap = copy.deepcopy(self)
        snap.eval()
        for p in snap.parameters():
            p.requires_grad = False
        return snap.to(device)

    # ============================================================
    # 训练: 基础会话 L_base = L_cls + α*L_mask
    # ============================================================
    def train_base_session(self, dataset, num_epochs, lr, train_loader, test_loader, device):
        self.to(device)
        optimizer = optim.SGD(self.parameters(), lr=lr, weight_decay=0.00001)
        num_classes = len(set(dataset.trn_labels))
        for epoch in range(num_epochs):
            if epoch == 40 or epoch == 60:                                    # lr 衰减点 (epoch 40 和 60)
                for pg in optimizer.param_groups:
                    pg['lr'] *= 0.1
            self.train()
            for _, images, labels in train_loader:
                images = Variable(images).to(device)
                labels = Variable(labels).to(device)
                optimizer.zero_grad()
                flatten, _ = self._extract(images)
                L_cls, L_neg, L_pos, _ = self.compute_loss_cls(flatten, labels, num_classes)
                L_mask = self.compute_loss_mask(images)
                # L_base = L_cls + α*L_mask
                loss = L_cls + self.alpha * L_mask
                loss.backward()
                optimizer.step()
            acc = self._evaluate(test_loader, device)
            print(f"[Base] Epoch {epoch+1}/{num_epochs} | Loss {loss.item():.4f} | Test Acc {acc:.2f}%")
        self.n_known = num_classes

    # ============================================================
    # 训练: 增量会话 L_inc = L_pos + β*L_dis  
    # ============================================================
    def train_incremental_session(self, s, dataset, num_epochs, lr,
                                  train_loader, test_loader, device, transform_test):
        # 扩 FC 维度
        new_classes = [c for c in set(dataset.trn_labels) if c > self.n_classes - 1]
        self.increment_classes(len(new_classes))
        # 将新类的原始 label 重映射到连续索引 (解决打乱顺序后非连续 label 导致 CE 越界)
        label_map = {old: self.n_known + i for i, old in enumerate(sorted(new_classes))}
        if label_map:
            dataset.trn_labels = [label_map.get(l, l) for l in dataset.trn_labels]
        self.to(device)

        # 冻结主干 F
        self.freeze_feature_extractor()
        # 取旧模型快照 (注意:此次快照在冻结后取, F 已冻但 f/w 尚未增量训练,
        #   之后训练更新 f, 故 feat 仍变 -> L_dis≠0)
        self.old_model = self._snapshot(device)

        # exemplar 回放 D_old + D_i
        dataset = self.combine_dataset_with_exemplars(dataset)
        loader = torch.utils.data.DataLoader(dataset, batch_size=train_loader.batch_size,
                                             shuffle=True, num_workers=0, drop_last=len(dataset) > train_loader.batch_size)
        # 仅优化不冻的参数 (fc3/bn4/fc4/fc_neg/mr_decoder)
        optimizer = optim.SGD([p for p in self.parameters() if p.requires_grad],
                              lr=lr, weight_decay=0.00001)
        num_classes = self.n_classes
        for epoch in range(num_epochs):
            if epoch == 40 or epoch == 60:
                for pg in optimizer.param_groups:
                    pg['lr'] *= 0.1
            self.train()
            for _, images, labels in loader:
                images = Variable(images).to(device)
                labels = Variable(labels).to(device)
                optimizer.zero_grad()
                flatten, _ = self._extract(images)
                # L_inc = L_pos + β*L_dis. 增量只用 L_pos (L_neg 不参与)
                _, _, L_pos, _ = self.compute_loss_cls(flatten, labels, num_classes)
                # KD 用 bottleneck (fc3 后) 而非 flatten; 主干已冻结, 用 flatten 会 L_dis≡0
                bottleneck_new = self._bottleneck(flatten)
                with torch.no_grad():
                    flatten_old, _ = self.old_model._extract(images)
                    bottleneck_old = self.old_model._bottleneck(flatten_old)
                b = min(bottleneck_new.size(0), bottleneck_old.size(0))
                L_dis = torch.zeros(1, device=device).squeeze()
                if b >= 3:
                    L_dis = self.compute_loss_dis(bottleneck_new[:b], bottleneck_old[:b])
                loss = L_pos + self.beta * L_dis
                loss.backward()
                optimizer.step()
            acc = self._evaluate(test_loader, device)
            print(f"[Incr s={s}] Epoch {epoch+1}/{num_epochs} | Loss {loss.item():.4f} | Test Acc {acc:.2f}%")

        # 训练末尾为本阶段新类构建 exemplar (供下阶段用)
        m = self.M
        if s > 0:
            self.reduce_exemplar_sets(m)
        for y in range(self.n_known, self.n_classes):
            images = dataset.get_image_class(y)
            self.construct_exemplar_set(images, m, transform_test, device)
        self.n_known = self.n_classes

    # ============================================================
    # 评估 (AA/PD 在 main.py 计算)
    # ============================================================
    def _evaluate(self, loader, device):
        """用决策分支 L_pos 端推理, 返回准确率百分比"""
        self.eval()
        total, correct = 0, 0
        with torch.no_grad():
            for _, images, labels in loader:
                images = images.to(device)
                logits, _ = self.forward(images)
                preds = logits.max(1).indices
                total += labels.size(0)
                correct += (preds.cpu() == labels).sum().item()
        return 100.0 * correct / total if total > 0 else 0.0