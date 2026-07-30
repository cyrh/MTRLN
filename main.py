
import os
import random
import numpy as np
import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from data_loader import MSTAR
from model import MTRLN



DATASETS = {
    "mstar": {
        "n_base_classes": 4,
        "n_incr_classes": 6,
        "base_epochs": 100,
        "incr_epochs": 100,
        "batch_size": 4,
    },
    "sarair": {
        "n_base_classes": 4,
        "n_incr_classes": 3,
        "base_epochs": 100,
        "incr_epochs": 100,
        "batch_size": 4,
    },
    "sample": {
        "n_base_classes": 4,
        "n_incr_classes": 6,
        "base_epochs": 100,
        "incr_epochs": 100,
        "batch_size": 4,
    },
}

def main():
    parser_args = parse_args()

    # 随机种子初始化 (使用 --seed 替代硬编码)
    seed = parser_args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Dataset: {parser_args.dataset} | Seed: {seed}")

    ds_cfg = DATASETS[parser_args.dataset]
    cfg = {
        "n_base_classes": ds_cfg["n_base_classes"],
        "n_incr_classes": ds_cfg["n_incr_classes"],
        "K_shot": 5,
        "M_exemplar": 2,
        "base_epochs": ds_cfg["base_epochs"],
        "incr_epochs": ds_cfg["incr_epochs"],
        "base_lr": 0.01,
        "incr_lr": 0.001,
        "alpha": parser_args.alpha,
        "lam": parser_args.lam,
        "beta": parser_args.beta,
        "batch_size": parser_args.batch_size if parser_args.batch_size is not None else ds_cfg["batch_size"],
        "feature_size": 3136,
    }

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.CenterCrop(64),
    ])

    model = MTRLN(feature_size=cfg["feature_size"],
                  n_base_classes=cfg["n_base_classes"],
                  alpha=cfg["alpha"], lam=cfg["lam"], beta=cfg["beta"])
    model.M = cfg["M_exemplar"]
    aa_history = []

    # ---- 基础会话 ----
    print("\n========== Base Session (s=0) classes 0..%d ==========" % (cfg["n_base_classes"] - 1))
    train_set = MSTAR(parser_args.train_root, classes=range(0, cfg["n_base_classes"]),
                      train=True, transform=transform)
    test_set = MSTAR(parser_args.test_root, classes=range(0, cfg["n_base_classes"]),
                     train=False, transform=transform)
    train_loader = DataLoader(train_set, batch_size=cfg["batch_size"], shuffle=True, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=cfg["batch_size"], shuffle=False, num_workers=0)
    model.train_base_session(train_set, cfg["base_epochs"], cfg["base_lr"],
                             train_loader, test_loader, device)
    aa = model._evaluate(test_loader, device)
    aa_history.append(aa)
    print(f"[Base] AA(0) = {aa:.2f}%")

    # 构建 exemplar
    for y in range(cfg["n_base_classes"]):
        imgs = train_set.get_image_class(y)
        model.construct_exemplar_set(imgs, model.M, transform, device)
    model.n_known = cfg["n_base_classes"]

    # ---- 增量会话: 确定类顺序 ----
    incr_class_list = list(range(cfg["n_base_classes"],
                                 cfg["n_base_classes"] + cfg["n_incr_classes"]))
    from_order_seed = parser_args.order_seed
    if from_order_seed is not None:
        random.Random(from_order_seed).shuffle(incr_class_list)
        print(f"\n[增量顺序] 基于 seed={from_order_seed} 打乱: {incr_class_list}")

    seen_classes = list(range(cfg["n_base_classes"]))
    for s, new_cls in enumerate(incr_class_list, 1):
        print(f"\n========== Incremental Session s={s} class {new_cls} ==========")
        train_set = MSTAR(parser_args.train_root, classes=[new_cls],
                          train=True, transform=transform, k_shot=cfg["K_shot"])
        seen_classes = sorted(seen_classes + [new_cls])
        test_set = MSTAR(parser_args.test_root, classes=seen_classes,
                         train=False, transform=transform)
        train_loader = DataLoader(train_set, batch_size=cfg["batch_size"], shuffle=True, num_workers=0)
        test_loader = DataLoader(test_set, batch_size=cfg["batch_size"], shuffle=False, num_workers=0)
        model.train_incremental_session(s, train_set, cfg["incr_epochs"], cfg["incr_lr"],
                                        train_loader, test_loader, device, transform)
        aa = model._evaluate(test_loader, device)
        aa_history.append(aa)
        print(f"[Incr s={s}] AA({s}) = {aa:.2f}%")

    # ---- 输出 AA(0..T) + PD ----
    print("\n========== Final Results ==========")
    for i, aa in enumerate(aa_history):
        print(f"  Stage {i}: AA = {aa:.2f}%")
    PD = aa_history[0] - aa_history[-1]
    print(f"  PD = {PD:.2f}% (lower is better)")


def parse_args():
    import argparse
    p = argparse.ArgumentParser(description='MTRLN + Structural KD')
    p.add_argument('--dataset', default='mstar', choices=['mstar', 'sarair', 'sample'],
                   help='Dataset: mstar, sarair, or sample')
    p.add_argument('--train_root', default='',
                   help='Train data root')
    p.add_argument('--test_root', default='',
                   help='Test data root')
    p.add_argument('--gpu', default='0', type=str)
    p.add_argument('--seed', default=42, type=int,
                   help='训练随机种子 (默认 42)')
    p.add_argument('--order_seed', default=None, type=int,
                   help='若指定, 用该种子打乱增量类别顺序 (默认 None=不更改顺序)')
    p.add_argument('--alpha', default=0.002, type=float,
                   help='L_mask 权重 (基础会话, 默认 0.002)')
    p.add_argument('--lam', default=0.5, type=float,
                   help='L_pos 权重 (双分支 CE 正分支, 默认 0.5)')
    p.add_argument('--beta', default=0.3, type=float,
                   help='L_dis 权重 (增量蒸馏, 默认 0.3)')
    p.add_argument("--batch_size", default=None, type=int, help="Batch size (默认从 DATASETS 配置读取)")
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    # 若未指定路径, 请根据数据集实际位置修改
    if not args.train_root:
        args.train_root = f'/path/to/your/data/{args.dataset}/train'      # TODO: 修改为实际路径
    if not args.test_root:
        args.test_root = f'/path/to/your/data/{args.dataset}/test'       # TODO: 修改为实际路径
    main()