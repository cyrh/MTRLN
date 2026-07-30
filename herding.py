"""
Herding 选择算法
源: iCaRL herding, 每次选取使已选均值最接近类均值的样本。
"""
import numpy as np


def herding_selection(x, m, mean_=None):
    """
    Args:
        x: 特征 (n, dim)
        m: 选样数
        mean_: 指定类均值 (None=用 x 均值)
    Returns:
        pos_s: 被选中样本在 x 中的索引 list
    """
    pos_s = []
    mu = np.mean(x, axis=0, keepdims=False) if mean_ is None else mean_
    comb = np.zeros_like(mu)
    mu = np.array(mu)
    for k in range(m):
        det = mu * (k + 1)
        dist = np.zeros(shape=(np.shape(x)[0]))
        for i in range(np.shape(x)[0]):
            if i in pos_s:
                dist[i] = np.inf
            else:
                dist[i] = np.linalg.norm(det - (x[i] + comb))
        pos = int(np.argmin(dist))
        pos_s.append(pos)
        comb += x[pos]
    return pos_s