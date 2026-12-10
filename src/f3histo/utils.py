"""Shared utilities: config loading, seeding, metrics and logging."""

import json
import os
import random

import numpy as np
import torch
import yaml


def load_config(path: str) -> dict:
    with open(path) as fp:
        cfg = yaml.safe_load(fp)
    return cfg


def set_seed(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def accuracy(pred: np.ndarray, target: np.ndarray) -> float:
    return float((pred == target).mean() * 100.0)


def precision_recall_f1(pred: np.ndarray, target: np.ndarray,
                        num_classes: int, positive: int = None):
    """Macro-averaged PRF for multi-class, positive-class PRF for binary."""
    if positive is not None and num_classes == 2:
        tp = int(((pred == positive) & (target == positive)).sum())
        fp = int(((pred == positive) & (target != positive)).sum())
        fn = int(((pred != positive) & (target == positive)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        return prec * 100.0, rec * 100.0, f1 * 100.0

    precs, recs, f1s = [], [], []
    for c in range(num_classes):
        tp = int(((pred == c) & (target == c)).sum())
        fp = int(((pred == c) & (target != c)).sum())
        fn = int(((pred != c) & (target == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        precs.append(p)
        recs.append(r)
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return (float(np.mean(precs)) * 100.0,
            float(np.mean(recs)) * 100.0,
            float(np.mean(f1s)) * 100.0)


def summarize(values) -> dict:
    arr = np.asarray(values, dtype=float)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1))
            if arr.size > 1 else 0.0}


def save_json(obj, path: str):
    with open(path, "w") as fp:
        json.dump(obj, fp, indent=2)


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0

    def update(self, value, n=1):
        self.sum += float(value) * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / max(self.count, 1)
