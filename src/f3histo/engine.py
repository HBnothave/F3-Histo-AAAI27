"""Training and evaluation loops for one fold."""

import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .acb import AdaptiveClassBalance
from .data import NUM_CLASSES, POSITIVE_CLASS, worker_init
from .losses import focal_loss
from .model import F3Histo
from .utils import AverageMeter, accuracy, precision_recall_f1


def build_model(cfg: dict) -> F3Histo:
    return F3Histo(num_classes=NUM_CLASSES[cfg["dataset"]],
                   base_ch=cfg.get("base_ch", 64),
                   chan_dim=cfg.get("chan_dim", 512),
                   time_dim=cfg.get("time_dim", 256),
                   timesteps=cfg.get("timesteps", 1000),
                   k_steps=cfg.get("k_steps", 10),
                   feature_size=cfg.get("feature_size", 7),
                   gat_layers=cfg.get("gat_layers", 2),
                   gat_heads=cfg.get("gat_heads", 8),
                   schedule=cfg.get("schedule", "cosine"),
                   full_reverse=cfg.get("full_reverse", False))


@torch.no_grad()
def evaluate(model, loader, device, dataset, batch_size: int = 16):
    """Accept either a DataLoader or a Dataset (wrapped here for convenience)."""
    if not isinstance(loader, DataLoader):
        loader = DataLoader(loader, batch_size=batch_size, shuffle=False,
                            num_workers=0)
    model.eval()
    preds, targets = [], []
    for images, labels in loader:
        images = images.to(device)
        logits, _ = model(images, mode="classify")
        preds.append(logits.argmax(-1).cpu().numpy())
        targets.append(labels.numpy())
    pred = np.concatenate(preds)
    target = np.concatenate(targets)
    acc = accuracy(pred, target)
    pre, rec, f1 = precision_recall_f1(pred, target, NUM_CLASSES[dataset],
                                       POSITIVE_CLASS.get(dataset))
    return {"acc": acc, "pre": pre, "rec": rec, "f1": f1}


def train_fold(cfg, train_ds, val_ds, test_ds, fold: int, device="cuda",
               log=print):
    model = build_model(cfg).to(device)
    acb = AdaptiveClassBalance(theta_fid=cfg.get("theta_fid", 50.0),
                               t_switch=cfg.get("t_switch", 100),
                               delta_dec=cfg.get("delta_dec", 0.05),
                               eta=cfg.get("eta", 0.1),
                               t_adj=cfg.get("t_adj", 10))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-4),
                            weight_decay=cfg.get("weight_decay", 1e-5))
    epochs = cfg.get("epochs", 200)
    batch_size = cfg.get("batch_size", 16)
    lam = cfg.get("lam", 0.5)
    alpha = cfg.get("focal_alpha", 0.25)
    gamma = cfg.get("focal_gamma", 2.0)
    fid = float(cfg.get("fid", 0.0))

    best_f1, best_state, patience = -1.0, None, 0
    for epoch in range(epochs):
        sampler = acb.build_sampler(train_ds.labels, epoch, fid)
        loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler,
                            num_workers=cfg.get("num_workers", 4),
                            worker_init_fn=worker_init, drop_last=True,
                            pin_memory=True)
        model.train()
        meter = AverageMeter()
        t0 = time.time()
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            opt.zero_grad(set_to_none=True)

            t = torch.randint(0, model.timesteps, (images.shape[0],), device=device)
            diff_mse = model(images, t=t, mode="recon")
            logits, _ = model(images, mode="classify")
            loss = focal_loss(logits, labels, alpha, gamma) + lam * diff_mse

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            meter.update(loss.item(), images.shape[0])

        val = evaluate(model, val_ds, device, cfg["dataset"])
        log(f"[fold {fold}] epoch {epoch:03d} loss {meter.avg:.4f} "
            f"val acc {val['acc']:.2f} f1 {val['f1']:.2f} "
            f"({time.time() - t0:.1f}s)")

        if val["f1"] > best_f1:
            best_f1, patience = val["f1"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= cfg.get("early_stop", 20):
                log(f"[fold {fold}] early stop at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    test = evaluate(model, test_ds, device, cfg["dataset"])
    test["fold"] = fold
    return model, test

