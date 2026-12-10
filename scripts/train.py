"""Train F3-Histo on five folds and report mean +- std per metric."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from f3histo.data import build_loaders, load_manifest, load_splits  # noqa: E402
from f3histo.engine import train_fold  # noqa: E402
from f3histo.utils import load_config, save_json, set_seed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-dir", default="data",
                    help="directory produced by scripts/prepare_data.py")
    ap.add_argument("--fold", type=int, default=None,
                    help="run a single fold; default runs all five")
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config(args.config)
    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, f"{cfg['dataset']}_train.log")
    log_fp = open(log_path, "a")

    def log(msg):
        print(msg, flush=True)
        log_fp.write(msg + "\n")
        log_fp.flush()

    records = load_manifest(os.path.join(args.data_dir, f"{cfg['dataset']}_manifest.csv"))
    splits_all = json.load(open(os.path.join(args.data_dir,
                                             f"{cfg['dataset']}_splits.json")))

    folds = [args.fold] if args.fold is not None else list(range(len(splits_all)))
    results = []
    for fold in folds:
        set_seed(args.seed + fold)
        splits = splits_all[f"fold{fold}"]
        train_ds, val_ds, test_ds = build_loaders(
            records, splits, fold, batch_size=cfg.get("batch_size", 16),
            num_workers=cfg.get("num_workers", 4),
            image_size=cfg.get("image_size", 224))
        log(f"fold {fold}: train {len(train_ds)} val {len(val_ds)} test {len(test_ds)}")
        model, test = train_fold(cfg, train_ds, val_ds, test_ds, fold,
                                 device=args.device, log=log)
        ckpt = os.path.join(args.out_dir, f"{cfg['dataset']}_fold{fold}.pt")
        torch.save({"config": cfg, "fold": fold, "state_dict": model.state_dict()}, ckpt)
        results.append(test)
        log(f"fold {fold} test: " + " ".join(
            f"{k} {v:.2f}" for k, v in test.items() if k != "fold"))

    summary = {}
    for key in ["acc", "pre", "rec", "f1"]:
        values = [r[key] for r in results]
        summary[key] = {"mean": float(np.mean(values)),
                        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                        "folds": values}
    save_json({"per_fold": results, "summary": summary},
              os.path.join(args.out_dir, f"{cfg['dataset']}_results.json"))

    log("== mean+-std over folds ==")
    for key, val in summary.items():
        m = val["mean"]
        s = val["std"]
        log(f"{key}: {m:.2f} +- {s:.2f}")
    log_fp.close()


if __name__ == "__main__":
    main()
