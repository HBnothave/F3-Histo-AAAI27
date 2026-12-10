"""Evaluate a trained F3-Histo checkpoint on one fold."""

import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from f3histo.data import eval_transform, load_manifest, load_splits, subset_by_case  # noqa: E402
from f3histo.data import HistoDataset  # noqa: E402
from f3histo.engine import build_model, evaluate  # noqa: E402
from f3histo.utils import save_json  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = ckpt["config"]
    fold = ckpt["fold"] if args.fold is None else args.fold
    dataset = cfg["dataset"]

    model = build_model(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.to(args.device).eval()

    records = load_manifest(os.path.join(args.data_dir, f"{dataset}_manifest.csv"))
    splits = load_splits(os.path.join(args.data_dir, f"{dataset}_splits.json"), fold)
    cases = splits[args.split]
    ds = HistoDataset(subset_by_case(records, cases),
                      eval_transform(cfg.get("image_size", 224)))
    loader = DataLoader(ds, batch_size=cfg.get("batch_size", 16), shuffle=False,
                        num_workers=cfg.get("num_workers", 4))

    metrics = evaluate(model, loader, args.device, dataset)
    print(f"{dataset} fold {fold} {args.split}: " + " ".join(
        f"{k} {v:.2f}" for k, v in metrics.items()))
    if args.out:
        save_json(metrics, args.out)


if __name__ == "__main__":
    main()
