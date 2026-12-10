"""Build manifest.csv and case-level five-fold splits for one dataset."""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from f3histo.data import make_case_folds, scan_folder  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True,
                    help="folder with one sub-directory per class")
    ap.add_argument("--dataset", required=True,
                    choices=["breakhis_md", "breakhis_mi", "nct_crc",
                             "gas_hissdb", "rose"])
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    records, class_names = scan_folder(args.data_root, args.dataset)
    if not records:
        raise SystemExit(f"no images found under {args.data_root}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = out_dir / f"{args.dataset}_manifest.csv"
    with open(manifest, "w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=["path", "label", "case"])
        writer.writeheader()
        writer.writerows(records)

    splits = make_case_folds(records, num_folds=args.folds, seed=args.seed)
    split_file = out_dir / f"{args.dataset}_splits.json"
    with open(split_file, "w") as fp:
        json.dump(splits, fp, indent=2)

    counts = {}
    for rec in records:
        counts[rec["label"]] = counts.get(rec["label"], 0) + 1
    print(f"dataset      : {args.dataset}")
    print(f"images       : {len(records)}")
    print(f"classes      : {len(class_names)} -> {class_names}")
    print(f"per-class    : " + ", ".join(f"{class_names[k]}:{v}"
                                          for k, v in sorted(counts.items())))
    print(f"manifest     : {manifest}")
    print(f"splits       : {split_file}")
    print("fold sizes   : " + ", ".join(
        f"f{i}({len(v['train'])}/{len(v['val'])}/{len(v['test'])})"
        for i, v in enumerate(splits.values())))


if __name__ == "__main__":
    main()
