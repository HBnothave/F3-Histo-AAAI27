"""Dataset loading and case-level five-fold splits."""

import csv
import json
import os
import random
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

#: number of classes per benchmark
NUM_CLASSES = {
    "breakhis_md": 8,
    "breakhis_mi": 2,
    "nct_crc": 9,
    "gas_hissdb": 2,
    "rose": 2,
}

#: positive class used for binary precision/recall/F1
POSITIVE_CLASS = {"breakhis_mi": 1, "gas_hissdb": 1, "rose": 1}


def _tv_transforms():
    try:
        from torchvision import transforms as T
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "torchvision is required for data loading: pip install torchvision") from exc
    return T


def train_transform(image_size: int = 224):
    transforms = _tv_transforms()
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomRotation(15),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2,
                               saturation=0.2, hue=0.05),
        transforms.ToTensor(),
    ])


def eval_transform(image_size: int = 224):
    transforms = _tv_transforms()
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])


class HistoDataset(Dataset):
    """Dataset over a list of ``{"path", "label", "case"}`` records."""

    def __init__(self, records, transform=None):
        self.records = list(records)
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        rec = self.records[index]
        image = Image.open(rec["path"]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(rec["label"])

    @property
    def labels(self):
        return [int(r["label"]) for r in self.records]


def load_manifest(path: str):
    """Read ``manifest.csv`` with columns path,label,case."""
    records = []
    with open(path, newline="") as fp:
        for row in csv.DictReader(fp):
            records.append({"path": row["path"], "label": int(row["label"]),
                            "case": row.get("case") or os.path.basename(row["path"])})
    return records


def load_splits(path: str, fold: int):
    with open(path) as fp:
        splits = json.load(fp)
    return splits[f"fold{fold}"]


def subset_by_case(records, cases):
    cases = set(cases)
    return [r for r in records if r["case"] in cases]


def make_case_folds(records, num_folds: int = 5, seed: int = 0):
    """Stratified case-level folds: a case never spans two folds."""
    rng = random.Random(seed)
    cases_by_label = defaultdict(set)
    for rec in records:
        cases_by_label[int(rec["label"])].add(rec["case"])

    fold_of_case = {}
    for label, cases in cases_by_label.items():
        cases = sorted(cases)
        rng.shuffle(cases)
        for i, case in enumerate(cases):
            fold_of_case[case] = i % num_folds

    splits = {}
    all_cases = sorted(fold_of_case)
    for f in range(num_folds):
        test = [c for c in all_cases if fold_of_case[c] == f]
        val = [c for c in all_cases if fold_of_case[c] == (f + 1) % num_folds]
        train = [c for c in all_cases if fold_of_case[c] not in (f, (f + 1) % num_folds)]
        splits[f"fold{f}"] = {"train": train, "val": val, "test": test}
    return splits


def scan_folder(root: str, dataset: str):
    """Build a manifest from ``root/<class_name>/<image>``.

    Case identifiers are inferred from file names: everything before the
    first underscore-free suffix is kept, so ``SOB_B_A-14-22549AB-40-001.png``
    and ``...-002.png`` share a case. Adjust ``case_from_name`` for your own
    naming convention.
    """
    classes = sorted([d for d in Path(root).iterdir() if d.is_dir()])
    records = []
    for label, cls_dir in enumerate(classes):
        for img in sorted(cls_dir.iterdir()):
            if img.suffix.lower() not in IMG_EXT:
                continue
            records.append({"path": str(img.resolve()), "label": label,
                            "case": case_from_name(img.name)})
    return records, [d.name for d in classes]


def case_from_name(name: str) -> str:
    """Strip the trailing tile/frame index to recover the case id."""
    stem = Path(name).stem
    parts = stem.split("-")
    if len(parts) > 2 and parts[-1].isdigit():
        return "-".join(parts[:-1])
    return stem


def build_loaders(records, splits, fold, batch_size=16, num_workers=4,
                  image_size=224):
    train_recs = subset_by_case(records, splits["train"])
    val_recs = subset_by_case(records, splits["val"])
    test_recs = subset_by_case(records, splits["test"])
    train_ds = HistoDataset(train_recs, train_transform(image_size))
    val_ds = HistoDataset(val_recs, eval_transform(image_size))
    test_ds = HistoDataset(test_recs, eval_transform(image_size))
    return train_ds, val_ds, test_ds


def worker_init(worker_id):
    torch.manual_seed(torch.initial_seed() + worker_id)
