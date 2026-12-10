# F3-Histo: Feature Flow-Aware Temporal Evolution Dynamics Supervision for Pathological Image Classification

Reference implementation for the AAAI-27 paper *Feature Flow-Aware Temporal Evolution
Dynamics Supervision for Enhanced Pathological Image Classification*.

F3-Histo supervises the reverse diffusion process at several timesteps, refines each
timestep feature with a timestep-modulated state space block (**TMM**), aggregates the
resulting feature flow with a graph attention aggregator (**DGFA**), and rebalances
training with an adaptive class balance schedule (**ACB**).

> This repository contains **code and supplementary material only**. The main paper is
> submitted separately and is not mirrored here.

## Release status

- [x] Model code (diffusion backbone, TMM, DGFA, ACB)
- [x] Training and evaluation scripts
- [x] Case-level five-fold split protocol
- [x] Supplementary material (`docs/`)
- [ ] Pretrained checkpoints (release pending)

## Repository layout

```
.
├── configs/              # one YAML per benchmark
├── docs/                 # supplementary material (PDF + LaTeX sources)
│   └── pic/              # supplementary figures
├── scripts/
│   ├── prepare_data.py   # manifest + case-level five-fold splits
│   ├── train.py          # five-fold training, writes results json
│   └── evaluate.py       # single-checkpoint evaluation
├── src/f3histo/
│   ├── diffusion.py      # Gaussian diffusion + U-Net backbone
│   ├── tmm.py            # depthwise/dilated convolution + TM-SSM scan
│   ├── dgfa.py           # timestep graph and GAT aggregation
│   ├── acb.py            # sampling-rate schedule and weighted sampler
│   ├── model.py          # F3-Histo (reconstruction + classification branch)
│   ├── losses.py         # focal loss + diffusion MSE
│   ├── data.py           # datasets and case-level folds
│   ├── engine.py         # one-fold training / evaluation loop
│   └── utils.py          # config, seeding, metrics
└── tests/                # shape, backward and sampling smoke tests
```

## 1. Environment

```bash
conda create -n f3histo python=3.10 -y
conda activate f3histo
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Training was performed on a single NVIDIA A800 (80 GB). A 24 GB card is sufficient
when `batch_size` is reduced to 8 and `base_ch` to 48.

## 2. Data preparation

All images are resized to 224 × 224 and normalized to [0, 1]. Place each benchmark
under `root/<class_name>/<image>` and run:

```bash
python scripts/prepare_data.py --data-root /path/to/BreakHis --dataset breakhis_mi
```

The script writes `<dataset>_manifest.csv` and `<dataset>_splits.json`. Folds are
stratified at the case level: images from the same patient (BreakHis, ROSE) or the
same whole-slide image (NCT-CRC-HE-100K, GasHisSDB-160) always stay in the same fold,
so no case is shared between training and test partitions. Override `case_from_name`
in `src/f3histo/data.py` if your file naming differs.

| Benchmark | Classes | Images | Task |
| --- | --- | --- | --- |
| BreakHis | 8 (4 magnifications) | 5,534 | multi-class (MD / MI) |
| NCT-CRC-HE-100K | 9 | 100,000 | multi-class |
| GasHisSDB-160 | 2 | 33,284 | binary |
| ROSE | 2 | 4,240 | binary (private) |

## 3. Training

```bash
python scripts/train.py --config configs/breakhis_mi.yaml --data-dir data
python scripts/train.py --config configs/nct_crc.yaml --data-dir data --fold 0
```

Defaults follow the supplementary material: 200 epochs, batch size 16, AdamW with
`lr=1e-4` and `weight_decay=1e-5`, cosine noise schedule with `T=1000`, `K=10`
supervised timesteps, `chan_dim=512`, a two-layer GAT with eight heads, focal loss
(`alpha=0.25`, `gamma=2.0`) combined with the diffusion MSE through `lambda=0.5`,
and ACB with `theta_FID=50`, `T_switch=100`, `delta_dec=0.05`, `eta=0.1`,
`T_adj=10`. Early stopping uses validation F1 with patience 20.

Each run writes `outputs/<dataset>_fold<k>.pt` and
`outputs/<dataset>_results.json` (per-fold metrics plus mean and sample standard
deviation, `n-1`).

## 4. Evaluation

```bash
python scripts/evaluate.py --checkpoint outputs/gas_hissdb_fold0.pt --split test
```

Accuracy, precision, recall and F1 are computed with macro-averaging for multi-class
benchmarks and with the abnormal class as the positive class for binary ones, matching
the tables in the paper.

## 5. Reported results (five-fold mean)

Binary / multi-class benchmark (MI setting):

| Dataset | Acc | Pre | Rec | F1 |
| --- | --- | --- | --- | --- |
| BreakHis (MI) | 95.47 | 95.67 | 95.69 | 95.64 |
| NCT-CRC-HE-100K | 99.41 | 99.36 | 99.39 | 99.37 |
| GasHisSDB-160 | 99.47 | 99.42 | 99.39 | 99.41 |
| ROSE | 95.86 | 95.82 | 95.79 | 95.80 |

BreakHis magnitude-dependent task (four magnifications):

| Magnification | Acc | Pre | Rec | F1 |
| --- | --- | --- | --- | --- |
| 40× | 98.10 ± 0.12 | 98.02 ± 0.12 | 97.90 ± 0.12 | 97.96 ± 0.12 |
| 100× | 97.82 ± 0.10 | 97.27 ± 0.11 | 97.52 ± 0.10 | 97.39 ± 0.10 |
| 200× | 97.63 ± 0.09 | 96.75 ± 0.11 | 96.82 ± 0.10 | 96.78 ± 0.10 |
| 400× | 98.02 ± 0.12 | 98.08 ± 0.13 | 97.82 ± 0.12 | 97.84 ± 0.13 |

Per-fold values are tabulated in Tables S2–S3 of `docs/supplementary.pdf`.

## 6. Implementation notes

- **Feature flow.** `full_reverse: false` (default) reads the K supervised states
  through a single forward noising step, `x_t = sqrt(alpha_bar_t) x_0 + sqrt(1 -
  alpha_bar_t) eps`, which is the same conditioning path used during training and
  keeps one epoch tractable. Setting `full_reverse: true` runs one DDPM update per
  timestep instead, which is closer to the reverse chain described in the paper at
  roughly K× the cost.
- **ACB.** Rounds `k` correspond to epochs. Positive rates oversample minority
  classes; when `FID <= theta_FID` the weight is halved and diffusion-generated
  samples can fill the remainder (`F3Histo.generate`). Negative rates undersample the
  majority classes.
- **DGFA.** Nodes are the K timestep features plus a learned timestep encoding;
  edges combine temporal adjacency with a learnable cosine threshold, and the
  readout applies an increasing prior over timesteps so early, noise-dominated
  states receive lower weight.
- The released code reproduces the described architecture and protocol; the exact
  hardware-level numerics of the paper (mixed precision, seed averaging) are not
  bit-reproducible.

## 7. Supplementary material

`docs/` holds the supplementary PDF and its LaTeX sources (`supplementary.tex`,
`refs.bib`, `aaai2027.sty`, `aaai2027.bst`, `pic/`):

```bash
cd docs && pdflatex supplementary && bibtex supplementary && pdflatex supplementary && pdflatex supplementary
```

## Citation

```bibtex
@inproceedings{f3histo2027,
  title     = {Feature Flow-Aware Temporal Evolution Dynamics Supervision for Enhanced Pathological Image Classification},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

MIT for the code in this repository. The datasets keep their original licenses;
ROSE is private and is not redistributed.
