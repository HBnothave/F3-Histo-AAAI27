<div align="center">
<a id="readme-top"></a>
<h1>F3-Histo: Feature Flow-Aware Temporal Evolution<br>Dynamics Supervision for Pathological<br>Image Classification</h1>
<h3><strong>AAAI 2027</strong></h3>
<a href="docs/supplementary.pdf"><img src="https://img.shields.io/badge/Supplementary-PDF-red?logo=adobeacrobatreader&logoColor=white" alt="Supplementary PDF"></a>
<a href="https://github.com/HBnothave/F3-Histo-AAAI27"><img src="https://img.shields.io/badge/Code-PyTorch-green?logo=pytorch&logoColor=white" alt="Code"></a>
</div>

[中文](README-ZH.md) | **English**

<p align="center"><strong>F3-Histo</strong> supervises the reverse diffusion process at several
timesteps, so that <strong>early noising states and late noising states carry
complementary tissue evidence</strong>. It refines every timestep feature with a
timestep-modulated state space block (<strong>TMM</strong>), aggregates the resulting
feature flow over a timestep graph (<strong>DGFA</strong>), and rebalances training with
an adaptive class balance schedule (<strong>ACB</strong>), reaching <strong>99.47%</strong>
accuracy on GasHisSDB-160 and <strong>95.86%</strong> on ROSE.</p>

This release provides the reference implementation of F3-Histo together with the
compiled supplementary material. It covers the diffusion backbone, the TMM and DGFA
modules, the ACB sampler, the case-level five-fold protocol, and the training and
evaluation scripts for the four benchmarks reported in the paper: BreakHis,
NCT-CRC-HE-100K, GasHisSDB-160, and ROSE. The main paper is submitted separately and
is not mirrored here; `docs/supplementary.pdf` holds Appendices A–E only.

## Repository layout

```text
.
├── configs/                     # One YAML per benchmark (hyper-parameters of Appendix C)
│   ├── breakhis_md.yaml         # BreakHis, magnitude-dependent task
│   ├── breakhis_mi.yaml         # BreakHis, multi-class task
│   ├── nct_crc.yaml             # NCT-CRC-HE-100K, nine classes
│   ├── gas_hissdb.yaml          # GasHisSDB-160, binary
│   └── rose.yaml                # ROSE, binary
├── docs/                        # Compiled supplementary material, Appendices A–E
│   └── supplementary.pdf
├── scripts/
│   ├── prepare_data.py          # Dataset manifest and case-level five-fold splits
│   ├── train.py                 # Five-fold training, writes per-fold and mean/std results
│   └── evaluate.py              # Single-checkpoint evaluation on val or test
├── src/f3histo/                 # Reusable Python package
│   ├── diffusion.py             # Cosine/linear schedule, U-Net backbone, ancestral sampling
│   ├── tmm.py                   # Depthwise and dilated convolutions, timestep-modulated SSM
│   ├── dgfa.py                  # Timestep graph construction and graph attention readout
│   ├── acb.py                   # Adaptive class balance schedule and weighted sampler
│   ├── model.py                 # F3-Histo: reconstruction branch plus classification head
│   ├── losses.py                # Focal loss and diffusion objective
│   ├── data.py                  # Folder datasets, case parsing, stratified folds
│   ├── engine.py                # One-fold training and evaluation loop
│   └── utils.py                 # Config loading, seeding, accuracy, precision/recall/F1
└── tests/                       # Shape, backward-pass and sampling smoke tests
```

## 1. Install the environment

```bash
conda create -n f3histo python=3.10 -y
conda activate f3histo
# Install the CUDA build of PyTorch first so the package can compile against torch.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install -e . --no-deps
```

Training was performed on a single NVIDIA A800 (80 GB). A 24 GB card is sufficient
when `batch_size` is reduced to 8 and `base_ch` to 48. The package itself only needs
`torch`, `numpy`, `pandas`, `pyyaml`, and `tqdm`.

## 2. Prepare the data

All images are resized to 224 × 224 and normalized to [0, 1]. Place each benchmark
under `data/<dataset>/<class_name>/<image>` and build the manifest and the splits:

```bash
python scripts/prepare_data.py \
  --data-root data/BreakHis \
  --dataset breakhis_mi \
  --out-dir data \
  --folds 5 \
  --seed 0
```

The script writes `data/<dataset>_manifest.csv` and `data/<dataset>_splits.json`, and
prints the class distribution of every fold. Folds are stratified at the case level:
images from the same patient (BreakHis, ROSE) or from the same whole-slide image
(NCT-CRC-HE-100K, GasHisSDB-160) always stay in the same fold, so no case is shared
between the training and test partitions. Override `case_from_name` in
`src/f3histo/data.py` if your file naming differs.

| Benchmark | Classes | Images | Task |
| --- | --- | --- | --- |
| BreakHis | 8 (4 magnifications) | 5,534 | multi-class (MD / MI) |
| NCT-CRC-HE-100K | 9 | 100,000 | multi-class |
| GasHisSDB-160 | 2 | 33,284 | binary |
| ROSE | 2 | 4,240 | binary (private) |

## 3. Train the model

```bash
python scripts/train.py \
  --config configs/breakhis_mi.yaml \
  --data-dir data \
  --out-dir outputs \
  --seed 0
```

Passing `--fold 0` trains a single fold; omitting it runs all five folds. Defaults
follow Appendix C: 200 epochs, batch size 16, AdamW with `lr=1e-4` and
`weight_decay=1e-5`, cosine noise schedule with `T=1000`, `K=10` supervised
timesteps, `chan_dim=512`, a two-layer graph attention network with eight heads,
focal loss (`alpha=0.25`, `gamma=2.0`) combined with the diffusion objective
through `lambda=0.5`, and ACB with `theta_FID=50`, `T_switch=100`, `delta_dec=0.05`,
`eta=0.1`, and `T_adj=10`. Early stopping uses validation F1 with patience 20.

Each run writes `outputs/<dataset>_fold<k>.pt` and `outputs/<dataset>_results.json`.
The JSON holds per-fold metrics plus their mean and sample standard deviation
(`n-1`), which is the format reported in Tables 2–5 of the paper.

## 4. Evaluate the model

```bash
python scripts/evaluate.py \
  --checkpoint outputs/gas_hissdb_fold0.pt \
  --data-dir data \
  --split test \
  --out outputs/gas_hissdb_fold0_test.json
```

Accuracy, precision, recall, and F1 are macro-averaged for the multi-class
benchmarks, and computed on the abnormal class for the binary ones, matching the
tables in the paper. Reported five-fold means:

| Benchmark | Acc | Pre | Rec | F1 |
| --- | --- | --- | --- | --- |
| BreakHis (MI) | 95.47 | 95.67 | 95.69 | 95.64 |
| NCT-CRC-HE-100K | 99.41 | 99.36 | 99.39 | 99.37 |
| GasHisSDB-160 | 99.47 | 99.42 | 99.39 | 99.41 |
| ROSE | 95.86 | 95.82 | 95.79 | 95.80 |

Magnitude-dependent BreakHis task, mean ± std over five folds:

| Magnification | Acc | Pre | Rec | F1 |
| --- | --- | --- | --- | --- |
| 40× | 98.10 ± 0.12 | 98.02 ± 0.12 | 97.90 ± 0.12 | 97.96 ± 0.12 |
| 100× | 97.82 ± 0.10 | 97.27 ± 0.11 | 97.52 ± 0.10 | 97.39 ± 0.10 |
| 200× | 97.63 ± 0.09 | 96.75 ± 0.11 | 96.82 ± 0.10 | 96.78 ± 0.10 |
| 400× | 98.02 ± 0.12 | 98.08 ± 0.13 | 97.82 ± 0.12 | 97.84 ± 0.13 |

Per-fold values, ablation settings, sensitivity studies, and qualitative results are
tabulated in [docs/supplementary.pdf](docs/supplementary.pdf), Tables S2–S3 and
Figures S1–S3.

## 5. Run the tests

```bash
pytest -q tests
```

The three smoke tests check tensor shapes end to end, a backward pass through TMM,
DGFA, and the classification head, and the ancestral sampler. They run in a few
seconds on CPU with a small configuration and require no dataset.

## Citation

If F3-Histo is useful in your research or applications, please consider giving the
project a star and citing it with the following BibTeX entry:

```bibtex
@inproceedings{f3histo2027,
  title     = {Feature Flow-Aware Temporal Evolution Dynamics Supervision for
               Enhanced Pathological Image Classification},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

<p align="right"><a href="#readme-top"><img src="https://img.shields.io/badge/back%20to%20top-red?style=flat" alt="Back to top"></a></p>

## Acknowledgements

Our implementation builds on the denoising diffusion code of
[DDPM](https://github.com/hojonathanho/diffusion), the graph attention operator of
[GAT](https://github.com/PetarV-/GAT), and the microscopy benchmarks released with
[BreakHis](https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/)
and [NCT-CRC-HE-100K](https://zenodo.org/record/1214456). We sincerely thank the
authors for their work.

The code is released under the [MIT License](LICENSE). The datasets keep their
original licenses; ROSE is private and is not redistributed here.

<p align="right"><a href="#readme-top"><img src="https://img.shields.io/badge/back%20to%20top-red?style=flat" alt="Back to top"></a></p>
