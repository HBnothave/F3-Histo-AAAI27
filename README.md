# F3-Histo — Paper and Supplementary Material

Paper and supplementary material for the AAAI-27 paper:

> **Feature Flow-aware Temporal Evolution Dynamics Supervision for Enhanced Pathological Image Classification**

Peng Zhang<sup>1</sup>, Heyang Zhao<sup>1</sup>, Jinwen Bai<sup>1</sup>, Wenjian Wang<sup>1,2,*</sup>

<sup>1</sup> School of Computer and Information Technology, Shanxi University, Taiyuan, 030006, China

<sup>2</sup> Key Laboratory of Computational Intelligence and Chinese Information Processing (Shanxi University), Ministry of Education, Taiyuan, 030006, China

<sup>*</sup> Corresponding author: wjwang@sxu.edu.cn

---

## What is in this repository

This repository hosts two files:

- [`CameraReady2027.pdf`](CameraReady2027.pdf) — the camera-ready paper (9 pages).
- [`supplementary.pdf`](supplementary.pdf) — the compiled supplementary material (6 pages).

No source code, model weights, or datasets are distributed here.

## Where the supplementary material is

The paper refers to the supplementary material as *suppl*; all of its content is collected in
[`supplementary.pdf`](supplementary.pdf) (6 pages):

| Appendix | Content |
|---|---|
| A | Related work — A.1 CNN/Transformer-based histopathological image classification; A.2 diffusion and foundation models |
| B | Dataset description (BreakHis, NCT-CRC-HE-100K, GasHisSDB-160, ROSE) |
| C | Experimental implementation details and hyper-parameters |
| D.1–D.2 | Robustness performance of F3-Histo; multi-dimensional performance visualization |
| D.3–D.4 | t-SNE feature visualization; analysis of misclassification cases |
| E | Limitations and future work |

The document also contains the acknowledgments (funding information) and references.

## Revision notes (camera-ready)

- Every number in the paper and in *suppl* is recomputed from the fold-wise records; the
  standard deviation is the sample standard deviation over the five folds (n − 1).
- GasHisSDB-160: the full model reports 99.47 / 99.42 / 99.39 / 99.41 (Acc / Pre / Rec / F1);
  the DGFA + ACB ablation reaches 99.30, i.e. adding TMM brings a further 0.17-point gain on this near-saturated binary task.
- MD ablation gains over Baseline + TMM + ACB are 1.79–2.95 percentage points across magnifications.
- Protocol: five-fold cross-validation with case-level splits (no patient or slide crosses folds);
  F1 is macro-averaged for multi-class tasks and computed on the abnormal class for binary tasks.
  Compared methods are quoted from the cited papers unless stated as re-implemented on our folds.
- Every appendix reference in the paper is written as *suppl*.
- ACB: both $\alpha_k$ terms of the sampling-rate equation are gated by $k < T_{\text{switch}}$, and
  $\alpha$ now decays fractionally at adjustment rounds instead of being zeroed between them.
- DGFA: the L1 penalty is imposed on the pre-softmax scores $z$, not on the softmax weights $w$
  (for which $\|w\|_1 = 1$); noisy timesteps are down-weighted rather than zeroed.
- CAM analysis is indexed by the denoising progress $s = T - t$, matching the column labels of Fig. 2.
- Inference cost is stated as an overhead: no extra forward pass, but higher latency and memory for
  multi-timestep extraction, consistent with the limitations in *suppl*.
- ROSE is described as fast-stained ROSE cytopathology, following the dataset description in the
  cited MSHT paper.

## Citing this work

```bibtex
@inproceedings{zhang2027f3histo,
  title     = {Feature Flow-aware Temporal Evolution Dynamics Supervision for Enhanced Pathological Image Classification},
  author    = {Zhang, Peng and Zhao, Heyang and Bai, Jinwen and Wang, Wenjian},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Contact

Wenjian Wang — wjwang@sxu.edu.cn