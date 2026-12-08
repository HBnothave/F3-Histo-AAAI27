# F3-Histo — Supplementary Material

Supplementary material for the AAAI-27 paper:

> **Feature Flow-aware Temporal Evolution Dynamics Supervision for Enhanced Pathological Image Classification**

Peng Zhang, Heyang Zhao, Jinwen Bai, Wenjian Wang<sup>*</sup>

School of Computer and Information Technology, Shanxi University, Taiyuan, Shanxi, China

<sup>*</sup>Corresponding author: wjwang@sxu.edu.cn

---

## Where the appendices are

The main paper refers to **Appendices A–E**. They are collected in
[`supplementary.pdf`](supplementary.pdf), which is the compiled version of
[`supplementary.tex`](supplementary.tex).

| Appendix in the paper | Section in `supplementary.pdf` | Content |
|---|---|---|
| Appendix A | A | Related work: CNN/Transformer-based, diffusion-based, and foundation models |
| Appendix B | B | Dataset description (BreakHis, NCT-CRC-HE-100K, GasHisSDB-160, ROSE) |
| Appendix C | C | Implementation details and hyper-parameters |
| Appendix D | D | Additional results: D.1 five-fold cross-validation, D.2 ablation curves, D.3 t-SNE visualizations, D.4 misclassification cases |
| Appendix E | E | Limitations and future work |

## Files

| File | Description |
|---|---|
| `supplementary.pdf` | Compiled appendices A–E (6 pages) |
| `supplementary.tex` | LaTeX source of the appendices |
| `refs.bib` | Bibliography |
| `aaai2027.sty`, `aaai2027.bst` | Official AAAI-27 author-kit style files (unmodified) |
| `fig_ablation_radar.pdf` | Figure S1: radar and line charts (Appendix D.2) |
| `fig_tsne.pdf` | Figure S2: t-SNE embeddings and class proportions (Appendix D.3) |
| `fig_misclassification.pdf` | Figure S3: misclassification cases (Appendix D.4) |

## Rebuilding the PDF

```
pdflatex supplementary.tex
bibtex   supplementary
pdflatex supplementary.tex
pdflatex supplementary.tex
```

`aaai2027.sty` is the official AAAI-27 style file and should not be modified.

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

wjwang@sxu.edu.cn