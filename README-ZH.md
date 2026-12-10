<div align="center">
<a id="readme-top"></a>
<h1>F3-Histo：面向病理图像分类的特征流感知<br>时间演化动力学监督</h1>
<h3><strong>AAAI 2027</strong></h3>
<a href="docs/supplementary.pdf"><img src="https://img.shields.io/badge/%E8%A1%A5%E5%85%85%E6%9D%90%E6%96%99-PDF-red?logo=adobeacrobatreader&logoColor=white" alt="Supplementary PDF"></a>
<a href="https://github.com/HBnothave/F3-Histo-AAAI27"><img src="https://img.shields.io/badge/%E4%BB%A3%E7%A0%81-PyTorch-green?logo=pytorch&logoColor=white" alt="Code"></a>
</div>

**中文** | [English](README.md)

<p align="center"><strong>F3-Histo</strong> 在反向扩散过程的多个时间步上施加监督，使
<strong>早期加噪态与后期加噪态携带互补的组织学证据</strong>。每个时间步的特征先由
时间步调制的状态空间模块（<strong>TMM</strong>）细化，再由时间步图上的图注意力聚合器
（<strong>DGFA</strong>）整合成特征流，最后用自适应类别平衡调度（<strong>ACB</strong>）
重平衡训练，在 GasHisSDB-160 上达到 <strong>99.47%</strong> 准确率、在 ROSE 上达到
<strong>95.86%</strong>。</p>

本仓库发布 F3-Histo 的参考实现以及编译好的补充材料。内容覆盖扩散主干、TMM 与 DGFA
两个模块、ACB 采样器、病例级五折划分协议，以及论文四个基准（BreakHis、
NCT-CRC-HE-100K、GasHisSDB-160、ROSE）的训练与评估脚本。正文另行投稿，不在此
镜像；`docs/supplementary.pdf` 只包含附录 A–E。

## 目录结构

```text
.
├── configs/                     # 每个基准一个 YAML（超参对应附录 C）
│   ├── breakhis_md.yaml         # BreakHis，倍率任务
│   ├── breakhis_mi.yaml         # BreakHis，多类任务
│   ├── nct_crc.yaml             # NCT-CRC-HE-100K，九类
│   ├── gas_hissdb.yaml          # GasHisSDB-160，二类
│   └── rose.yaml                # ROSE，二类
├── docs/                        # 编译后的补充材料，附录 A–E
│   └── supplementary.pdf
├── scripts/
│   ├── prepare_data.py          # 数据集清单与病例级五折划分
│   ├── train.py                 # 五折训练，输出逐折与均值/标准差结果
│   └── evaluate.py              # 单权重在验证集或测试集上评估
├── src/f3histo/                 # 可复用的 Python 包
│   ├── diffusion.py             # 余弦/线性噪声调度、U-Net 主干、祖先采样
│   ├── tmm.py                   # 深度可分离与膨胀卷积、时间步调制 SSM
│   ├── dgfa.py                  # 时间步图构建与图注意力读出
│   ├── acb.py                   # 自适应类别平衡调度与加权采样器
│   ├── model.py                 # F3-Histo：重建分支加分类头
│   ├── losses.py                # 焦点损失与扩散目标
│   ├── data.py                  # 文件夹数据集、病例解析、分层折划分
│   ├── engine.py                # 单折训练与评估循环
│   └── utils.py                 # 配置读取、随机种子、准确率、精确率/召回率/F1
└── tests/                       # 形状、反向传播与采样的冒烟测试
```

## 1. 配置环境

```bash
conda create -n f3histo python=3.10 -y
conda activate f3histo
# 先装 CUDA 版 PyTorch，后续依赖才能正确链接 torch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install -e . --no-deps
```

论文实验在单张 NVIDIA A800（80 GB）上完成。把 `batch_size` 降到 8、`base_ch` 降到 48
后，24 GB 显卡亦可训练。包本身只依赖 `torch`、`numpy`、`pandas`、`pyyaml` 与
`tqdm`。

## 2. 准备数据

所有图像统一缩放到 224 × 224 并归一化到 [0, 1]。把每个基准按
`data/<dataset>/<class_name>/<image>` 放好，然后生成清单与划分：

```bash
python scripts/prepare_data.py \
  --data-root data/BreakHis \
  --dataset breakhis_mi \
  --out-dir data \
  --folds 5 \
  --seed 0
```

脚本会写出 `data/<dataset>_manifest.csv` 与 `data/<dataset>_splits.json`，并打印每折的
类别分布。划分在病例级别分层：同一患者（BreakHis、ROSE）或同一全切片图像
（NCT-CRC-HE-100K、GasHisSDB-160）的图像始终落在同一折，训练集与测试集之间不会共享
病例。若文件命名不同，请改写 `src/f3histo/data.py` 中的 `case_from_name`。

| 基准 | 类别数 | 图像数 | 任务 |
| --- | --- | --- | --- |
| BreakHis | 8（四个倍率） | 5,534 | 多类（MD / MI） |
| NCT-CRC-HE-100K | 9 | 100,000 | 多类 |
| GasHisSDB-160 | 2 | 33,284 | 二类 |
| ROSE | 2 | 4,240 | 二类（私有） |

## 3. 训练模型

```bash
python scripts/train.py \
  --config configs/breakhis_mi.yaml \
  --data-dir data \
  --out-dir outputs \
  --seed 0
```

传入 `--fold 0` 只训练单折；省略则跑完五折。默认值对应附录 C：200 个 epoch、批大小
16、AdamW（`lr=1e-4`、`weight_decay=1e-5`）、余弦噪声调度 `T=1000`、`K=10` 个监督时间
步、`chan_dim=512`、两层八头图注意力网络、焦点损失（`alpha=0.25`、`gamma=2.0`）与扩散
目标按 `lambda=0.5` 加权，ACB 取 `theta_FID=50`、`T_switch=100`、`delta_dec=0.05`、
`eta=0.1`、`T_adj=10`。早停以验证集 F1 为准，耐心值 20。

每次运行会写出 `outputs/<dataset>_fold<k>.pt` 与 `outputs/<dataset>_results.json`。JSON
内含逐折指标及其均值与样本标准差（`n-1`），与正文表 2–5 的报告口径一致。

## 4. 评估模型

```bash
python scripts/evaluate.py \
  --checkpoint outputs/gas_hissdb_fold0.pt \
  --data-dir data \
  --split test \
  --out outputs/gas_hissdb_fold0_test.json
```

准确率、精确率、召回率与 F1：多类基准取宏平均，二类基准以异常类为正类计算，与正文
表格口径一致。五折均值结果如下：

| 基准 | Acc | Pre | Rec | F1 |
| --- | --- | --- | --- | --- |
| BreakHis (MI) | 95.47 | 95.67 | 95.69 | 95.64 |
| NCT-CRC-HE-100K | 99.41 | 99.36 | 99.39 | 99.37 |
| GasHisSDB-160 | 99.47 | 99.42 | 99.39 | 99.41 |
| ROSE | 95.86 | 95.82 | 95.79 | 95.80 |

BreakHis 倍率任务，五折均值 ± 标准差：

| 倍率 | Acc | Pre | Rec | F1 |
| --- | --- | --- | --- | --- |
| 40× | 98.10 ± 0.12 | 98.02 ± 0.12 | 97.90 ± 0.12 | 97.96 ± 0.12 |
| 100× | 97.82 ± 0.10 | 97.27 ± 0.11 | 97.52 ± 0.10 | 97.39 ± 0.10 |
| 200× | 97.63 ± 0.09 | 96.75 ± 0.11 | 96.82 ± 0.10 | 96.78 ± 0.10 |
| 400× | 98.02 ± 0.12 | 98.08 ± 0.13 | 97.82 ± 0.12 | 97.84 ± 0.13 |

逐折数值、消融设置、敏感性分析与定性结果见
[docs/supplementary.pdf](docs/supplementary.pdf) 的表 S2–S3 与图 S1–S3。

## 5. 运行测试

```bash
pytest -q tests
```

三项冒烟测试分别检查端到端张量形状、经 TMM 与 DGFA 到分类头的反向传播、以及祖先采样
器。用小型配置在 CPU 上几秒即可跑完，不需要任何数据集。

## 引用

若 F3-Histo 对你的研究或应用有帮助，欢迎给本仓库点星，并按下列 BibTeX 条目引用：

```bibtex
@inproceedings{f3histo2027,
  title     = {Feature Flow-Aware Temporal Evolution Dynamics Supervision for
               Enhanced Pathological Image Classification},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

<p align="right"><a href="#readme-top"><img src="https://img.shields.io/badge/%E8%BF%94%E5%9B%9E%E9%A1%B6%E9%83%A8-red?style=flat" alt="Back to top"></a></p>

## 致谢

实现过程参考了 [DDPM](https://github.com/hojonathanho/diffusion) 的去噪扩散代码、
[GAT](https://github.com/PetarV-/GAT) 的图注意力算子，以及
[BreakHis](https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/)
与 [NCT-CRC-HE-100K](https://zenodo.org/record/1214456) 发布的显微图像基准。在此向原作者
表示感谢。

代码以 [MIT 许可证](LICENSE) 发布。各数据集仍遵循其原始许可；ROSE 为私有数据集，本仓库
不再分发。

<p align="right"><a href="#readme-top"><img src="https://img.shields.io/badge/%E8%BF%94%E5%9B%9E%E9%A1%B6%E9%83%A8-red?style=flat" alt="Back to top"></a></p>
