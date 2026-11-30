# 交通车速预测  单主干 Mamba 实训

在 METR-LA 上使用 72 步车速预测后续 12 步。比较持续性预测、跨节点共享的线性预测、车速 Mamba、车速与日历融合 Mamba。仅使用速度表与时间索引，无路网拓扑。选择性状态空间模块为独立的 PyTorch 教学实现，可在 CPU 上运行。

## 环境与数据

- 实验环境：Windows、Python 3.13.5、PyTorch 2.8.0+cpu。
- 在 [TorchSpatiotemporal/ProcessedDatasets](https://github.com/TorchSpatiotemporal/ProcessedDatasets/releases/tag/v1.0.0) 获取 `traffic` 归档中的 `metr_la.h5`，放到 `data/`。基准源见 [DCRNN](https://github.com/liyaguang/DCRNN)。本项目不分发数据。
- 预期 SHA-256：`e00a068ca5ec0abcf225b5a044bf962cc1c32c4fef31bad8187c04f342ef0990`。在 Windows 如 PyTables 无法打开含中文的路径，请将数据复制到只含 ASCII 字符的相对路径，例如 `data/metr_la.h5`。

## 复现命令

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python train.py --data data/metr_la.h5 --out run --threads 6 --width 128 --epochs 7 --linear-epochs 10
python plot.py run
python verify.py --data data/metr_la.h5 --run run
```

训练按时间行划分，目标窗口完整落入所属区间。只用训练区间有效值估计归一化参数。日历配置使用预测前已知的日期和时刻，评价时只比较有限且为正数的原始目标值。训练使用种子 2026，保留验证 MAE 最低的权重。验证脚本从权重重新做全测试集评价，核对全部 12 步的 MAE、RMSE 和有效项数量。不同平台可能有轻微浮点差异。

`run/results.json` 保存超参数、数据指纹、逐轮验证记录与实际计算的测试误差；`run/training.csv` 和 `run/metrics.csv` 可直接引用；`run/*.png` 为生成的图。`run/*.pt` 为最佳验证轮次权重。训练将覆盖指定输出目录的同名文件，如要保留原始产物，请使用新的输出目录。

## 参考与边界

- Gu & Dao, Mamba: Linear-Time Sequence Modeling with Selective State Spaces, 2024. https://arxiv.org/abs/2312.00752
- Xu et al., SST: Multi-Scale Hybrid Mamba-Transformer Experts for Time Series Forecasting, CIKM 2025. https://doi.org/10.1145/3746252.3761394
- Li et al., Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting, ICLR 2018. https://arxiv.org/abs/1707.01926

模型没有使用官方融合 CUDA 内核，不是预训练基础模型或语言模型；本次仅在 METR-LA 上做了单种子对照。论文或项目公开发布前，由作者确定授权条款。上游数据和论文仍遵循各自权利条款。
