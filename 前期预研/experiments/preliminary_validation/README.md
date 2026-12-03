# 多方向自动分块强化学习预研验证

本目录存放二维直边合成几何的切分方向对照。Baseline 使用 0°／90°，Ours 使用 0°／90°／45°／135°。每组均使用种子 42、123、2026，每个种子的训练预算为 2,000 轮。两组在相同的 60 个留出构型上用第 2,000 轮策略进行确定性推理，人工规则回退关闭。

| 完整四边形分块成功率 | Baseline | Ours |
| --- | ---: | ---: |
| 全部构型 | 102/180（56.7%） | 94/180（52.2%） |
| 基础构型 | 89/90（98.9%） | 37/90（41.1%） |
| 45° 斜置构型 | 13/90（14.4%） | 57/90（63.3%） |

Ours 共执行 1,913 次有效斜切，分布于 149 次运行。360 次测试均通过覆盖和无重叠检查。

## 文件索引

| 路径 | 用途 |
| --- | --- |
| `configs/` | 两组训练配置 |
| `src/`、`datasets/` | 带原始文件哈希的预研实现快照与训练、验证输入 |
| `scripts/` | 训练、逐例评估、汇总、绘图和失败分析入口 |
| `logs/Baseline/` | 本轮训练逐轮日志、逐构型验证与检查点重载记录 |
| `results/heldout/` | 按组与种子保存的逐例结果、动作轨迹和来源元数据 |
| `figures/`、`tables/` | 图 15–17 和表 A–C |
| `reports/` | 实验报告、申报书更新稿及历史证据核查 |

Ours 使用 [DiPrete2023_Oblique](../../DiPrete2023_Oblique/README.md) 中按同一协议训练的三份 `episode_2000.pt` 与完整训练日志，本轮重新推理。原始检查点、历史结果和冻结留出集的路径与哈希见 [来源清单](results/heldout/provenance.json)。训练集含 74 个构型，验证集含 24 个构型，留出集含 30 对基础／斜置构型。每个斜置构型由对应基础构型旋转 45°、等比放大约 6.07% 并平移得到，保持可精确表示的坐标。

[实验报告](reports/多方向自动分块强化学习模型前期预研实验报告.md) · [申报书技术可行性分析更新稿](reports/申报书技术可行性分析更新稿.md) · [表 A](tables/表A_总体性能对比.md) · [表 B](tables/表B_跨构型泛化对比.md) · [表 C](tables/表C_多方向模型详细结果.md)

## 环境

Windows，Python 3.12，GeForce RTX 5060 Laptop GPU，PyTorch 2.7.1+cu128，PyG 2.7.0，torch-spline-conv 1.2.2+pt27cu128，Triangle 20250106，Shapely 2.1.2。完整包版本见 [`src/requirements.lock.txt`](src/requirements.lock.txt)。图件使用 Matplotlib 3.10.7，中文渲染需要可用的 Microsoft YaHei、Noto Sans CJK SC 或 SimHei 字体。

从仓库根目录启动 PowerShell，在配置好依赖的独立 Python 3.12 环境中运行以下命令。安装入口见 [requirements.txt](../../DiPrete2023_Oblique/src/requirements.txt)。

```powershell
Set-Location '前期预研'
$experimentPython = 'python'
$experiment = 'experiments/preliminary_validation'
```

## 训练和评估

`.pt` 权重随实验归档单独保存，回放需按 [来源清单](results/heldout/provenance.json) 放置相应权重并校验 SHA-256。Ours 的历史校验还读取原实验每 200 轮的检查点、`best_model.pt` 和 `final_model.pt`。历史证据审计读取三个种子的最佳和第 2,000 轮权重。公开的日志与轨迹可直接用于下节图表复现。

从头训练时，可将 `DiPrete2023_Oblique` 和 `experiments/preliminary_validation/scripts` 按原相对布局复制到新的工作目录，用 `--prepare` 冻结代码、训练／验证输入和两组配置。三个种子可分别启动。回放也需使用新的结果目录或工作副本。

```powershell
& $experimentPython -B "$experiment/scripts/train_matched.py" --prepare
foreach ($seed in 42, 123, 2026) {
    & $experimentPython -B "$experiment/scripts/train_matched.py" --arm Baseline --seed $seed --device cuda
    if ($LASTEXITCODE -ne 0) { throw "Training failed for seed $seed" }
}
foreach ($arm in 'Baseline', 'Ours') {
    foreach ($seed in 42, 123, 2026) {
        & $experimentPython -B "$experiment/scripts/evaluate_matched.py" --arm $arm --seed $seed --device cuda
        if ($LASTEXITCODE -ne 0) { throw "Evaluation failed for $arm seed $seed" }
    }
}
```

`train_matched.py --arm Ours` 支持从头复训四方向组。按本次交付口径复核结果时，`evaluate_matched.py --arm Ours` 指向已核验的历史四方向检查点。新训练的策略属于一个新的运行记录。

## 图表复现

```powershell
& $experimentPython -B "$experiment/scripts/plot_figure15.py" --dataset 'DiPrete2023_Oblique/datasets/holdout/shapes.json'
& $experimentPython -B "$experiment/scripts/plot_training.py"
& $experimentPython -B "$experiment/scripts/summarize_matched.py"
& $experimentPython -B "$experiment/scripts/plot_figure17.py"
& $experimentPython -B "$experiment/scripts/diagnose_failures.py"
```

如已还原历史权重归档，可执行 `python -B "$experiment/scripts/audit_historical.py"` 复算历史权重与轨迹核验。

第 2,000 轮评估使用固定的检查点，不通过留出集选取轮次或超参数。推理结束后保留通过、失败和截断运行的全部分块及逐步动作。表中 `180` 指 60 个几何构型分别在三个训练种子下运行，基础／斜置的配对单位为 30 个几何家族。

公开项目主页收录原二维斜切预研成果和同项目其他工作。[AeroBlockMesh-SCU](https://github.com/TangEliauk/AeroBlockMesh-SCU)
